// The session store's disk tier (state.cu): one file per rank, preallocated, that evicted sessions'
// blocks are written to and read back from. Writes leave the model's stream through pinned staging: the
// copy to staging is queued on the stream (after whatever wrote the block before), and a writer thread
// writes it out once that copy is done, so a block can be handed out again at once. Reads run on the
// caller's thread, each into one of two pinned buffers and from there to the device on the stream.
// Offsets and sizes are multiples of 64 KiB (the store's grain), so the file is opened O_DIRECT and
// the page cache stays out of it. Each block's checksum, taken on the device before it goes out and
// after it comes back (state.cu), lives in pinned memory by its offset. The writer thread logs each
// flush's time on the stream (checksums, copies to staging) and in the file. A planned stop keeps the
// file for the next start (state.cu, "kept sessions"): its sessions' blocks stay where they are, and the
// next run opens it as it is.
//
// Wave 5 Track C: Opt-in Peer-RAM Ring KV Tier (DSGB10_SPILL_PEER_RAM=1, DSGB10_SPILL_PEER_MIB) sits as
// a hot L2 pinned/RDMA-capable RAM ring tier in front of NVMe with IEEE CRC32 integrity verification and
// instant fallback to NVMe when full or on checksum mismatch.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "model/state.h"

namespace model::detail {

// IEEE CRC32 integrity checksum for Peer-RAM KV spill blocks.
uint32_t spill_crc32(const void* data, size_t len);

// Optional 400G RDMA / SHM peer transport hooks for remote Peer-RAM ring tiering.
struct PeerRdmaTransport {
  virtual ~PeerRdmaTransport() = default;
  virtual bool put(size_t ring_off, const void* src, size_t n) = 0;
  virtual bool get(size_t ring_off, void* dst, size_t n) = 0;
};

struct PeerRamStats {
  bool enabled = false;
  bool write_through = false;
  size_t cap_bytes = 0;
  size_t used_bytes = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t puts = 0;
  uint64_t evictions = 0;
  uint64_t disk_fallbacks = 0;
  uint64_t crc_errors = 0;
};

class SpillFile {
 public:
  // <base>.spill of `bytes`, with `staging` bytes of pinned memory for writes in flight; its directory
  // made (mode 0700: kept sessions are conversations). An earlier run's file is removed first, unless
  // `reuse`: then it is opened as it is (checked before: state.cu kept_check). Dies when the directory or
  // the file cannot be made.
  SpillFile(const std::string& base, size_t bytes, size_t staging, bool reuse);
  // Waits for the writes in flight, then removes the file (unless keep()).
  ~SpillFile();
  SpillFile(const SpillFile&) = delete;
  SpillFile& operator=(const SpillFile&) = delete;

  // `bytes` of device memory at src to the file at `off`, after the work queued on st so far. Waits
  // while staging is full. Returns the write's number (wait() for it).
  uint64_t write(const void* src, size_t bytes, size_t off, cudaStream_t st);
  // Marks st before the work that precedes the next writes (their checksums), to time it apart.
  void begin(cudaStream_t st);
  // Hands the writes since the last flush to the writer (they wait for one event recorded on st now).
  void flush(cudaStream_t st);
  // Until write `seq` is in the file (or Peer-RAM tier).
  void wait(uint64_t seq);
  // Every write so far in the file and on the disk (fdatasync; flushes dirty Peer-RAM blocks to disk):
  // before a planned stop's index.
  void sync();
  // The file stays when this is destroyed: a planned stop kept sessions in it.
  void keep() { keep_ = true; }
  // Drop any clean page-cache pages backed by this spill file (syncing first if buffered).
  void drop_cache();
  // `bytes` of the file at `off` to device memory at dst, queued on st (the read itself is done when
  // this returns; its buffer is read again only after the copy).
  void read(void* dst, size_t bytes, size_t off, cudaStream_t st);

  // Wave 5 Track C: Peer-RAM L2 tier control & telemetry (opt-in via DSGB10_SPILL_PEER_RAM=1 or explicit call).
  void configure_peer_ram(size_t bytes, bool write_through = false, PeerRdmaTransport* transport = nullptr);
  PeerRamStats peer_stats() const;
  // Test hook: flip a byte in Peer-RAM for `off` (returns true if `off` was cached) to verify CRC32 disk fallback.
  bool test_corrupt_peer_block(size_t off);

  // The checksum slot of the block at file offset `off`: as it went out, or as it came back.
  uint64_t* sum(size_t off, bool back) { return sums_ + (back ? slots_ : 0) + off / kPoolGrain; }

  const std::string& path() const { return path_; }
  size_t size() const { return size_; }
  bool direct() const { return direct_; }
  int fd() const { return fd_; }

 private:
  struct Job {
    uint64_t seq;
    size_t at, off, n;  // staging offset, file offset, bytes
    cudaEvent_t ev;
    bool last;  // the last job waiting for ev (it destroys it, and logs the flush)
    cudaEvent_t pre = nullptr, start = nullptr;  // the last job's: begin() and the first copy
    size_t batch = 0;                            // the last job's: the flush's bytes
  };
  struct PeerEntry {
    size_t off = 0;
    size_t ring_off = 0;
    size_t len = 0;
    uint32_t crc32 = 0;
    bool dirty_on_disk = false;
  };
  void writer();
  bool peer_store(const uint8_t* src, size_t n, size_t off);
  void peer_flush_dirty_to_disk();
  void peer_release();

  std::string path_;
  int fd_ = -1;
  size_t size_ = 0;
  bool direct_ = true;
  bool keep_ = false;
  uint8_t* stage_ = nullptr;  // pinned
  Pool stage_pool_;           // offsets into stage_ (base null)
  uint8_t* rbuf_[2] = {};     // pinned read buffers of kReadBuf
  cudaEvent_t rev_[2] = {};   // their last copies
  int rnext_ = 0;
  uint64_t* sums_ = nullptr;  // pinned: 2 x slots_, out then back
  size_t slots_ = 0;
  cudaEvent_t pre_ = nullptr, start_ = nullptr;  // the pending flush's (the caller's thread only)
  size_t batch_ = 0;
  std::vector<Job> pending_;  // written to staging, not yet flushed (the caller's thread only)
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> q_;  // flushed, not yet written
  uint64_t seq_ = 0, done_ = 0;
  bool stop_ = false;
  std::thread th_;

  // Wave 5 Track C: Peer-RAM Ring KV Tier state
  mutable std::mutex peer_mu_;
  bool peer_on_ = false;
  bool peer_wt_ = false;
  uint8_t* peer_buf_ = nullptr;  // pinned RDMA-registerable ring buffer (when transport_ == nullptr)
  PeerRdmaTransport* peer_xport_ = nullptr;
  size_t peer_cap_ = 0;
  size_t peer_used_ = 0;
  Pool peer_pool_;
  std::unordered_map<size_t, PeerEntry> peer_map_;
  std::deque<size_t> peer_lru_;
  uint64_t peer_hits_ = 0, peer_misses_ = 0, peer_puts_ = 0, peer_evictions_ = 0;
  uint64_t peer_fallbacks_ = 0, peer_crc_errs_ = 0;
};

}  // namespace model::detail
