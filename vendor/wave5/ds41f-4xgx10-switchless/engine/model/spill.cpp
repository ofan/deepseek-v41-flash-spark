// The store's disk tier + Wave 5 Track C Peer-RAM Ring KV Tier (spill.h).
#include "common/drain.h"
#include "model/spill.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/check.h"

namespace model::detail {

namespace {

constexpr size_t kReadBuf = 8 << 20;  // the largest block (an end snapshot with the drafter's) is ~6.1 MiB

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

size_t read_host_avail_bytes() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t avail = 0;
  while (std::fgets(line, sizeof(line), f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
      avail = (size_t)kb * 1024ull;
      break;
    }
  }
  std::fclose(f);
  return avail;
}

void mkdirs(const std::string& dir) {
  for (size_t i = 1; i <= dir.size(); ++i)
    if (i == dir.size() || dir[i] == '/') {
      const std::string d = dir.substr(0, i);
      if (mkdir(d.c_str(), 0700) != 0 && errno != EEXIST) die("spill: mkdir %s: %s", d.c_str(), std::strerror(errno));
    }
}

void io_all(bool wr, int fd, uint8_t* buf, size_t n, size_t off, const std::string& path) {
  while (n) {
    const ssize_t r = wr ? pwrite(fd, buf, n, (off_t)off) : pread(fd, buf, n, (off_t)off);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("spill: %s %zu bytes at %zu of %s: %s", wr ? "write" : "read", n, off, path.c_str(),
                    r < 0 ? std::strerror(errno) : "end of file");
    buf += r, off += (size_t)r, n -= (size_t)r;
  }
}

}  // namespace

uint32_t spill_crc32(const void* data, size_t len) {
  static const std::array<uint32_t, 256> tbl = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
    return t;
  }();
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

SpillFile::SpillFile(const std::string& base, size_t bytes, size_t staging, bool reuse) {
  const size_t cut = base.rfind('/');
  const std::string dir = cut == std::string::npos ? "." : base.substr(0, cut);
  mkdirs(dir);
  struct stat ds;
  if (stat(dir.c_str(), &ds) == 0 && ds.st_uid == getuid() && (ds.st_mode & 077)) chmod(dir.c_str(), 0700);
  path_ = base + ".spill";
  size_ = bytes / kPoolGrain * kPoolGrain;
  const char* buf_env = std::getenv("DSGB10_SPILL_BUFFERED");
  const bool force_buffered = buf_env && std::atoi(buf_env) != 0;
  if (reuse) {  // the sessions a planned stop kept: the file as it is (kept_check looked at it just now)
    if (!force_buffered) {
      fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_DIRECT);
      if (fd_ < 0 && errno == EINVAL) direct_ = false, fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    } else {
      direct_ = false;
      fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    }
    struct stat fs;
    if (fd_ < 0 || fstat(fd_, &fs) != 0 || !S_ISREG(fs.st_mode) || fs.st_uid != getuid() || (fs.st_mode & 0777) != 0600 ||
        (size_t)fs.st_size != size_) {
      unlink((base + ".index").c_str());  // the next start is a clean one
      die("spill: cannot reuse %s, which changed since it was checked", path_.c_str());
    }
    if (!direct_) posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
  } else {
    unlink(path_.c_str());  // nothing persists from an earlier run
    if (!force_buffered) {
      fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
      if (fd_ < 0 && errno == EINVAL) {  // a filesystem without O_DIRECT: the page cache, dropped after use
        direct_ = false;
        fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
      }
    } else {
      direct_ = false;
      fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
    if (fd_ < 0) die("spill: open %s: %s", path_.c_str(), std::strerror(errno));
    const int e = posix_fallocate(fd_, 0, (off_t)size_);  // the space is reserved: no write finds the disk full
    if (e) die("spill: reserving %.1f GiB for %s: %s", size_ / 1073741824.0, path_.c_str(), std::strerror(e));
    if (!direct_) posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
  }
  staging = std::max<size_t>(staging / kPoolGrain * kPoolGrain, 2 * kReadBuf);
  CUDA_CHECK(cudaHostAlloc(&stage_, staging, cudaHostAllocDefault));
  stage_pool_.size = staging;
  stage_pool_.free.emplace(0, staging);
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaHostAlloc(&rbuf_[i], kReadBuf, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&rev_[i], cudaEventDisableTiming));
  }
  slots_ = size_ / kPoolGrain;
  CUDA_CHECK(cudaHostAlloc(&sums_, 2 * slots_ * sizeof(uint64_t), cudaHostAllocDefault));

  // Wave 5 Track C: opt-in Peer-RAM Ring KV Tier before NVMe spill.
  if (const char* pe = std::getenv("DSGB10_SPILL_PEER_RAM"); pe && std::atoi(pe) != 0) {
    size_t req_mib = 512;
    if (const char* me = std::getenv("DSGB10_SPILL_PEER_MIB"); me && *me) {
      const long v = std::atol(me);
      req_mib = v > 0 ? (size_t)v : 0;
    }
    size_t pbytes = req_mib << 20;
    const size_t avail = read_host_avail_bytes();
    if (avail > 0 && pbytes > 0) {
      size_t keep = 0;
      if (const char* ke = std::getenv("DSGB10_KEEP_GIB"); ke && *ke) {
        const double gib = std::atof(ke);
        if (gib > 0.0) keep = (size_t)(gib * 1073741824.0);
      }
      const size_t reserve = keep + (size_t(512) << 20);
      pbytes = (avail > reserve) ? std::min(pbytes, avail - reserve) : 0;
    }
    const char* wte = std::getenv("DSGB10_SPILL_PEER_WT");
    const bool wt = wte && std::atoi(wte) != 0;
    if (pbytes >= kPoolGrain) configure_peer_ram(pbytes, wt, nullptr);
  }

  th_ = std::thread([this] { writer(); });
}

SpillFile::~SpillFile() {
  {
    std::lock_guard<std::mutex> l(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (th_.joinable()) th_.join();
  if (keep_) peer_flush_dirty_to_disk();
  peer_release();
  for (cudaEvent_t e : {pre_, start_})
    if (e) cudaEventDestroy(e);
  for (int i = 0; i < 2; ++i) {
    cudaEventSynchronize(rev_[i]);
    cudaEventDestroy(rev_[i]);
    cudaFreeHost(rbuf_[i]);
  }
  cudaFreeHost(stage_);
  cudaFreeHost(sums_);
  if (fd_ >= 0) {
    if (keep_) drop_cache();
    close(fd_);
  }
  if (!keep_) unlink(path_.c_str());
}

void SpillFile::peer_release() {
  std::lock_guard<std::mutex> lk(peer_mu_);
  if (peer_buf_) {
    cudaFreeHost(peer_buf_);
    peer_buf_ = nullptr;
  }
  peer_xport_ = nullptr;
  peer_on_ = false;
  peer_wt_ = false;
  peer_cap_ = 0;
  peer_used_ = 0;
  peer_pool_.free.clear();
  peer_pool_.size = 0;
  peer_map_.clear();
  peer_lru_.clear();
}

void SpillFile::configure_peer_ram(size_t bytes, bool write_through, PeerRdmaTransport* transport) {
  peer_release();
  const size_t cap = (bytes / kPoolGrain) * kPoolGrain;
  if (cap < kPoolGrain) return;
  uint8_t* buf = nullptr;
  if (!transport) CUDA_CHECK(cudaHostAlloc(&buf, cap, cudaHostAllocDefault));
  std::lock_guard<std::mutex> lk(peer_mu_);
  peer_buf_ = buf;
  peer_xport_ = transport;
  peer_cap_ = cap;
  peer_used_ = 0;
  peer_wt_ = write_through;
  peer_pool_.size = cap;
  peer_pool_.free.clear();
  peer_pool_.free.emplace(0, cap);
  peer_map_.clear();
  peer_lru_.clear();
  peer_hits_ = peer_misses_ = peer_puts_ = peer_evictions_ = peer_fallbacks_ = peer_crc_errs_ = 0;
  peer_on_ = true;
  wave5_drain::update([](auto& d) { d.peer = 1; });  // sticky: completion need not mean disk persistence
  std::printf("spill: Peer-RAM KV tier enabled (%.1f MiB pinned/RDMA ring, %s, CRC32 verified)\n",
              cap / 1048576.0, write_through ? "write-through" : "write-back");
}

PeerRamStats SpillFile::peer_stats() const {
  std::lock_guard<std::mutex> lk(peer_mu_);
  PeerRamStats s;
  s.enabled = peer_on_;
  s.write_through = peer_wt_;
  s.cap_bytes = peer_cap_;
  s.used_bytes = peer_used_;
  s.hits = peer_hits_;
  s.misses = peer_misses_;
  s.puts = peer_puts_;
  s.evictions = peer_evictions_;
  s.disk_fallbacks = peer_fallbacks_;
  s.crc_errors = peer_crc_errs_;
  return s;
}

bool SpillFile::test_corrupt_peer_block(size_t off) {
  std::lock_guard<std::mutex> lk(peer_mu_);
  const auto it = peer_map_.find(off);
  if (it == peer_map_.end() || it->second.len == 0) return false;
  if (peer_xport_) {
    uint8_t b = 0;
    if (!peer_xport_->get(it->second.ring_off, &b, 1)) return false;
    b ^= 0x5Au;
    return peer_xport_->put(it->second.ring_off, &b, 1);
  }
  if (!peer_buf_) return false;
  peer_buf_[it->second.ring_off] ^= 0x5Au;
  return true;
}

bool SpillFile::peer_store(const uint8_t* src, size_t n, size_t off) {
  std::unique_lock<std::mutex> lk(peer_mu_);
  if (!peer_on_) return false;
  if (n > peer_cap_) {
    ++peer_fallbacks_;
    return false;
  }
  const uint32_t crc = spill_crc32(src, n);

  // Invalidate any existing entry overlapping [off, off + n).
  std::vector<PeerEntry> overlaps;
  for (auto it = peer_map_.begin(); it != peer_map_.end();) {
    const PeerEntry& e = it->second;
    if (e.off < off + n && off < e.off + e.len) {
      overlaps.push_back(e);
      peer_used_ -= e.len;
      it = peer_map_.erase(it);
    } else {
      ++it;
    }
  }
  for (const PeerEntry& ov : overlaps) {
    // Only flush if dirty AND partially outside the overwritten range.
    const bool fully_covered = (ov.off >= off && ov.off + ov.len <= off + n);
    if (ov.dirty_on_disk && !fully_covered) {
      std::vector<uint8_t> tmp;
      uint8_t* wb = peer_buf_ ? (peer_buf_ + ov.ring_off) : nullptr;
      if (peer_xport_) {
        tmp.resize(ov.len);
        peer_xport_->get(ov.ring_off, tmp.data(), ov.len);
        wb = tmp.data();
      }
      lk.unlock();
      if (wb) io_all(true, fd_, wb, ov.len, ov.off, path_);
      lk.lock();
    }
    peer_pool_.give_off(ov.ring_off, ov.len);
  }

  // Evict oldest Peer-RAM blocks until `n` contiguous bytes fit (flushing dirty victims to NVMe first).
  while (peer_pool_.largest() < n && !peer_lru_.empty()) {
    const size_t voff = peer_lru_.front();
    peer_lru_.pop_front();
    const auto vit = peer_map_.find(voff);
    if (vit == peer_map_.end()) continue;
    const PeerEntry victim = vit->second;
    peer_map_.erase(vit);
    peer_used_ -= victim.len;
    ++peer_evictions_;
    if (victim.dirty_on_disk) {
      std::vector<uint8_t> tmp;
      uint8_t* wb = peer_buf_ ? (peer_buf_ + victim.ring_off) : nullptr;
      if (peer_xport_) {
        tmp.resize(victim.len);
        peer_xport_->get(victim.ring_off, tmp.data(), victim.len);
        wb = tmp.data();
      }
      lk.unlock();
      if (wb) {
        io_all(true, fd_, wb, victim.len, victim.off, path_);
        if (!direct_ && fdatasync(fd_) != 0) wave5_drain::update([](auto& d) { ++d.write_errors; });
        posix_fadvise(fd_, (off_t)victim.off, (off_t)victim.len, POSIX_FADV_DONTNEED);
      }
      lk.lock();
    }
    peer_pool_.give_off(victim.ring_off, victim.len);
  }

  const size_t roff = peer_pool_.take_off(n);
  if (roff == Pool::kNone) {
    ++peer_fallbacks_;
    return false;
  }

  bool ok = true;
  if (peer_xport_) {
    ok = peer_xport_->put(roff, src, n);
  } else {
    std::memcpy(peer_buf_ + roff, src, n);
  }
  if (!ok) {
    peer_pool_.give_off(roff, n);
    ++peer_fallbacks_;
    return false;
  }
  const bool wt = peer_wt_;
  peer_map_[off] = PeerEntry{off, roff, n, crc, !wt};
  peer_lru_.push_back(off);
  peer_used_ += n;
  ++peer_puts_;
  lk.unlock();

  if (wt) {
    io_all(true, fd_, const_cast<uint8_t*>(src), n, off, path_);
    if (!direct_ && fdatasync(fd_) != 0) wave5_drain::update([](auto& d) { ++d.write_errors; });
    posix_fadvise(fd_, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
  }
  return true;
}

void SpillFile::peer_flush_dirty_to_disk() {
  std::unique_lock<std::mutex> lk(peer_mu_);
  if (!peer_on_) return;
  std::vector<PeerEntry> dirty;
  for (auto& kv : peer_map_)
    if (kv.second.dirty_on_disk) dirty.push_back(kv.second);
  for (const PeerEntry& e : dirty) {
    auto it = peer_map_.find(e.off);
    if (it == peer_map_.end() || !it->second.dirty_on_disk || it->second.ring_off != e.ring_off) continue;
    std::vector<uint8_t> tmp;
    uint8_t* wb = peer_buf_ ? (peer_buf_ + e.ring_off) : nullptr;
    if (peer_xport_) {
      tmp.resize(e.len);
      peer_xport_->get(e.ring_off, tmp.data(), e.len);
      wb = tmp.data();
    }
    it->second.dirty_on_disk = false;
    lk.unlock();
    if (wb) {
      io_all(true, fd_, wb, e.len, e.off, path_);
      posix_fadvise(fd_, (off_t)e.off, (off_t)e.len, POSIX_FADV_DONTNEED);
    }
    lk.lock();
  }
}

uint64_t SpillFile::write(const void* src, size_t bytes, size_t off, cudaStream_t st) {
  const size_t n = Pool::round(bytes);
  if (off + n > size_) die("spill: a write of %zu bytes at %zu past the file's %zu", n, off, size_);
  // Count once, before waiting for staging space, through queue and active write.
  wave5_drain::update([](auto& d) { ++d.writes; });
  size_t at;
  for (;;) {
    {
      std::lock_guard<std::mutex> l(mu_);
      at = stage_pool_.take_off(n);
    }
    if (at != Pool::kNone) break;
    flush(st);  // what waits in staging goes to the writer, which then makes room
    std::unique_lock<std::mutex> l(mu_);
    cv_.wait(l, [&] { return q_.empty() || stage_pool_.largest() >= n; });
    if (q_.empty() && stage_pool_.largest() < n) die("spill: %zu bytes do not fit the staging buffer", n);
  }
  if (pending_.empty()) {  // a flush's first copy: timed from here
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventRecord(start_, st));
    batch_ = 0;
  }
  CUDA_CHECK(cudaMemcpyAsync(stage_ + at, src, n, cudaMemcpyDeviceToHost, st));
  pending_.push_back(Job{++seq_, at, off, n, nullptr, false});
  batch_ += n;
  return seq_;
}

void SpillFile::begin(cudaStream_t st) {
  if (pre_) return;
  CUDA_CHECK(cudaEventCreate(&pre_));
  CUDA_CHECK(cudaEventRecord(pre_, st));
}

void SpillFile::flush(cudaStream_t st) {
  if (pending_.empty()) return;
  cudaEvent_t ev;
  CUDA_CHECK(cudaEventCreate(&ev));
  CUDA_CHECK(cudaEventRecord(ev, st));
  for (auto& j : pending_) j.ev = ev;
  Job& l = pending_.back();
  l.last = true;
  l.pre = pre_, l.start = start_, l.batch = batch_;
  pre_ = start_ = nullptr;
  {
    std::lock_guard<std::mutex> l(mu_);
    q_.insert(q_.end(), pending_.begin(), pending_.end());
  }
  pending_.clear();
  cv_.notify_all();
}

void SpillFile::wait(uint64_t seq) {
  if (!pending_.empty() && seq >= pending_.front().seq) die("spill: waiting for write %llu before its flush", (unsigned long long)seq);
  std::unique_lock<std::mutex> l(mu_);
  cv_.wait(l, [&] { return done_ >= seq; });
}

void SpillFile::drop_cache() {
  if (fd_ < 0) return;
  if (!direct_) (void)fdatasync(fd_);
  posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
}

void SpillFile::sync() {
  wave5_drain::Pending syncing(&wave5_drain::State::syncs);
  if (!pending_.empty()) die("spill: a sync with writes not yet flushed");
  wait(seq_);
  peer_flush_dirty_to_disk();
  if (fdatasync(fd_) != 0) die("spill: fdatasync %s: %s", path_.c_str(), std::strerror(errno));
  posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
}

void SpillFile::read(void* dst, size_t bytes, size_t off, cudaStream_t st) {
  wave5_drain::Pending reading(&wave5_drain::State::reads);
  const size_t n = Pool::round(bytes);
  if (n > kReadBuf || off + n > size_) die("spill: a read of %zu bytes at %zu", n, off);
  const int b = rnext_;
  rnext_ ^= 1;
  CUDA_CHECK(cudaEventSynchronize(rev_[b]));  // its last copy has left the buffer

  // Wave 5 Track C: check Peer-RAM hot L2 tier first with CRC32 verification.
  bool peer_hit = false;
  {
    std::unique_lock<std::mutex> lk(peer_mu_);
    if (peer_on_) {
      const auto it = peer_map_.find(off);
      if (it != peer_map_.end() && it->second.len == n) {
        const PeerEntry e = it->second;
        bool got = true;
        if (peer_xport_) got = peer_xport_->get(e.ring_off, rbuf_[b], n);
        else std::memcpy(rbuf_[b], peer_buf_ + e.ring_off, n);
        lk.unlock();
        if (got && spill_crc32(rbuf_[b], n) == e.crc32) {
          lk.lock();
          ++peer_hits_;
          peer_hit = true;
        } else {
          lk.lock();
          ++peer_crc_errs_;
          auto it2 = peer_map_.find(off);
          if (it2 != peer_map_.end() && it2->second.ring_off == e.ring_off) {
            peer_used_ -= it2->second.len;
            peer_pool_.give_off(it2->second.ring_off, it2->second.len);
            peer_map_.erase(it2);
          }
          std::fprintf(stderr, "spill: Peer-RAM CRC32 mismatch at off=%zu len=%zu; falling back to NVMe\n", off, n);
        }
      } else {
        ++peer_misses_;
      }
    }
  }

  if (!peer_hit) {
    io_all(false, fd_, rbuf_[b], n, off, path_);
    posix_fadvise(fd_, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
  }
  CUDA_CHECK(cudaMemcpyAsync(dst, rbuf_[b], n, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaEventRecord(rev_[b], st));
}

void SpillFile::writer() {
  cudaEvent_t waited = nullptr;
  double t_landed = 0;
  for (;;) {
    Job j;
    {
      std::unique_lock<std::mutex> l(mu_);
      cv_.wait(l, [&] { return stop_ || !q_.empty(); });
      if (q_.empty()) return;  // stopping, and every flushed write is in the file
      j = q_.front();
    }
    if (j.ev != waited) {
      CUDA_CHECK(cudaEventSynchronize(j.ev));  // the copies to staging have landed
      waited = j.ev;
      t_landed = now_s();
    }
    if (!peer_store(stage_ + j.at, j.n, j.off)) {
      io_all(true, fd_, stage_ + j.at, j.n, j.off, path_);
      if (!direct_ && fdatasync(fd_) != 0) wave5_drain::update([](auto& d) { ++d.write_errors; });
      posix_fadvise(fd_, (off_t)j.off, (off_t)j.n, POSIX_FADV_DONTNEED);
    }
    if (j.last) {
      float sum_ms = 0, copy_ms = 0;
      if (j.pre) CUDA_CHECK(cudaEventElapsedTime(&sum_ms, j.pre, j.start));
      CUDA_CHECK(cudaEventElapsedTime(&copy_ms, j.start, j.ev));
      const double w = now_s() - t_landed;
      std::printf("spill: %.1f MiB to staging in %.2f ms on the stream (%.1f GB/s; checksums before it %.2f ms), "
                  "then to tier in %.1f ms (%.2f GB/s)\n",
                  j.batch / 1048576.0, copy_ms, j.batch / std::max(1e-6, (double)copy_ms) / 1e6, sum_ms, 1e3 * w,
                  j.batch / std::max(1e-9, w) / 1e9);
      for (cudaEvent_t e : {j.pre, j.start, j.ev})
        if (e) CUDA_CHECK(cudaEventDestroy(e));
      waited = nullptr;
    }
    {
      std::lock_guard<std::mutex> l(mu_);
      q_.pop_front();
      stage_pool_.give_off(j.at, j.n);
      done_ = j.seq;
      wave5_drain::update([](auto& d) { --d.writes; });
    }
    cv_.notify_all();
  }
}

}  // namespace model::detail
