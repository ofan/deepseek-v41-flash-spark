#pragma once
#include "common/fence.h"
#include <cstdlib>
#include <sys/file.h>
#include <sys/random.h>

namespace d5 {
// Private, dedicated directory on persistent storage. Provision the initial
// file once, never create it in the rank: a lost mount must not open ingress.
class Store {
  struct Record { fe::FenceAck ack; uint64_t checksum; };
  int dir_ = -1;
  std::string name_;
  Record last_{};
  bool initial_ = false;

  bool read_record(bool bootstrap) {
    const int fd = openat(dir_, name_.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat s{};
    std::string why;
    Record r{};
    const bool ok = keepfile::private_file(fd, name_, &why) && !fstat(fd, &s) && s.st_nlink == 1 &&
                    (s.st_size == 8 || s.st_size == sizeof r) && read(fd, &r, sizeof r) == s.st_size;
    close(fd);
    if (!ok) return false;
    if (s.st_size == 8) {
      if (std::memcmp(&r, "D5 OPEN\n", 8)) return false;
      if (bootstrap) initial_ = true;
      return initial_;
    }
    fe::FenceAck a{};
    if (r.checksum != keepfile::fnv(&r.ack, sizeof r.ack) || r.ack.error ||
        !fe::decode_fence_ack(&r.ack, sizeof r.ack, &a)) return false;
    if (bootstrap) last_ = r;
    return !initial_ && !std::memcmp(&last_, &r, sizeof r);
  }
 public:
  fe::FenceAck current{0, 0, 0, 0, fe::kFenceOpen, 0, 0, fe::kFenceRanks};
  bool enabled = false, failed = false;
  Store() {
    const char* path = std::getenv("DSGB10_FENCE_FILE");
    if (!path) return;  // legacy mode: never issue a successful D5 response
    enabled = failed = true;
    if (*path != '/') return;
    name_ = std::string(path).substr(std::string(path).rfind('/') + 1);
    dir_ = open(keepfile::dir_of(path).c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    struct stat s{};
    if (dir_ < 0 || fstat(dir_, &s) || s.st_uid != getuid() || (s.st_mode & 0777) != 0700 ||
        flock(dir_, LOCK_EX | LOCK_NB) || fsync(dir_) || !read_record(true)) return;
    // Interrupted writes need manual recovery, not automatic open.
    struct stat tmp{};
    if (fstatat(dir_, (name_ + ".new").c_str(), &tmp, AT_SYMLINK_NOFOLLOW) == 0 || errno != ENOENT) return;
    if (getrandom(&current.run_id, 8, 0) != 8 || !current.run_id || current.run_id == last_.ack.run_id) return;
    // A saved ACK proves nothing about this process. Recover the hold only.
    if (last_.ack.state == fe::kFenceAcked || last_.ack.state == fe::kFenceFenced) {
      current.state = fe::kFenceFenced;
      current.token = last_.ack.token;
    }
    failed = false;
  }
  Store(const Store&) = delete;
  ~Store() { if (dir_ >= 0) close(dir_); }
  bool verify() {
    if (!enabled || failed) return false;
    if (!read_record(false)) failed = true;
    return !failed;
  }
  bool save(const fe::FenceAck& a) {
    if (!verify()) return false;
    failed = true;
    const std::string tmp = name_ + ".new";
    const Record r{a, keepfile::fnv(&a, sizeof a)};
    // A leftover temporary from a crash is not a license to drop the hold.
    const int fd = openat(dir_, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    const bool ok = write(fd, &r, sizeof r) == sizeof r && fsync(fd) == 0;
    if (close(fd) || !ok || renameat(dir_, tmp.c_str(), dir_, name_.c_str()) || fsync(dir_)) return false;
    initial_ = false;
    last_ = r;
    if (!read_record(false)) return false;
    current = a;
    failed = false;
    return true;
  }
};
}  // namespace d5
