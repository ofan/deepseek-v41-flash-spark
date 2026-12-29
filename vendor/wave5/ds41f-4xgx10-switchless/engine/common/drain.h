#pragma once
// Passive observations only. Never use a sample as a stop/fence acknowledgement.
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace wave5_drain {
using Count = unsigned long long;
struct State {
  Count ready = 0, held = 0, waiting = 0, flights = 0, slots = 0, deferred = 0;
  Count inbox = 0, releases = 0, reading = 0, outbound = 0, hints = 0;
  Count writes = 0, reads = 0, syncs = 0, write_errors = 0, peer = 0;
  // Set before entering a command, cleared only at the blocking work poll.
  Count busy = 1;
};

// Single process per rank. No cross-thread access to scheduler containers,
// pending_ or the spill queue. Never log, call CUDA or wait for I/O under mu.
inline std::mutex mu;
inline State state;
template<class F> inline void update(F f) {
  std::lock_guard<std::mutex> lock(mu);
  f(state);
}
inline State snapshot() {
  std::lock_guard<std::mutex> lock(mu);
  return state;
}
struct Pending {
  Count State::*field;
  explicit Pending(Count State::*p) : field(p) { update([p](State& s) { ++(s.*p); }); }
  ~Pending() { update([this](State& s) { --(s.*field); }); }
  Pending(const Pending&) = delete;
  Pending& operator=(const Pending&) = delete;
};
// Run on the scheduler owner only. Retained session slots are not active.
// Flights may outnumber slots when time slicing. Do not add them together.
template<class Slots, class Flying>
inline void scheduler(const Slots& slots, const Flying& flying, Count ready, Count held,
                      Count waiting, Count deferred) {
  Count active = 0;
  for (auto id : slots) if (id && flying.count(id)) ++active;
  update([&](State& s) {
    s.ready = ready; s.held = held; s.waiting = waiting; s.deferred = deferred;
    s.flights = flying.size(); s.slots = active;
  });
}
inline void report(FILE* stream, int rank, int capacity) {
  using namespace std::chrono;
  const Count ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
  const auto s = snapshot();
  // One bounded record, no prompt, session, request or user identifiers.
  std::fprintf(stream, "wave5_drain_v1 rank=%d pid=%d ms=%llu capacity=%d busy=%llu writes=%llu reads=%llu "
               "syncs=%llu write_errors=%llu peer=%llu ready=%llu held=%llu waiting=%llu flights=%llu "
               "slots=%llu deferred=%llu inbox=%llu releases=%llu reading=%llu outbound=%llu hints=%llu\n",
               rank, int(getpid()), ms, capacity, s.busy, s.writes, s.reads, s.syncs, s.write_errors,
               s.peer, s.ready, s.held, s.waiting, s.flights, s.slots, s.deferred, s.inbox, s.releases,
               s.reading, s.outbound, s.hints);
}
// Emit during long synchronous prefill/decode too. The timer is not a
// scheduler heartbeat. Shutdown wakes it immediately, even between ticks.
class Reporter {
  std::mutex lock_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread thread_;
 public:
  Reporter(bool serving, int rank, int capacity) {
    if (!serving) return;
    thread_ = std::thread([this, rank, capacity] {
      std::unique_lock<std::mutex> lock(lock_);
      while (!cv_.wait_for(lock, std::chrono::seconds(5), [this] { return stop_; })) {
        lock.unlock();
        report(stderr, rank, capacity);
        lock.lock();
      }
    });
  }
  ~Reporter() {
    if (!thread_.joinable()) return;
    { std::lock_guard<std::mutex> lock(lock_); stop_ = true; }
    cv_.notify_one();
    thread_.join();
  }
};
}  // namespace wave5_drain
