#pragma once
// Passive observations only. Never use a sample as a stop/fence acknowledgement.
#include <atomic>
#include <chrono>
#include <limits>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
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
  Count rdma_chains = 0, rdma_known = 0;
};

// Single process per rank. No cross-thread access to scheduler containers,
// pending_ or the spill queue. Never log, call CUDA or wait for I/O under mu.
inline std::mutex mu;
inline State state;
// D6 is an observation of a sealed D5 interval, NOT a maintenance permit.
// The same mutex protects the binding, transition counter and all D4 gauges.
// Extra increments are safe; losing a transition is not. Zero is sticky poison.
struct Interval {
  Count generation = 1, run = 0, receipt = 0;
  std::chrono::steady_clock::time_point until{};
  void advance() {
    if (generation) generation = generation == std::numeric_limits<Count>::max() ? 0 : generation + 1;
  }
};
inline Interval interval;
inline void unbind() {
  std::lock_guard<std::mutex> lock(mu);
  if (!interval.run) return;
  interval.advance();
  interval.run = interval.receipt = 0;
}
// Rank 0 calls this only after persisting the ACK. Followers bind only after
// collecting the matching GPU/KV witness set and revoke on their next command.
inline void bind_barrier(Count run, Count receipt, const std::atomic<bool>* dead = nullptr) {
  std::lock_guard<std::mutex> lock(mu);
  if (dead && dead->load()) return;
  interval.advance();
  interval.run = run;
  interval.receipt = receipt;
  interval.until = std::chrono::steady_clock::now() + std::chrono::seconds(120);
}

template<class F> inline void update(F f) {
  std::lock_guard<std::mutex> lock(mu);
  interval.advance();
  f(state);
}
// One direct-ring proxy owns all the send CQs. Normally the send tails
// are unsignaled: never interpret pending_cqe==0 as an empty transport.
// In diagnostic mode count an entire RC chain before the first post, even
// during partial retries. Only its successful final completion retires it.
inline std::atomic<Count> proxy_heartbeat_ns{0};
inline Count monotonic_ns() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}
inline void transport_open() {
  update([](State& s) {
    if (s.rdma_known || s.rdma_chains) interval.generation = 0;
    s.rdma_known = 1;
  });
}
inline void transport_close() {
  update([](State& s) { s.rdma_known = 0; });
  unbind();
}
inline void transport_post() {
  update([](State& s) {
    if (!s.rdma_known || s.rdma_chains == std::numeric_limits<Count>::max()) interval.generation = 0;
    else ++s.rdma_chains;
  });
}
inline void transport_complete(Count n) {
  update([=](State& s) {
    if (!s.rdma_known || !n || n > s.rdma_chains) interval.generation = 0;
    else s.rdma_chains -= n;
  });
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
// No fabricated zeroes for external services or an unobserved transport.
// Do not export operation tokens. Collectors must pin PID + boot + systemd
// invocation externally and match all four records to the current D5 ACK.
inline void report_interval(FILE* stream, int rank) {
  using namespace std::chrono;
  State s;
  Interval i;
  Count heartbeat;
  steady_clock::time_point now;
  {
    std::lock_guard<std::mutex> lock(mu);
    heartbeat = proxy_heartbeat_ns.load(std::memory_order_acquire);
    now = steady_clock::now();
    if (!interval.generation || !interval.run || !interval.receipt || now >= interval.until) return;
    s = state;
    i = interval;
  }
  const Count ns = duration_cast<nanoseconds>(now.time_since_epoch()).count();
  const bool known = s.rdma_known && heartbeat && heartbeat <= ns && ns - heartbeat < 500000000ULL;
  std::fprintf(stream, "wave5_interval_v1 rank=%d pid=%d mono_ns=%llu run=%llu receipt=%llu "
               "work_generation=%llu busy=%llu ready=%llu held=%llu waiting=%llu flights=%llu "
               "slots=%llu deferred=%llu inbox=%llu releases=%llu reading=%llu outbound=%llu "
               "hints=%llu writes=%llu reads=%llu syncs=%llu write_errors=%llu peer=%llu "
               "rdma_known=%d rdma_chains=%s\n",
               rank, int(getpid()), ns, i.run, i.receipt, i.generation, s.busy, s.ready, s.held,
               s.waiting, s.flights, s.slots, s.deferred, s.inbox, s.releases, s.reading,
               s.outbound, s.hints, s.writes, s.reads, s.syncs, s.write_errors, s.peer,
               int(known), known ? std::to_string(s.rdma_chains).c_str() : "unknown");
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
      auto next = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!cv_.wait_for(lock, std::chrono::milliseconds(250), [this] { return stop_; })) {
        lock.unlock();
        report_interval(stderr, rank);
        if (std::chrono::steady_clock::now() >= next) {
          report(stderr, rank, capacity);
          next = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        }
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
