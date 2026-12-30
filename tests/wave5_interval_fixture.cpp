// CPU fixture. No network, GPU, or real RDMA. The reader, D5 store,
// writer and counter implementation are production code.
#include "fixture_helpers.inc"
using namespace wave5_drain;

static std::string row() {
  char* buf = nullptr;
  size_t len = 0;
  FILE* f = open_memstream(&buf, &len);
  assert(f);
  report_interval(f, 0);
  assert(!fclose(f));
  std::string out(buf, len);
  free(buf);
  return out;
}
static Count generation() {
  std::lock_guard<std::mutex> lock(wave5_drain::mu);
  return interval.generation;
}
static void settle() {
  for (int i = 0; i < 500; ++i) {
    auto s = snapshot();
    if (!s.reading && !s.outbound) return;
    usleep(2000);
  }
  abort();
}
int main(int argc, char**) {
  signal(SIGPIPE, SIG_IGN);
  alarm(50);
  const auto file = std::filesystem::absolute("store").string();
  setenv("DSGB10_FENCE_FILE", file.c_str(), 1);
  { std::ofstream(file) << "D5 OPEN\n"; assert(!chmod(file.c_str(), 0600)); }
  Io io("reader.sock", {'H'});
  connect_io();
  request({0, 0, kFenceStatus, 4});
  auto run = ack().run_id;
  assert(row().empty());
  FenceRequest enter{7, run, kFenceEnter, 4};
  request(enter);
  auto a = pump(io, good);
  assert(fence_ack_matches(enter, a));
  settle();
  update([](auto& s) { s.busy = 0; });
  assert(row().find("rdma_known=0 rdma_chains=unknown") != std::string::npos);
  assert(row().find("token=") == std::string::npos);
  if (argc > 1) {
    // Real reporter and repeated scheduler control wakes. No RDMA provider.
    auto initial = generation();
    Reporter reporter(true, 0, 16);
    for (int i = 0; i < 630; ++i) {
      assert(io.service_fence(true, [](auto) -> FenceAck { abort(); }));
      assert(initial == generation());
      usleep(50000);
    }
    close(client);
    return 0;
  }
  auto start = generation();
  submit(12); rejected(12); settle();
  assert(generation() >= start + 4 && !snapshot().inbox);
  start = generation();
  std::vector<std::thread> pool;
  for (int t = 0; t < 4; ++t) pool.emplace_back([] {
    for (int i = 0; i < 1000; ++i) { Pending io(&State::writes); }
  });
  for (auto& th : pool) th.join();
  assert(generation() == start + 8000 && snapshot().writes == 0);
  transport_open();
  proxy_heartbeat_ns = monotonic_ns();
  transport_post(); transport_post();
  assert(row().find("rdma_known=1 rdma_chains=2") != std::string::npos);
  transport_complete(2);
  assert(row().find("rdma_known=1 rdma_chains=0") != std::string::npos);
  proxy_heartbeat_ns = monotonic_ns() - 600000000ULL;
  assert(row().find("rdma_known=0 rdma_chains=unknown") != std::string::npos);
  request({7, run, kFenceClear, 4}); assert(!ack().error);
  assert(row().empty());
  enter.token = 8; request(enter);
  // Lost frontend while the GPU/KV synchronizer is still running: a saved
  // ACK must not produce a newly bound series on the replacement socket.
  bool replaced = false;
  for (int i = 0; i < 500 && !replaced; ++i) {
    io.service_fence(true, [&](auto req) {
      close(client); connect_io(); replaced = true; return good(req);
    });
    usleep(2000);
  }
  assert(replaced && row().empty());
  close(client);
  transport_close();
  // Exercise expiry, wrap and CQ underflow in detached interval state.
  Interval counter;
  counter.generation = std::numeric_limits<Count>::max();
  counter.advance(); counter.advance(); assert(counter.generation == 0);
  bind_barrier(1, 2);
  { std::lock_guard<std::mutex> lock(wave5_drain::mu); interval.until = {}; }
  assert(row().empty());
  transport_open(); bind_barrier(1, 3); transport_complete(1);
  assert(row().empty() && generation() == 0);
}
