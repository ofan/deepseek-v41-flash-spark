// Use the production Unix reader/writer and fence state machine. Only the
// TP command owner is simulated; this is NOT a physical drain receipt.
#include <bits/stdc++.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include "common/drain.h"
#include "server/fence_store.h"
namespace model { constexpr int kVocab = 129280; }
void pin_self(int) {}
double now_s() { return 0; }
[[noreturn]] void die(const char*, ...) { abort(); }
#include "reader.inc"

using namespace fe;
static int client;
static void connect_io() {
  client = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  strcpy(addr.sun_path, "reader.sock");
  assert(connect(client, (sockaddr*)&addr, sizeof addr) == 0);
  char hello;
  assert(read(client, &hello, 1) == 1 && hello == 'H');
}
static void send_frame(std::vector<char> f) { assert(write_all(client, f.data(), f.size())); }
static void request(FenceRequest r) { send_frame(Frame(kFence).add(&r).take()); }
static void submit(uint64_t id) {
  SubmitHeader h{};
  h.req_id = id;
  h.session_id = 66;
  h.n_prompt = 1;
  uint32_t t = 1;
  send_frame(Frame(kSubmit).add(&h).add(&t).take());
}
static bool ready(int ms) { pollfd fd{client, POLLIN, 0}; return poll(&fd, 1, ms) > 0; }
template<class T> static T recv_frame(uint16_t type, int extra = 0) {
  FrameHeader h{};
  T v{};
  assert(ready(2000) && read_all(client, &h, sizeof h) && h.type == type && h.size == sizeof v + extra);
  assert(read_all(client, &v, sizeof v));
  return v;
}
static FenceAck ack() { return recv_frame<FenceAck>(kFenceAck); }
static void rejected(uint64_t id) {
  char msg[14];
  auto d = recv_frame<DoneHeader>(kDone, sizeof msg);
  assert(d.req_id == id && d.reason == kError && d.error_len == sizeof msg);
  assert(read_all(client, msg, sizeof msg) && std::string(msg, sizeof msg) == "ingress fenced");
}
static d5::Ranks ranks(const FenceRequest& r) {
  d5::Ranks v{};
  for (unsigned i = 0; i < 4; ++i) v[i] = {r.token, r.expect_run_id, 10 + i, i, 0};
  return v;
}
static auto good(const FenceRequest& r) { return d5::collect(r, ranks(r)); }
template<class F> static FenceAck pump(Io& io, F f) {
  for (int i = 0; i < 500 && !ready(2); ++i) io.service_fence(true, f);
  return ack();
}
int main(int argc, char**) {
  signal(SIGPIPE, SIG_IGN);
  alarm(20);
  const std::string file = std::filesystem::absolute("store").string();
  setenv("DSGB10_FENCE_FILE", file.c_str(), 1);
  { d5::Store missing; assert(missing.failed); }
  { std::ofstream(file) << "D5 OPEN\n"; assert(!chmod(file.c_str(), 0600)); }
  { std::ofstream("store.new") << "truncated"; d5::Store interrupted; assert(interrupted.failed); }
  assert(unlink("store.new") == 0);
  if (argc > 1) {  // Rust EngineClient and Gate integration fixture
    HelloEngine hello{kVersion, 2048, model::kVocab, 1, 16, 0};
    Io io("reader.sock", Frame(kHelloEngine).add(&hello).take());
    while (!std::filesystem::exists("end")) {
      io.service_fence(true, good);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return 0;
  }
  FenceRequest status{0, 0, kFenceStatus, 4}, enter{7, 0, kFenceEnter, 4};
  {
    Io io("reader.sock", {'H'});
    { d5::Store other; assert(other.failed); }
    connect_io();
    request(status);
    auto a = ack();
    assert(fence_ack_matches(status, a) && a.state == kFenceOpen);
    request(enter); assert(ack().error == kFenceBadRequest);
    send_frame(Frame(kFence).take()); assert(ack().error == kFenceBadRequest);
    enter.expect_run_id = a.run_id;
    submit(41); request(enter); submit(42); rejected(42);
    // Accepted work is not lost, and no acknowledgement precedes cleanup.
    auto forbidden = [](auto) -> FenceAck { abort(); };
    io.service_fence(true, forbidden);
    Event e;
    assert(io.pop(e, 1000) && e.rq.h.req_id == 41 && !io.pop(e, 0));
    io.service_fence(false, forbidden);
    assert(!ready(30));
    request(status); a = ack(); assert(a.state == kFenceFenced && !a.rank_mask && !a.receipt);
    request({7, a.run_id, kFenceClear, 4}); assert(ack().error == kFenceBusy);
    auto bad = [](auto r) { auto v = ranks(r); v[2] = {}; return d5::collect(r, v); };
    assert(pump(io, bad).error == kFenceRankMissing);
    submit(43); rejected(43);
    request({7, a.run_id, kFenceClear, 4}); assert(ack().error == kFenceClearRefused);
    request(enter);
    a = pump(io, [](auto r) {
      // The reader still rejects during the actual collective.
      submit(44); rejected(44); return good(r);
    });
    assert(fence_ack_matches(enter, a) && a.kv_bytes == 46 && a.rank_mask == 15);
    auto forged = a; forged.receipt ^= 1; assert(!fence_ack_matches(enter, forged));
    for (int i = 0; i < 5; ++i) {
      auto v = ranks(enter);
      if (i == 0) v[1].token++;
      if (i == 1) v[1].rank++;
      if (i == 2) v[1].run++;
      if (i == 3) v[1].error = kFenceKvSync;
      if (i == 4) v[1].error = kFenceGpuSync;
      assert(!fence_ack_matches(enter, d5::collect(enter, v)));
    }
    close(client); connect_io(); submit(45); rejected(45);
    request(status); assert(ack().receipt == a.receipt);
    request({9, a.run_id, kFenceClear, 4}); assert(ack().error == kFenceClearRefused);
    close(client);
  }
  {
    Io io("reader.sock", {'H'});
    connect_io(); submit(46); rejected(46);
    request(status); auto a = ack();
    assert(a.state == kFenceFenced && a.token == 7 && !a.receipt && a.run_id != enter.expect_run_id);
    request(enter); assert(ack().error == kFenceRunMismatch);
    enter.expect_run_id = a.run_id;
    request(enter); assert(fence_ack_matches(enter, pump(io, good)));
    FenceRequest clear{7, a.run_id, kFenceClear, 4};
    request(clear); assert(fence_ack_matches(clear, ack()));
    request(enter); assert(ack().error == kFenceStaleToken);
    submit(47); Event e; assert(io.pop(e, 1000) && e.rq.h.req_id == 47);
    std::ofstream(file) << "damaged";
    request(status); assert(ack().error == kFencePersist);
    submit(48); rejected(48); close(client);
  }
  { d5::Store damaged; assert(damaged.failed); }
  std::cout << "PASS actual reader: pre-cutoff work preserved; post-cutoff rejected; TP witness validation; "
               "disconnect/restart held; stale/clear/damaged store fail closed\n";
}
