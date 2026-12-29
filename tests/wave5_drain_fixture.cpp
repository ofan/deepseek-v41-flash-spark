// Host-only check: no CUDA, weights, service or network required.
#include "common/drain.h"
#include <array>
#include <cassert>
#include <set>

int main() {
  using namespace wave5_drain;
  assert(snapshot().busy == 1);
  // One retained session, two live slots and one paused flight without a slot.
  std::array<int, 4> slots{5, 7, 9, 0};
  scheduler(slots, std::set{7, 9, 11}, 2, 3, 4, 1);
  const auto s = snapshot();
  assert(s.slots == 2 && s.flights == 3 && s.ready == 2 && s.held == 3 && s.waiting == 4);
  {
    Pending frame(&State::reading), io(&State::reads);
    assert(snapshot().reading == 1 && snapshot().reads == 1);
    report(stdout, 0, 4);
  }
  assert(snapshot().reading == 0 && snapshot().reads == 0);
  scheduler(slots, std::set<int>{}, 0, 0, 0, 0);
  update([](State& d) { d.busy = 0; ++d.writes; });
  assert(snapshot().slots == 0 && snapshot().flights == 0 && snapshot().writes == 1);
  report(stdout, 1, 4);
  std::thread writer([] { update([](State& d) { --d.writes; }); });
  writer.join();
  assert(snapshot().writes == 0);
  report(stdout, 1, 4);
  Reporter reporter(true, 1, 4);  // immediate shutdown must not wait for the timer
}
