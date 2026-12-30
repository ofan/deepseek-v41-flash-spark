#pragma once
// D5: CPU-only wire and barrier validation. No samples, timers or request
// counters can stand in for a witness from each TP command owner.
#include "common/frontend_protocol.h"
#include <array>

namespace d5 {
struct Witness {
  uint64_t token, run, bytes;
  uint32_t rank, error;
};
using Ranks = std::array<Witness, fe::kFenceRanks>;
inline fe::FenceAck collect(const fe::FenceRequest& r, const Ranks& ranks) {
  fe::FenceAck a{r.token, r.expect_run_id, 0, 0, fe::kFenceFenced, fe::kFenceRankMissing, 0, fe::kFenceRanks};
  if (!r.token || !r.expect_run_id || r.op != fe::kFenceEnter || r.expected_ranks != ranks.size()) return a;
  for (uint32_t i = 0; i < ranks.size(); ++i) {
    const auto& w = ranks[i];
    if (w.rank != i || w.run != a.run_id || w.token != a.token || w.bytes > UINT64_MAX - a.kv_bytes) return a;
    if (w.error) {
      if (w.error == fe::kFenceGpuSync || w.error == fe::kFenceKvSync) a.error = w.error;
      return a;
    }
    a.kv_bytes += w.bytes;
    a.rank_mask |= 1u << i;
  }
  a.error = fe::kFenceOk;
  a.state = fe::kFenceAcked;
  a.receipt = fe::fence_receipt(a.token, a.run_id, a.kv_bytes, a.state, a.rank_mask, a.expected_ranks);
  return a;
}
}  // namespace d5
