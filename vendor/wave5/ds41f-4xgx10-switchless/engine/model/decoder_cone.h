// Cold serial trial only; no inference about numerical parity from reachability.
#pragma once
#include "model/config.h"

namespace model::cone {
constexpr int first = 20;
constexpr int window = 128;
constexpr int chunk = 8192;
// The only global decoder pool is computed from the encoder output at L20.
// Each local attention adds at most window-1 predecessors. This also covers
// the final 128 input KV rows of the last layer (19 * 127 + 128).
static_assert([] {
  for (int l = first; l < kLayers; ++l)
    if (kv_source(l) != first || kv_src(l) != (l == first) || engram_layer(l)) return false;
  return ratio_of(first) == 1;
}());
constexpr int extent = 1 + (kLayers - first) * (window - 1);
// Round DOWN to preserve the reference's chunk shapes; end is the sample
// boundary, not necessarily the prompt length. Zero means full forward.
constexpr int start(int end) { return end < extent ? 0 : ((end - extent) / chunk) * chunk; }
constexpr bool snapshot_ok(int boundary, int pos) { return !boundary || pos - boundary >= extent; }
}  // namespace model::cone
