#pragma once
// Wave 5 MITNC-1.0 including Section 2; see vendor/wave5/NOTICE and LICENSE-BONELLI-MITNC.
namespace dsk::w2_reuse {
// Prefix of the physical bucket buffer, not expert id order or CTA launch order.
// Select at most half the six-pick payload and at most 8 MiB per rank. This
// bounds bytes given a retention hint, not physical L2 residency or set-aside.
constexpr int hot_rows(int tokens, bool fp4) {
  const int cap = (8 << 20) / (fp4 ? 288 : 576);
  return tokens <= 0 ? 0 : tokens > cap / 3 ? cap : tokens * 3;
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int priority(int limit, int base, int count, int standard) {
  if (!limit) return standard;
  return base + count <= limit ? 2 : 1;  // evict_last / evict_first; no split tile
}
}  // namespace dsk::w2_reuse
