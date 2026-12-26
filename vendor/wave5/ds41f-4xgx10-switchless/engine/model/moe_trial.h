#pragma once
// Isolated research variant. Source and derivatives subject to Bonelli Systems
// MITNC-1.0, including section 2. See vendor/wave5/NOTICE and LICENSE-BONELLI-MITNC.
// Identical build on every rank; do not mix collectives or cache generations.
#ifndef DSGB10_TRIAL_E3
#define DSGB10_TRIAL_E3 0
#endif
#ifndef DSGB10_TRIAL_Q1_MASK
#define DSGB10_TRIAL_Q1_MASK 0ULL
#endif
#ifndef DSGB10_TRIAL_E2
#define DSGB10_TRIAL_E2 0
#endif
#ifndef DSGB10_TRIAL_E1
#define DSGB10_TRIAL_E1 0
#endif
static_assert((DSGB10_TRIAL_Q1_MASK & ~0xfffffULL) == 0, "only encoder layers 0-19");
static_assert(DSGB10_TRIAL_E1 == 0 || DSGB10_TRIAL_E1 == 1);
static_assert(!(DSGB10_TRIAL_E1 && DSGB10_TRIAL_Q1_MASK), "one independent candidate at a time");
static_assert(DSGB10_TRIAL_E2 == 0 || DSGB10_TRIAL_E2 == 1);
static_assert(!(DSGB10_TRIAL_E2 && (DSGB10_TRIAL_E1 || DSGB10_TRIAL_Q1_MASK)), "isolate E2");
static_assert(DSGB10_TRIAL_E3 == 0 || DSGB10_TRIAL_E3 == 1);
static_assert(!(DSGB10_TRIAL_E3 && (DSGB10_TRIAL_E1 || DSGB10_TRIAL_E2 || DSGB10_TRIAL_Q1_MASK)), "isolate E3");
namespace moe_trial {
constexpr bool enabled = DSGB10_TRIAL_E1 || DSGB10_TRIAL_E2 || DSGB10_TRIAL_E3 || DSGB10_TRIAL_Q1_MASK;
// Separate receipts: never treat a Fast W2 result as an Exact control.
enum class W2 { base, exact, fast };
constexpr W2 w2_path(int layer, bool fused, bool fp4, bool dense4, bool wire16,
                     bool at16, bool atomic, bool fp4_active, int rows, int l2, bool reg) {
  if (!DSGB10_TRIAL_E3 || layer < 0 || layer >= 20 || fused || rows < 1 || l2 != 7) return W2::base;
  if (fp4 && fp4_active && atomic && at16 && wire16 && reg && rows >= 1024) return W2::fast;
  if (!fp4 && !fp4_active && !dense4 && !wire16 && !at16) return W2::exact;
  return W2::base;
}
constexpr bool wide_up(int layer, bool fused, bool fp4, bool dense4, bool wire16, bool at16, int slices) {
  return DSGB10_TRIAL_E2 && layer >= 0 && layer < 20 && !fused && !fp4 && !dense4 && !wire16 && !at16 && slices == 1;
}
#if DSGB10_TRIAL_E2
// Shared model/fixture boundary: configure the actual launch field, not a second test predicate.
template<class Config>
inline bool configure_up(Config& cfg, int layer, bool fused, bool fp4, bool dense4,
                         bool wire16, bool at16, int slices) {
  cfg.wide_up = !cfg.fp4_act && wide_up(layer, fused, fp4, dense4, wire16, at16, slices);
  return cfg.wide_up;
}
#endif
constexpr bool selected(int l) { return l >= 0 && l < 20 && ((DSGB10_TRIAL_Q1_MASK >> l) & 1ULL); }
// The global FP8 override remains authoritative. The new mask cannot alter
// attention, small fused chunks, decoder replay, or an already-native path.
constexpr bool fallback(int l, bool fast, bool det, bool native, int strips, bool fused) {
  return selected(l) && fast && !det && !native && strips > 0 && !fused;
}
constexpr bool overlap(bool dp, bool sh_bulk, bool fp4, bool dense4, bool wire16, bool at16,
                       int slices, bool split) {
  return DSGB10_TRIAL_E1 && dp && sh_bulk && !fp4 && !dense4 && !wire16 && !at16 && slices == 1 && split;
}
}
