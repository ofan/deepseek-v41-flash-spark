#pragma once
// Isolated research variant. Source and derivatives subject to Bonelli Systems
// MITNC-1.0, including section 2. See vendor/wave5/NOTICE and LICENSE-BONELLI-MITNC.
// Identical build on every rank; do not mix collectives or cache generations.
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
namespace moe_trial {
constexpr bool enabled = DSGB10_TRIAL_E1 || DSGB10_TRIAL_E2 || DSGB10_TRIAL_Q1_MASK;
constexpr bool wide_up(int layer, bool fused, bool fp4, bool dense4, bool wire16, bool at16, int slices) {
  return DSGB10_TRIAL_E2 && layer >= 0 && layer < 20 && !fused && !fp4 && !dense4 && !wire16 && !at16 && slices == 1;
}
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
