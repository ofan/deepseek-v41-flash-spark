// Wave 5 MITNC-1.0 including Section 2; see vendor/wave5/NOTICE and LICENSE-BONELLI-MITNC.
// Host-only companion to the forced projection parity fixture. Link the real
// tuning state and the model's launch configuration; no GPU calls or packs.
#include "kernels/dsk.h"
#include "model/moe_trial.h"
#include <cstdio>
#include <initializer_list>

int main() {
  static_assert(DSGB10_TRIAL_E2 == 1);
  int checked = 0, selected = 0;
  for (int down : {0, 1, 2})
    for (int l2 : {0, 7})
      for (int grouped : {0, 4096}) {
        dsk::PrefillTuning tune;
        tune.down = down;
        tune.l2 = l2;
        tune.down_m = grouped;
        dsk::prefill_tuning(tune);
        for (int m : {1, 256, 2520, 2521, 4097, 8192}) {
          const bool fused = dsk::moe_prefill_fuses(m);
          if (dsk::moe_prefill_down_mode() != down || fused != (down == 2 || (down == 0 && m <= 2520))) return 1;
          for (int layer = -1; layer <= 20; ++layer)
            for (int flags = 0; flags < 32; ++flags)
              for (int slices : {1, 2, 4}) {
                dsk::MoePCfg cfg;
                cfg.fp4_act = flags & 16;
                const bool expected = layer >= 0 && layer < 20 && !fused && !flags && slices == 1;
                cfg.wide_up = !expected;  // also catch a stale true field on a fallback
                const bool path = moe_trial::configure_up(cfg, layer, fused, flags & 1, flags & 2,
                                                          flags & 4, flags & 8, slices);
                if (path != expected || cfg.wide_up != expected) {
                  std::fprintf(stderr, "E2 mismatch down=%d M=%d layer=%d flags=%d slices=%d\n",
                               down, m, layer, flags, slices);
                  return 1;
                }
                ++checked;
                selected += path;
              }
        }
      }
  dsk::prefill_tuning({});
  std::printf("E2 dispatch checks=%d selected=%d\n", checked, selected);
  return checked == 152064 && selected == 720 ? 0 : 1;
}
