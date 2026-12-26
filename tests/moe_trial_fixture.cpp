// CPU-only policy checks, not a numerical parity test.
#include "moe_trial.h"
#include <cassert>
#include <initializer_list>

int main() {
  for (int l = 0; l < 40; ++l) {
    for (int m : {1, 256, 2520, 2521, 4096, 8192, 16384, 65536}) {
      const bool fused = 6 * m * (256 + 576) <= (12 << 20);
      assert(fused == (m <= 2520));
      const int q = ((m + 3) / 4 + 7) & ~7;
      for (int bytes : {5120, 160, 24}) assert(q * bytes % 16 == 0);
      for (int b = 0; b < 1024; ++b) {
        const bool dp = b & 1, sh = b & 2, fast = b & 4, dense = b & 8, wire = b & 16;
        const bool at16 = b & 32, det = b & 64, native = b & 128, split = b & 256;
        const int strips = (b & 512) ? 10 : 0;
        const bool bulk = sh && l < 20 && !fused;
        const bool old_fp4 = fast && !det && !native && strips && !fused && l < 20;
        const bool fallback = moe_trial::fallback(l, fast, det, native, strips, fused);
        assert(fallback == (old_fp4 && ((DSGB10_TRIAL_Q1_MASK >> l) & 1ULL)));
        const bool producer = old_fp4 && !moe_trial::selected(l);
        const bool consumer = fast && !(det || native || fallback) && l < 20 && !fused && strips;
        assert(producer == consumer);
        for (int slices : {1, 2, 4}) {
          bool overlap = moe_trial::overlap(dp, bulk, fast, dense, wire, at16, slices, split);
          assert(overlap == (DSGB10_TRIAL_E1 && dp && bulk && !fast && !dense && !wire && !at16 &&
                             split && slices == 1));
        }
      }
    }
  }
}
