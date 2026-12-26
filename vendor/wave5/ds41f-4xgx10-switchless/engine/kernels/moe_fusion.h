#pragma once
// Wave 5 MITNC-1.0 including Section 2; see vendor/wave5/NOTICE and LICENSE-BONELLI-MITNC.
#include <cstddef>
namespace dsk {
// PrefillTuning.down, not the grouped W2 threshold down_m.
constexpr bool combine_fused(int rows, int picks, int width, int down) {
  return down == 0 ? std::size_t(rows) * picks * (256 + width) <= (12u << 20) : down == 2;
}
}  // namespace dsk
