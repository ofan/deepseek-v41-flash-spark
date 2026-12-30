#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "model/sha256.h"

namespace model::detail {
// Only the pinned spellbreak (formerly benthecarman) 1214 adapter, NOT generic PEFT.
// FP32 factors, rank 32, effective multiplier 1. Zero persisted session reuse.
bool ben_enabled();
void check_ben_cache(const std::string& tag, double disk_gib, double keep_gib);
void check_ben_modes(const int (&modes)[4]);
class BenAdapter {
 public:
  BenAdapter(const std::string& file, int rank);
  // L1 E4M3 and natural UE8M0 -> L2 BF16. Strict bind order, four calls per layer.
  std::vector<uint8_t> merge(int layer, const std::string& name, int n, int k,
                             const std::vector<uint8_t>& w, const std::vector<uint8_t>& scales);
  std::string finish();
 private:
  int rank_, count_ = 0;
  std::array<size_t, 160> offsets_{};
  std::vector<float> factors_;
  Sha256 merged_;
};
}  // namespace model::detail
