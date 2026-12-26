// Wave 5 MITNC-1.0, including Section 2. See vendor/wave5/NOTICE and LICENSE-BONELLI-MITNC.
// Single GPU, no model/ring. Compare W2 bytes in cloned workspaces with cache hints off/on.
#include "common/check.h"
#include "kernels/dsk.h"
#include <algorithm>
#include <cstring>
#include <vector>

namespace {
constexpr int E = 19, K = 5120, N = 576, R = dsk::kTopK;
struct Arena {
  std::vector<void*> ptrs;
  template<class T = uint8_t> T* take(size_t n) {
    T* ptr;
    CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
    ptrs.push_back(ptr);
    return ptr;
  }
  template<class T = uint8_t, class F> T* make(int n, F generate) {
    std::vector<T> h(n);
    for (int i = 0; i < n; ++i) h[i] = generate(i);
    auto* p = take<T>(n);
    CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }
  ~Arena() { for (auto* p : ptrs) CUDA_CHECK(cudaFree(p)); }
};

size_t differences(const uint8_t* a, const uint8_t* b, size_t n) {
  std::vector<uint8_t> x(1 << 20), y(x.size());
  size_t count = 0;
  for (size_t i = 0; i < n; i += x.size()) {
    const size_t len = std::min(x.size(), n - i);
    CUDA_CHECK(cudaMemcpy(x.data(), a + i, len, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(y.data(), b + i, len, cudaMemcpyDeviceToHost));
    if (std::memcmp(x.data(), y.data(), len))
      for (size_t j = 0; j < len; ++j) count += x[j] != y[j];
  }
  return count;
}

enum Mode { ordered, grouped, native_strip, fast_strip };
void run(int m, Mode mode, bool coded) {
  const bool fast = mode == fast_strip, strip = mode >= native_strip;
  Arena a;
  unsigned seed = 203;
  auto byte = [&](int) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return seed >> 24;
  };
  auto scales = [&](int count) {
    return a.make(count, [&](int i) { return i / 32 % 19 == 0 ? 120 : 122 + (byte(i) & 1); });
  };
  auto* x = a.make(m * K / (fast ? 2 : 1), [&](int i) { return byte(i) & (fast ? 255 : 191); });
  auto* xs = scales(m * (K / 32));
  auto* idx = a.make<int>(m * R, [](int i) { return (i / R + i % R) % E; });
  // Keep six real routes. On atomic paths only one pick per token contributes,
  // so scheduling cannot change the sum. This is not a multi-add parity claim.
  auto* wt = a.make<float>(m * R, [&](int i) {
    return strip && i % R != (i / R) % R ? 0.f : (1 + i % 5) / 16.f;
  });
  dsk::MoeWeights w{};
  w.w1 = a.make(E * N * K / 2, byte); w.s1 = scales(E * N * (K / 32));
  w.w3 = a.make(E * N * K / 2, byte); w.s3 = scales(E * N * (K / 32));
  w.w2 = a.make(E * K * N / 2, byte); w.s2 = scales(E * K * (N / 32));
  if (coded) {
    auto* code = a.take<uint32_t>(dsk::scale_code_words(E, K, N / 32));
    int base;
    const double share = dsk::scale_code(w.s2, E, K, N / 32, code, &base, nullptr);
    if (!(share > 0 && share < 1)) die("missing mixed raw/coded W2 groups");
    w.c2 = {code, base * 0x01010101u};
  }
  dsk::PrefillTuning tuning;
  tuning.dgrp = mode == grouped ? 10 : 0;
  dsk::prefill_tuning(tuning);
  const size_t n = dsk::moe_prefill_workspace_bytes(m, E);
  auto* left = a.take(n);
  auto* right = a.take(n);
  CUDA_CHECK(cudaMemset(left, 0xa5, n));
  dsk::MoePCfg cfg;
  cfg.phases = 1 | 4;
  cfg.fp4_act = fast;
  dsk::moe_prefill(x, xs, m, idx, wt, E, w, left, nullptr, nullptr, cfg);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(right, left, n, cudaMemcpyDeviceToDevice));
  const int cols = fast ? 256 : strip ? 512 : 1280;
  const size_t bytes = strip ? size_t(m) * cols * (fast ? 2 : 4) : n;
  auto* ref = strip ? a.take(bytes) : left;
  auto* trial = strip ? a.take(bytes) : right;
  if (strip) {
    CUDA_CHECK(cudaMemset(ref, 0, bytes));
    CUDA_CHECK(cudaMemset(trial, 0, bytes));
  }
  auto launch = [&](uint8_t* ws, uint8_t* output, bool reuse) {
    if (strip) {
      dsk::moe_prefill_down_at(ws, m, E, w, output, fast, K - cols, cols, nullptr, fast, reuse);
    } else {
      cfg.phases = 8;
      cfg.col0 = K - cols;
      cfg.cols = cols;
      cfg.w2_reuse = reuse;
      dsk::moe_prefill(x, xs, m, idx, wt, E, w, ws, nullptr, nullptr, cfg);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  };
  launch(left, ref, false);
  if (differences(ref, trial, bytes) < size_t(m) * cols / 2) die("missing W2 output");
  launch(right, trial, true);
  const size_t diff = differences(ref, trial, bytes);
  std::printf("M=%d mode=%d coded=%d unequal_bytes=%zu\n", m, int(mode), coded, diff);
  if (diff || (strip && differences(left, right, n))) die("W2 mismatch");
}
}  // namespace

int main() {
  for (int m : {2521, 8192})
    for (Mode mode : {ordered, grouped, native_strip, fast_strip})
      for (bool coded : {false, true}) run(m, mode, coded);
}
