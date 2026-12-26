// Isolated E2 correctness test, not a benchmark. Wave 5 MITNC-1.0 incl. Section 2;
// see vendor/wave5/NOTICE and LICENSE-BONELLI-MITNC. No model or ring required.
#include "common/check.h"
#include "kernels/dsk.h"
#include <vector>

namespace {
constexpr int E = 31, K = 5120, N = 576, B = K / 32;

template <class T> T* alloc(size_t count) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  return p;
}

template <class T, class F> T* input(int count, F generate) {
  std::vector<T> h(count);
  for (int i = 0; i < count; ++i) h[i] = generate(i);
  auto* p = alloc<T>(count);
  CUDA_CHECK(cudaMemcpy(p, h.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

__global__ void compare(const uint8_t* a, const uint8_t* b, size_t n, unsigned* out) {
  unsigned diff = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    diff += a[i] != b[i];
  if (diff) atomicAdd(out, diff);
}

unsigned changes(const uint8_t* a, const uint8_t* b, size_t n) {
  auto* d = alloc<unsigned>(1);
  CUDA_CHECK(cudaMemset(d, 0, sizeof(unsigned)));
  compare<<<256, 256>>>(a, b, n, d);
  CUDA_CHECK(cudaGetLastError());
  unsigned result;
  CUDA_CHECK(cudaMemcpy(&result, d, sizeof(result), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d));
  return result;
}

dsk::ScaleCode encode(const uint8_t* s) {
  auto* code = alloc<uint32_t>(dsk::scale_code_words(E, N, B));
  int base;
  const double share = dsk::scale_code(s, E, N, B, code, &base, nullptr);
  if (!(share > 0 && share < 1)) die("expected both coded and raw scale groups");
  return {code, 0x01010101u * base};
}

void run(int m, bool coded, int l2) {
  unsigned seed = 12345;
  auto byte = [&](int) {
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
    return seed >> 24;
  };
  auto* x = input<uint8_t>(m * K, [&](int i) { return byte(i) & 0xbf; }); // finite signed E4M3
  auto* xs = input<uint8_t>(m * B, [&](int i) { return 123 + byte(i) % 3; });
  // Distinct choices, concentrated hot experts plus uneven partial tiles.
  auto* idx = input<int>(m * dsk::kTopK, [](int i) {
    const int row = i / dsk::kTopK;
    return ((row % 3 ? row : 0) + i % dsk::kTopK) % E;
  });
  auto* weights = input<float>(m * dsk::kTopK, [](int i) { return (1 + i % 7) / 32.f; });
  auto scales = [&](int shift) {
    return input<uint8_t>(E * N * B, [&](int i) {
      return ((i / 32 + shift) % 17 == 0) ? 120 : 122 + (byte(i) & 1);
    });
  };
  dsk::MoeWeights w{};
  w.w1 = input<uint8_t>(E * N * K / 2, byte);
  w.w3 = input<uint8_t>(E * N * K / 2, byte);
  w.s1 = scales(0);
  w.s3 = scales(7);
  if (coded) {
    w.c1 = encode(w.s1);
    w.c3 = encode(w.s3);
  }
  dsk::PrefillTuning tuning;
  tuning.l2 = l2;
  dsk::prefill_tuning(tuning);
  const size_t n = dsk::moe_prefill_workspace_bytes(m, E);
  auto* ref = alloc<uint8_t>(n);
  auto* trial = alloc<uint8_t>(n);
  auto launch = [&](void* ws, int phases, bool wide) {
    dsk::MoePCfg cfg;
    cfg.phases = phases;
    cfg.wide_up = wide;
    dsk::moe_prefill(x, xs, m, idx, weights, E, w, ws, nullptr, nullptr, cfg);
    CUDA_CHECK(cudaDeviceSynchronize());
  };
  // Bucket only once: atomic scatter order is not an invariant. Clone BEFORE
  // either projection, so the candidate cannot inherit the reference output.
  CUDA_CHECK(cudaMemset(ref, 0xa5, n));
  launch(ref, 1, false);
  CUDA_CHECK(cudaMemcpy(trial, ref, n, cudaMemcpyDeviceToDevice));
  launch(ref, 4, false);
  if (changes(ref, trial, n) < size_t(m) * dsk::kTopK * N / 2) die("missing reference writes");
  launch(trial, 4, true);
  const unsigned diff = changes(ref, trial, n);
  std::printf("M=%d coded=%d L2=%d unequal_bytes=%u\n", m, coded, l2, diff);
  if (diff) die("E2 workspace mismatch");
  for (auto* p : {x, xs, ref, trial}) CUDA_CHECK(cudaFree(p));
  for (auto* p : {w.w1, w.w3, w.s1, w.s3}) CUDA_CHECK(cudaFree(const_cast<uint8_t*>(p)));
  if (coded) for (auto* p : {w.c1.code, w.c3.code}) CUDA_CHECK(cudaFree(const_cast<uint32_t*>(p)));
  CUDA_CHECK(cudaFree(idx));
  CUDA_CHECK(cudaFree(weights));
}
}  // namespace

int main() {
  for (int m : {2521, 4097, 8192})
    for (bool coded : {false, true})
      for (int l2 : {0, 7}) run(m, coded, l2);
}
