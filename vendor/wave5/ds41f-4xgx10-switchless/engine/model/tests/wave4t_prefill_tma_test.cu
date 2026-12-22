#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/w4p_tma.cuh"

namespace dsk {
// Wave 4T test hooks defined in engine/kernels/prefill.cu (no dsk.h edit needed).
int pf_moe_tma_mode();
void set_pf_moe_tma_override(int mode);
bool gemm_fp8_nseg2_tma_variant_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int K,
                                  cudaStream_t st, int variant);
bool gemm_fp8_swiglu_tma_variant_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                                   const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs,
                                   cudaStream_t st, int variant);
bool moe_up_128r_fp4_variant_p(const uint8_t* xq4, const uint8_t* xs4, int M, int E, const MoeWeights& w,
                               const int* ntiles128, const int4* tiles128, const int* perm_tok, const float* perm_w,
                               uint8_t* hq, uint8_t* hs, int maxt128, cudaStream_t st, int variant, bool cs);
bool moe_down_g_at_fp4_variant_p(int E, const MoeWeights& w, const int* ntiles, const int4* tiles,
                                 const int* perm_tok, const uint8_t* hq, const uint8_t* hs, void* y_strip, int col0,
                                 int cols, int maxt, cudaStream_t st, int variant, bool cs, bool bf16_strip);
}  // namespace dsk

namespace {

constexpr int kDim = 5120;
constexpr int kInter = 576;
constexpr int kKB1 = kDim / 32;    // 160
constexpr int kKB2 = kInter / 32;  // 18
constexpr int kP1 = kDim / 64;     // 80
constexpr int kP2 = kInter / 64;   // 9
constexpr size_t kW13 = (size_t)kInter * kDim / 2;
constexpr size_t kS13 = (size_t)kInter * kKB1;
constexpr size_t kW2 = (size_t)kDim * kInter / 2;
constexpr size_t kS2 = (size_t)kDim * kKB2;
constexpr int kT13 = kInter / 16;
constexpr int kT2 = kDim / 16;
constexpr int kB13 = dsk::code_block_words(kP1);
constexpr int kB2 = dsk::code_block_words(kP2);
constexpr int kE = 64;  // < 1.5 GiB total GPU footprint (90 MiB/matrix >> 24 MiB L2)

__global__ void k_fill_bytes_fp8(uint8_t* xq, uint8_t* xs, uint8_t* w0, uint8_t* s0, uint8_t* w1, uint8_t* s1,
                                 size_t n_xq, size_t n_xs, size_t n_w, size_t n_s) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  auto hash = [](size_t x) -> uint32_t {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x;
  };
  auto to_e4m3 = [](uint32_t r) -> uint8_t {
    const uint8_t sign = (uint8_t)((r & 1u) << 7);
    const uint8_t exp = (uint8_t)(((r >> 1) % 7u) + 3u);
    const uint8_t mant = (uint8_t)((r >> 4) & 7u);
    return (uint8_t)(sign | (exp << 3) | mant);
  };
  for (size_t i = idx; i < n_xq; i += stride) xq[i] = to_e4m3(hash(i + 17u));
  for (size_t i = idx; i < n_xs; i += stride) xs[i] = (uint8_t)(124u + (hash(i + 71u) % 5u));
  for (size_t i = idx; i < n_w; i += stride) {
    w0[i] = to_e4m3(hash(i + 1000003u));
    w1[i] = to_e4m3(hash(i + 2000033u));
  }
  for (size_t i = idx; i < n_s; i += stride) {
    s0[i] = (uint8_t)(124u + (hash(i + 99991u) % 5u));
    s1[i] = (uint8_t)(124u + (hash(i + 199999u) % 5u));
  }
}

__global__ void k_fill_fp4(uint8_t* xq, uint8_t* xs, uint8_t* w1, uint8_t* s1, uint8_t* w3, uint8_t* s3,
                           uint8_t* w2, uint8_t* s2, uint8_t* hq, uint8_t* hs,
                           size_t n_xq, size_t n_xs, size_t n_w13, size_t n_s13,
                           size_t n_w2, size_t n_s2, size_t n_hq, size_t n_hs) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  auto hash = [](size_t x) -> uint32_t {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x;
  };
  for (size_t i = idx; i < n_xq; i += stride) xq[i] = (uint8_t)(hash(i + 13u) & 0xFFu);
  for (size_t i = idx; i < n_xs; i += stride) xs[i] = (uint8_t)(125u + (hash(i + 41u) % 4u));
  for (size_t i = idx; i < n_w13; i += stride) {
    w1[i] = (uint8_t)(hash(i + 3000017u) & 0xFFu);
    w3[i] = (uint8_t)(hash(i + 4000037u) & 0xFFu);
  }
  for (size_t i = idx; i < n_s13; i += stride) {
    s1[i] = (uint8_t)(125u + (hash(i + 77711u) % 4u));
    s3[i] = (uint8_t)(125u + (hash(i + 88811u) % 4u));
  }
  for (size_t i = idx; i < n_w2; i += stride) w2[i] = (uint8_t)(hash(i + 5000011u) & 0xFFu);
  for (size_t i = idx; i < n_s2; i += stride) s2[i] = (uint8_t)(125u + (hash(i + 99923u) % 4u));
  for (size_t i = idx; i < n_hq; i += stride) hq[i] = (uint8_t)(hash(i + 6000011u) & 0xFFu);
  for (size_t i = idx; i < n_hs; i += stride) hs[i] = (uint8_t)(125u + (hash(i + 11129u) % 4u));
}

__global__ void k_fill_codes(uint32_t* c, size_t n_tiles, int P, int B, uint32_t seed) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_tiles) return;
  uint32_t* blk = c + t * B;
  // Deterministic mix of coded steps (bit=0) and raw steps (bit=1)
  uint32_t x = (uint32_t)t * 2654435761u ^ seed;
  for (int p = 0; p < P; ++p) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    blk[p] = x;
  }
  const int fw = (P + 31) / 32;
  for (int i = 0; i < fw; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    blk[P + i] = x;
  }
}

__global__ void k_cmp_u8(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* mm) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  unsigned long long local = 0;
  for (size_t i = idx; i < n; i += stride) local += (a[i] != b[i]);
  if (local) atomicAdd(mm, local);
}

__global__ void k_cmp_u16(const uint16_t* a, const uint16_t* b, size_t n, unsigned long long* mm) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  unsigned long long local = 0;
  for (size_t i = idx; i < n; i += stride) local += (a[i] != b[i]);
  if (local) atomicAdd(mm, local);
}

__global__ void k_cmp_f32_bits(const float* a, const float* b, size_t n, unsigned long long* mm, float* max_abs) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  unsigned long long local = 0;
  float lm = 0.0f;
  const uint32_t* au = reinterpret_cast<const uint32_t*>(a);
  const uint32_t* bu = reinterpret_cast<const uint32_t*>(b);
  for (size_t i = idx; i < n; i += stride) {
    if (au[i] != bu[i]) {
      ++local;
      const float d = fabsf(a[i] - b[i]);
      if (isnan(d) || d > lm) lm = isnan(d) ? INFINITY : d;
    }
  }
  if (local) atomicAdd(mm, local);
  if (lm > 0.0f) {
    unsigned int* addr = reinterpret_cast<unsigned int*>(max_abs);
    unsigned int cur = *addr;
    while (lm > __uint_as_float(cur)) {
      const unsigned int old = atomicCAS(addr, cur, __float_as_uint(lm));
      if (old == cur) break;
      cur = old;
    }
  }
}

unsigned long long cmp_u8(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* d_mm) {
  CUDA_CHECK(cudaMemset(d_mm, 0, sizeof(unsigned long long)));
  k_cmp_u8<<<192, 256>>>(a, b, n, d_mm);
  unsigned long long h = 0;
  CUDA_CHECK(cudaMemcpy(&h, d_mm, sizeof(h), cudaMemcpyDeviceToHost));
  return h;
}

unsigned long long cmp_u16(const uint16_t* a, const uint16_t* b, size_t n, unsigned long long* d_mm) {
  CUDA_CHECK(cudaMemset(d_mm, 0, sizeof(unsigned long long)));
  k_cmp_u16<<<192, 256>>>(a, b, n, d_mm);
  unsigned long long h = 0;
  CUDA_CHECK(cudaMemcpy(&h, d_mm, sizeof(h), cudaMemcpyDeviceToHost));
  return h;
}

std::pair<unsigned long long, float> cmp_f32(const float* a, const float* b, size_t n, unsigned long long* d_mm,
                                             float* d_max) {
  CUDA_CHECK(cudaMemset(d_mm, 0, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(d_max, 0, sizeof(float)));
  k_cmp_f32_bits<<<192, 256>>>(a, b, n, d_mm, d_max);
  unsigned long long h = 0;
  float mx = 0.0f;
  CUDA_CHECK(cudaMemcpy(&h, d_mm, sizeof(h), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&mx, d_max, sizeof(mx), cudaMemcpyDeviceToHost));
  return {h, mx};
}

template <typename Fn>
float bench_ms(Fn&& fn, int warmup, int iters, cudaEvent_t ev0, cudaEvent_t ev1) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaEventRecord(ev0, 0));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(ev1, 0));
  CUDA_CHECK(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
  return ms / (float)iters;
}

struct RoutePlan {
  std::vector<int4> tiles;
  std::vector<int> perm_tok;
  std::vector<float> perm_w;
  int total_rows = 0;
};

// Realistic routed expert assignment: active experts per token distributed across kE experts,
// bucketed by expert in descending count order, split into tiles of `tile_rows`.
// When `unique_tokens` is true, each pick maps to a distinct token index (deterministic FP32 atomic sum).
RoutePlan make_route_plan(int M, int active_per_tok, int E, int tile_rows, bool unique_tokens,
                          const std::vector<int>& forced_counts = {}) {
  RoutePlan rp;
  std::vector<std::vector<std::pair<int, float>>> buckets(E);
  if (!forced_counts.empty()) {
    int tok = 0;
    for (int e = 0; e < (int)forced_counts.size() && e < E; ++e) {
      for (int j = 0; j < forced_counts[e]; ++j) {
        const int t = unique_tokens ? tok : (tok % std::max(1, M));
        buckets[e].push_back({t, 0.125f + 0.03125f * (float)((tok + e) % 7)});
        ++tok;
      }
    }
  } else {
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < active_per_tok; ++k) {
        const int e = (m * 13 + k * 7 + (m >> 3) * 3) % E;
        const int t = unique_tokens ? (m * active_per_tok + k) : m;
        buckets[e].push_back({t, 1.0f / (float)active_per_tok});
      }
    }
  }
  std::vector<int> order(E);
  for (int e = 0; e < E; ++e) order[e] = e;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return buckets[a].size() > buckets[b].size(); });

  for (int e : order) {
    const auto& b = buckets[e];
    if (b.empty()) continue;
    const int base = (int)rp.perm_tok.size();
    for (const auto& pr : b) {
      rp.perm_tok.push_back(pr.first);
      rp.perm_w.push_back(pr.second);
    }
    const int cnt = (int)b.size();
    for (int off = 0; off < cnt; off += tile_rows) {
      const int rows = std::min(tile_rows, cnt - off);
      rp.tiles.push_back(make_int4(e, base + off, rows, cnt));
    }
  }
  rp.total_rows = (int)rp.perm_tok.size();
  return rp;
}

}  // namespace

int main(int argc, char** argv) {
  bool do_bench = true;
  int warmup = 10;
  int iters = 50;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("=== Wave 4T Prefill TMA Test (%s, sm_%d%d, SMs=%d, smem/SM=%zu B, optin=%zu B) ===\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlockOptin);

  const std::vector<int> ms_all = {17, 65, 128, 512, 1024, 2048, 4096};
  const std::vector<int> ms_bench = do_bench ? ms_all : std::vector<int>{};
  int failures = 0;

  unsigned long long* d_mm = nullptr;
  float* d_max = nullptr;
  CUDA_CHECK(cudaMalloc(&d_mm, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_max, sizeof(float)));
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // ==================== PART 1: FP8 nseg=2 & kEpiSwiglu ====================
  {
    constexpr int kMaxM = 4096;
    constexpr int kMaxN = 2304;  // covers wqa(1280)+wkv(512) and shared expert DP(2304) & per-rank(576)
    uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_w0 = nullptr, *d_s0 = nullptr, *d_w1 = nullptr, *d_s1 = nullptr;
    __nv_bfloat16 *d_y0_ref = nullptr, *d_y1_ref = nullptr, *d_y0_got = nullptr, *d_y1_got = nullptr;
    uint8_t *d_hq_ref = nullptr, *d_hs_ref = nullptr, *d_hq_got = nullptr, *d_hs_got = nullptr;

    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)kMaxM * kDim));
    CUDA_CHECK(cudaMalloc(&d_xs, (size_t)kMaxM * kKB1));
    CUDA_CHECK(cudaMalloc(&d_w0, (size_t)kMaxN * kDim));
    CUDA_CHECK(cudaMalloc(&d_s0, (size_t)(kMaxN / 32) * kKB1));
    CUDA_CHECK(cudaMalloc(&d_w1, (size_t)kMaxN * kDim));
    CUDA_CHECK(cudaMalloc(&d_s1, (size_t)(kMaxN / 32) * kKB1));
    CUDA_CHECK(cudaMalloc(&d_y0_ref, (size_t)kMaxM * 1280 * 2));
    CUDA_CHECK(cudaMalloc(&d_y1_ref, (size_t)kMaxM * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_y0_got, (size_t)kMaxM * 1280 * 2));
    CUDA_CHECK(cudaMalloc(&d_y1_got, (size_t)kMaxM * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_hq_ref, (size_t)kMaxM * kMaxN));
    CUDA_CHECK(cudaMalloc(&d_hs_ref, (size_t)kMaxM * (kMaxN / 32)));
    CUDA_CHECK(cudaMalloc(&d_hq_got, (size_t)kMaxM * kMaxN));
    CUDA_CHECK(cudaMalloc(&d_hs_got, (size_t)kMaxM * (kMaxN / 32)));

    k_fill_bytes_fp8<<<256, 256>>>(d_xq, d_xs, d_w0, d_s0, d_w1, d_s1,
                                   (size_t)kMaxM * kDim, (size_t)kMaxM * kKB1,
                                   (size_t)kMaxN * kDim, (size_t)(kMaxN / 32) * kKB1);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 1A: nseg=2 (wqa 1280 + wkv 512, K=5120)
    printf("\n--- FP8 nseg=2 (wqa=1280 + wkv=512, K=5120) ---\n");
    for (int M : ms_all) {
      const dsk::Fp8Seg seg_ref[2] = {{d_w0, d_s0, d_y0_ref, 1280, 0}, {d_w1, d_s1, d_y1_ref, 512, 0}};
      const dsk::Fp8Seg seg_got[2] = {{d_w0, d_s0, d_y0_got, 1280, 0}, {d_w1, d_s1, d_y1_got, 512, 0}};
      CUDA_CHECK(cudaMemset(d_y0_ref, 0x5A, (size_t)M * 1280 * 2));
      CUDA_CHECK(cudaMemset(d_y1_ref, 0x5A, (size_t)M * 512 * 2));
      CUDA_CHECK(cudaMemset(d_y0_got, 0xA5, (size_t)M * 1280 * 2));
      CUDA_CHECK(cudaMemset(d_y1_got, 0xA5, (size_t)M * 512 * 2));
      if (!dsk::gemm_fp8_nseg2_tma_variant_p(d_xq, d_xs, M, seg_ref, kDim, 0, 0) ||
          !dsk::gemm_fp8_nseg2_tma_variant_p(d_xq, d_xs, M, seg_got, kDim, 0, 1)) {
        fprintf(stderr, "FAIL: nseg2 variant launch M=%d\n", M);
        ++failures;
        continue;
      }
      const auto mm0 = cmp_u16(reinterpret_cast<uint16_t*>(d_y0_ref), reinterpret_cast<uint16_t*>(d_y0_got), (size_t)M * 1280, d_mm);
      const auto mm1 = cmp_u16(reinterpret_cast<uint16_t*>(d_y1_ref), reinterpret_cast<uint16_t*>(d_y1_got), (size_t)M * 512, d_mm);
      if (mm0 || mm1) {
        fprintf(stderr, "FAIL: nseg2 STSM parity M=%d mm0=%llu mm1=%llu\n", M, mm0, mm1);
        ++failures;
      }
      // Also check default public dispatch (override 0 vs 1)
      CUDA_CHECK(cudaMemset(d_y0_ref, 0x5A, (size_t)M * 1280 * 2));
      CUDA_CHECK(cudaMemset(d_y1_ref, 0x5A, (size_t)M * 512 * 2));
      CUDA_CHECK(cudaMemset(d_y0_got, 0xA5, (size_t)M * 1280 * 2));
      CUDA_CHECK(cudaMemset(d_y1_got, 0xA5, (size_t)M * 512 * 2));
      dsk::set_pf_tma_override(0);
      dsk::gemm_fp8_p(d_xq, d_xs, M, seg_ref, 2, kDim, 0);
      dsk::set_pf_tma_override(1);
      dsk::gemm_fp8_p(d_xq, d_xs, M, seg_got, 2, kDim, 0);
      dsk::set_pf_tma_override(-1);
      const auto pm0 = cmp_u16(reinterpret_cast<uint16_t*>(d_y0_ref), reinterpret_cast<uint16_t*>(d_y0_got), (size_t)M * 1280, d_mm);
      const auto pm1 = cmp_u16(reinterpret_cast<uint16_t*>(d_y1_ref), reinterpret_cast<uint16_t*>(d_y1_got), (size_t)M * 512, d_mm);
      if (pm0 || pm1) {
        fprintf(stderr, "FAIL: nseg2 public parity M=%d pm0=%llu pm1=%llu\n", M, pm0, pm1);
        ++failures;
      }
    }
    printf("nseg=2 parity (M=17..4096, variant & public): %s\n", failures == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");

    if (do_bench) {
      printf("%-14s %5s | %9s %7s | %9s %7s %6s | %9s %6s\n",
             "Mode", "M", "128 base", "TFLOPS", "128 TMA", "TFLOPS", "vs128", "pub off", "TMA/pub");
      for (int M : ms_bench) {
        const dsk::Fp8Seg seg[2] = {{d_w0, d_s0, d_y0_got, 1280, 0}, {d_w1, d_s1, d_y1_got, 512, 0}};
        const double flops = 2.0 * (double)M * (double)(1280 + 512) * (double)kDim;
        const float t_b = bench_ms([&] { dsk::gemm_fp8_nseg2_tma_variant_p(d_xq, d_xs, M, seg, kDim, 0, 0); }, warmup, iters, ev0, ev1);
        const float t_t = bench_ms([&] { dsk::gemm_fp8_nseg2_tma_variant_p(d_xq, d_xs, M, seg, kDim, 0, 1); }, warmup, iters, ev0, ev1);
        dsk::set_pf_tma_override(0);
        const float t_p = bench_ms([&] { dsk::gemm_fp8_p(d_xq, d_xs, M, seg, 2, kDim, 0); }, warmup, iters, ev0, ev1);
        dsk::set_pf_tma_override(-1);
        printf("%-14s %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx | %9.4f %5.2fx\n",
               "1280+512x5120", M, t_b, flops / (t_b * 1e9), t_t, flops / (t_t * 1e9), t_b / t_t, t_p, t_p / t_t);
      }
    }

    // 1B: kEpiSwiglu (N=576 per-rank shared expert and N=2304 DP shared expert, K=5120)
    for (int N : {576, 2304}) {
      printf("\n--- FP8 kEpiSwiglu (N=%d, K=5120) ---\n", N);
      for (int M : ms_all) {
        CUDA_CHECK(cudaMemset(d_hq_ref, 0x5A, (size_t)M * N));
        CUDA_CHECK(cudaMemset(d_hs_ref, 0x5A, (size_t)M * (N / 32)));
        CUDA_CHECK(cudaMemset(d_hq_got, 0xA5, (size_t)M * N));
        CUDA_CHECK(cudaMemset(d_hs_got, 0xA5, (size_t)M * (N / 32)));
        if (!dsk::gemm_fp8_swiglu_tma_variant_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, N, kDim, d_hq_ref, d_hs_ref, 0, 0) ||
            !dsk::gemm_fp8_swiglu_tma_variant_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, N, kDim, d_hq_got, d_hs_got, 0, 1)) {
          fprintf(stderr, "FAIL: swiglu launch N=%d M=%d\n", N, M);
          ++failures;
          continue;
        }
        const auto mq = cmp_u8(d_hq_ref, d_hq_got, (size_t)M * N, d_mm);
        const auto ms = cmp_u8(d_hs_ref, d_hs_got, (size_t)M * (N / 32), d_mm);
        if (mq || ms) {
          fprintf(stderr, "FAIL: swiglu STSM parity N=%d M=%d mq=%llu ms=%llu\n", N, M, mq, ms);
          ++failures;
        }
        dsk::set_pf_tma_override(0);
        dsk::gemm_fp8_swiglu_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, N, kDim, d_hq_ref, d_hs_ref, 0);
        dsk::set_pf_tma_override(1);
        dsk::gemm_fp8_swiglu_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, N, kDim, d_hq_got, d_hs_got, 0);
        dsk::set_pf_tma_override(-1);
        const auto pq = cmp_u8(d_hq_ref, d_hq_got, (size_t)M * N, d_mm);
        const auto ps = cmp_u8(d_hs_ref, d_hs_got, (size_t)M * (N / 32), d_mm);
        if (pq || ps) {
          fprintf(stderr, "FAIL: swiglu public parity N=%d M=%d pq=%llu ps=%llu\n", N, M, pq, ps);
          ++failures;
        }
      }
      printf("SwiGLU N=%d parity (M=17..4096, variant & public): %s\n", N, failures == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
      if (do_bench) {
        printf("%-14s %5s | %9s %7s | %9s %7s %6s | %9s %6s\n",
               "Shape", "M", "128 base", "TFLOPS", "128 TMA", "TFLOPS", "vs128", "pub off", "TMA/pub");
        for (int M : ms_bench) {
          const double flops = 4.0 * (double)M * (double)N * (double)kDim;
          const float t_b = bench_ms([&] { dsk::gemm_fp8_swiglu_tma_variant_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, N, kDim, d_hq_got, d_hs_got, 0, 0); }, warmup, iters, ev0, ev1);
          const float t_t = bench_ms([&] { dsk::gemm_fp8_swiglu_tma_variant_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, N, kDim, d_hq_got, d_hs_got, 0, 1); }, warmup, iters, ev0, ev1);
          dsk::set_pf_tma_override(0);
          const float t_p = bench_ms([&] { dsk::gemm_fp8_swiglu_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, N, kDim, d_hq_got, d_hs_got, 0); }, warmup, iters, ev0, ev1);
          dsk::set_pf_tma_override(-1);
          char sname[32];
          snprintf(sname, sizeof(sname), "swiglu_%dx%d", N, kDim);
          printf("%-14s %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx | %9.4f %5.2fx\n",
                 sname, M, t_b, flops / (t_b * 1e9), t_t, flops / (t_t * 1e9), t_b / t_t, t_p, t_p / t_t);
        }
      }
    }

    CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_w0));
    CUDA_CHECK(cudaFree(d_s0));
    CUDA_CHECK(cudaFree(d_w1));
    CUDA_CHECK(cudaFree(d_s1));
    CUDA_CHECK(cudaFree(d_y0_ref));
    CUDA_CHECK(cudaFree(d_y1_ref));
    CUDA_CHECK(cudaFree(d_y0_got));
    CUDA_CHECK(cudaFree(d_y1_got));
    CUDA_CHECK(cudaFree(d_hq_ref));
    CUDA_CHECK(cudaFree(d_hs_ref));
    CUDA_CHECK(cudaFree(d_hq_got));
    CUDA_CHECK(cudaFree(d_hs_got));
  }

  // ==================== PART 2: Routed MoE FP4 (up_128r & down_g_at) ====================
  {
    constexpr int kMaxM = 4096;
    constexpr int kActive = 8;  // 8 active experts/token (also verify real kTopK=6 via public api!)
    constexpr int kMaxP = kMaxM * kActive;
    constexpr int kStripCols = 1280;  // 10 col blocks (5120 / 4)

    uint8_t *d_xq4 = nullptr, *d_xs4 = nullptr;
    uint8_t *d_w1 = nullptr, *d_s1 = nullptr, *d_w3 = nullptr, *d_s3 = nullptr, *d_w2 = nullptr, *d_s2 = nullptr;
    uint32_t *d_c1 = nullptr, *d_c3 = nullptr, *d_c2 = nullptr;
    uint8_t *d_hq = nullptr, *d_hs = nullptr;
    uint8_t *d_hq_ref = nullptr, *d_hs_ref = nullptr, *d_hq_got = nullptr, *d_hs_got = nullptr;
    float *d_y_ref = nullptr, *d_y_got = nullptr;
    int *d_ntiles = nullptr, *d_perm_tok = nullptr;
    int4* d_tiles = nullptr;
    float* d_perm_w = nullptr;

    CUDA_CHECK(cudaMalloc(&d_xq4, (size_t)kMaxM * (kDim / 2)));
    CUDA_CHECK(cudaMalloc(&d_xs4, (size_t)kMaxM * kKB1));
    CUDA_CHECK(cudaMalloc(&d_w1, (size_t)kE * kW13));
    CUDA_CHECK(cudaMalloc(&d_s1, (size_t)kE * kS13));
    CUDA_CHECK(cudaMalloc(&d_w3, (size_t)kE * kW13));
    CUDA_CHECK(cudaMalloc(&d_s3, (size_t)kE * kS13));
    CUDA_CHECK(cudaMalloc(&d_w2, (size_t)kE * kW2));
    CUDA_CHECK(cudaMalloc(&d_s2, (size_t)kE * kS2));
    CUDA_CHECK(cudaMalloc(&d_c1, (size_t)kE * kT13 * kB13 * 4));
    CUDA_CHECK(cudaMalloc(&d_c3, (size_t)kE * kT13 * kB13 * 4));
    CUDA_CHECK(cudaMalloc(&d_c2, (size_t)kE * kT2 * kB2 * 4));
    CUDA_CHECK(cudaMalloc(&d_hq, (size_t)kMaxP * (kInter / 2)));
    CUDA_CHECK(cudaMalloc(&d_hs, (size_t)kMaxP * kKB2));
    CUDA_CHECK(cudaMalloc(&d_hq_ref, (size_t)kMaxP * (kInter / 2)));
    CUDA_CHECK(cudaMalloc(&d_hs_ref, (size_t)kMaxP * kKB2));
    CUDA_CHECK(cudaMalloc(&d_hq_got, (size_t)kMaxP * (kInter / 2)));
    CUDA_CHECK(cudaMalloc(&d_hs_got, (size_t)kMaxP * kKB2));
    CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)kMaxP * kStripCols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_got, (size_t)kMaxP * kStripCols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ntiles, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tiles, (size_t)(kE + kMaxP / 64 + 8) * sizeof(int4)));
    CUDA_CHECK(cudaMalloc(&d_perm_tok, (size_t)kMaxP * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_perm_w, (size_t)kMaxP * sizeof(float)));

    k_fill_fp4<<<256, 256>>>(d_xq4, d_xs4, d_w1, d_s1, d_w3, d_s3, d_w2, d_s2, d_hq, d_hs,
                             (size_t)kMaxM * (kDim / 2), (size_t)kMaxM * kKB1,
                             (size_t)kE * kW13, (size_t)kE * kS13,
                             (size_t)kE * kW2, (size_t)kE * kS2,
                             (size_t)kMaxP * (kInter / 2), (size_t)kMaxP * kKB2);
    k_fill_codes<<<256, 256>>>(d_c1, (size_t)kE * kT13, kP1, kB13, 0x12345678u);
    k_fill_codes<<<256, 256>>>(d_c3, (size_t)kE * kT13, kP1, kB13, 0x87654321u);
    k_fill_codes<<<256, 256>>>(d_c2, (size_t)kE * kT2, kP2, kB2, 0xCAFEBABEu);
    CUDA_CHECK(cudaDeviceSynchronize());

    dsk::MoeWeights mw_raw{};
    mw_raw.w1 = d_w1; mw_raw.s1 = d_s1;
    mw_raw.w3 = d_w3; mw_raw.s3 = d_s3;
    mw_raw.w2 = d_w2; mw_raw.s2 = d_s2;

    dsk::MoeWeights mw_cs = mw_raw;
    mw_cs.c1 = {d_c1, 0x7C7C7C7Cu};
    mw_cs.c3 = {d_c3, 0x7C7C7C7Cu};
    mw_cs.c2 = {d_c2, 0x7C7C7C7Cu};

    auto upload_plan = [&](const RoutePlan& rp) {
      const int nt = (int)rp.tiles.size();
      CUDA_CHECK(cudaMemcpy(d_ntiles, &nt, sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_tiles, rp.tiles.data(), (size_t)nt * sizeof(int4), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_perm_tok, rp.perm_tok.data(), (size_t)rp.total_rows * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_perm_w, rp.perm_w.data(), (size_t)rp.total_rows * sizeof(float), cudaMemcpyHostToDevice));
      return nt;
    };

    // 2A: k_moe_up_128r_fp4_tma parity (edge rows 1..128 + realistic M=17..4096, 8 active experts/tok, raw & CS)
    printf("\n--- Routed MoE Up+SwiGLU: k_moe_up_128r_fp4_tma vs k_moe_up_128r_fp4 ---\n");
    {
      const RoutePlan edge = make_route_plan(256, kActive, kE, 128, false, {1, 2, 15, 16, 17, 32, 63, 64, 65, 95, 127, 128, 129, 255});
      const int nt_e = upload_plan(edge);
      for (bool cs : {false, true}) {
        const auto& mw = cs ? mw_cs : mw_raw;
        CUDA_CHECK(cudaMemset(d_hq_ref, 0x5A, (size_t)edge.total_rows * (kInter / 2)));
        CUDA_CHECK(cudaMemset(d_hs_ref, 0x5A, (size_t)edge.total_rows * kKB2));
        CUDA_CHECK(cudaMemset(d_hq_got, 0xA5, (size_t)edge.total_rows * (kInter / 2)));
        CUDA_CHECK(cudaMemset(d_hs_got, 0xA5, (size_t)edge.total_rows * kKB2));
        if (!dsk::moe_up_128r_fp4_variant_p(d_xq4, d_xs4, 256, kE, mw, d_ntiles, d_tiles, d_perm_tok, d_perm_w, d_hq_ref, d_hs_ref, nt_e, 0, 0, cs) ||
            !dsk::moe_up_128r_fp4_variant_p(d_xq4, d_xs4, 256, kE, mw, d_ntiles, d_tiles, d_perm_tok, d_perm_w, d_hq_got, d_hs_got, nt_e, 0, 1, cs)) {
          fprintf(stderr, "FAIL: moe_up edge launch cs=%d\n", (int)cs);
          ++failures;
          continue;
        }
        const auto mq = cmp_u8(d_hq_ref, d_hq_got, (size_t)edge.total_rows * (kInter / 2), d_mm);
        const auto ms = cmp_u8(d_hs_ref, d_hs_got, (size_t)edge.total_rows * kKB2, d_mm);
        if (mq || ms) {
          fprintf(stderr, "FAIL: moe_up edge parity cs=%d mq=%llu ms=%llu\n", (int)cs, mq, ms);
          ++failures;
        }
      }
      printf("moe_up_128r edge rows (1..255, CS=0/1): %s\n", failures == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
    }

    for (int M : ms_all) {
      const RoutePlan rp = make_route_plan(M, kActive, kE, 128, false);
      const int nt = upload_plan(rp);
      for (bool cs : {false, true}) {
        const auto& mw = cs ? mw_cs : mw_raw;
        CUDA_CHECK(cudaMemset(d_hq_ref, 0x5A, (size_t)rp.total_rows * (kInter / 2)));
        CUDA_CHECK(cudaMemset(d_hs_ref, 0x5A, (size_t)rp.total_rows * kKB2));
        CUDA_CHECK(cudaMemset(d_hq_got, 0xA5, (size_t)rp.total_rows * (kInter / 2)));
        CUDA_CHECK(cudaMemset(d_hs_got, 0xA5, (size_t)rp.total_rows * kKB2));
        dsk::moe_up_128r_fp4_variant_p(d_xq4, d_xs4, M, kE, mw, d_ntiles, d_tiles, d_perm_tok, d_perm_w, d_hq_ref, d_hs_ref, nt, 0, 0, cs);
        dsk::moe_up_128r_fp4_variant_p(d_xq4, d_xs4, M, kE, mw, d_ntiles, d_tiles, d_perm_tok, d_perm_w, d_hq_got, d_hs_got, nt, 0, 1, cs);
        const auto mq = cmp_u8(d_hq_ref, d_hq_got, (size_t)rp.total_rows * (kInter / 2), d_mm);
        const auto ms = cmp_u8(d_hs_ref, d_hs_got, (size_t)rp.total_rows * kKB2, d_mm);
        if (mq || ms) {
          fprintf(stderr, "FAIL: moe_up parity M=%d cs=%d mq=%llu ms=%llu\n", M, (int)cs, mq, ms);
          ++failures;
        }
      }
    }
    printf("moe_up_128r parity (M=17..4096, 8 active/tok, CS=0/1): %s\n", failures == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");

    if (do_bench) {
      printf("%-12s %5s %5s | %9s %7s | %9s %7s %6s\n",
             "Kernel", "M", "tiles", "base ms", "TFLOPS", "TMA ms", "TFLOPS", "speedup");
      for (int M : ms_bench) {
        const RoutePlan rp = make_route_plan(M, kActive, kE, 128, false);
        const int nt = upload_plan(rp);
        const double flops = 4.0 * (double)rp.total_rows * (double)kInter * (double)kDim;
        for (bool cs : {false, true}) {
          const auto& mw = cs ? mw_cs : mw_raw;
          const float t0 = bench_ms([&] { dsk::moe_up_128r_fp4_variant_p(d_xq4, d_xs4, M, kE, mw, d_ntiles, d_tiles, d_perm_tok, d_perm_w, d_hq_got, d_hs_got, nt, 0, 0, cs); }, warmup, iters, ev0, ev1);
          const float t1 = bench_ms([&] { dsk::moe_up_128r_fp4_variant_p(d_xq4, d_xs4, M, kE, mw, d_ntiles, d_tiles, d_perm_tok, d_perm_w, d_hq_got, d_hs_got, nt, 0, 1, cs); }, warmup, iters, ev0, ev1);
          printf("%-12s %5d %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx\n",
                 cs ? "up128_cs1" : "up128_cs0", M, nt, t0, flops / (t0 * 1e9), t1, flops / (t1 * 1e9), t0 / t1);
        }
      }
    }

    // 2B: k_moe_down_g_at_fp4_tma parity (unique tokens for exact bitwise 0.0f atomic equality!)
    printf("\n--- Routed MoE Down: k_moe_down_g_at_fp4_tma vs k_moe_down_g_at_fp4 ---\n");
    {
      const RoutePlan edge = make_route_plan(256, kActive, kE, 64, true, {1, 2, 15, 16, 17, 32, 33, 47, 63, 64, 65, 128});
      const int nt_e = upload_plan(edge);
      for (bool cs : {false, true}) {
        const auto& mw = cs ? mw_cs : mw_raw;
        const size_t y_elems = (size_t)edge.total_rows * kStripCols;
        CUDA_CHECK(cudaMemset(d_y_ref, 0, y_elems * 4));
        dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_ref, 0, kStripCols, nt_e, 0, 0, cs, false);
        for (int var : {1, 2, 3}) {
          CUDA_CHECK(cudaMemset(d_y_got, 0, y_elems * 4));
          dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_got, 0, kStripCols, nt_e, 0, var, cs, false);
          const auto [mm, mx] = cmp_f32(d_y_ref, d_y_got, y_elems, d_mm, d_max);
          if (mm || mx != 0.0f) {
            fprintf(stderr, "FAIL: moe_down edge var=%d cs=%d mm=%llu max_abs=%g\n", var, (int)cs, mm, mx);
            ++failures;
          }
        }
      }
      // Also test bf16_strip parity with unique tokens
      for (bool cs : {false, true}) {
        const auto& mw = cs ? mw_cs : mw_raw;
        const size_t y_elems = (size_t)edge.total_rows * kStripCols;
        CUDA_CHECK(cudaMemset(d_y_ref, 0, y_elems * 2));
        dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_ref, 0, kStripCols, nt_e, 0, 0, cs, true);
        for (int var : {1, 2, 3}) {
          CUDA_CHECK(cudaMemset(d_y_got, 0, y_elems * 2));
          dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_got, 0, kStripCols, nt_e, 0, var, cs, true);
          const auto mm = cmp_u16(reinterpret_cast<uint16_t*>(d_y_ref), reinterpret_cast<uint16_t*>(d_y_got), y_elems, d_mm);
          if (mm) {
            fprintf(stderr, "FAIL: moe_down_bf16 edge var=%d cs=%d mm=%llu\n", var, (int)cs, mm);
            ++failures;
          }
        }
      }
      printf("moe_down_g_at edge rows (1..128, var=1/2/3, f32+bf16, CS=0/1): %s\n", failures == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
    }

    for (int M : ms_all) {
      const RoutePlan rp = make_route_plan(M, kActive, kE, 64, true);
      const int nt = upload_plan(rp);
      const size_t y_elems = (size_t)rp.total_rows * kStripCols;
      for (bool cs : {false, true}) {
        const auto& mw = cs ? mw_cs : mw_raw;
        CUDA_CHECK(cudaMemset(d_y_ref, 0, y_elems * 4));
        dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_ref, 0, kStripCols, nt, 0, 0, cs, false);
        for (int var : {1, 2, 3}) {
          CUDA_CHECK(cudaMemset(d_y_got, 0, y_elems * 4));
          dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_got, 0, kStripCols, nt, 0, var, cs, false);
          const auto [mm, mx] = cmp_f32(d_y_ref, d_y_got, y_elems, d_mm, d_max);
          if (mm || mx != 0.0f) {
            fprintf(stderr, "FAIL: moe_down parity M=%d var=%d cs=%d mm=%llu max_abs=%g\n", M, var, (int)cs, mm, mx);
            ++failures;
          }
        }
      }
    }
    printf("moe_down_g_at parity (M=17..4096, 8 active/tok, var=1/2/3, CS=0/1): %s\n",
           failures == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");

    if (do_bench) {
      printf("\n%-14s %5s %5s | %8s | %8s (%5s) | %8s (%5s) | %8s (%5s)\n",
             "Kernel(cols)", "M", "tiles", "base ms", "v1 D3 ms", "spdup", "v2 D2 ms", "spdup", "v3 bA ms", "spdup");
      for (int cols : {128, 1280}) {
        for (int M : ms_bench) {
          // Realistic 8-active-per-token scatter onto M token rows for benchmarking
          const RoutePlan rp = make_route_plan(M, kActive, kE, 64, false);
          const int nt = upload_plan(rp);
          const size_t y_bytes = (size_t)M * cols * sizeof(float);
          CUDA_CHECK(cudaMemset(d_y_got, 0, y_bytes));
          for (bool cs : {false, true}) {
            const auto& mw = cs ? mw_cs : mw_raw;
            const float t0 = bench_ms([&] { dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_got, 0, cols, nt, 0, 0, cs, false); }, warmup, iters, ev0, ev1);
            const float t1 = bench_ms([&] { dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_got, 0, cols, nt, 0, 1, cs, false); }, warmup, iters, ev0, ev1);
            const float t2 = bench_ms([&] { dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_got, 0, cols, nt, 0, 2, cs, false); }, warmup, iters, ev0, ev1);
            const float t3 = bench_ms([&] { dsk::moe_down_g_at_fp4_variant_p(kE, mw, d_ntiles, d_tiles, d_perm_tok, d_hq, d_hs, d_y_got, 0, cols, nt, 0, 3, cs, false); }, warmup, iters, ev0, ev1);
            char lbl[32];
            snprintf(lbl, sizeof(lbl), "dn_%d_cs%d", cols, (int)cs);
            printf("%-14s %5d %5d | %8.4f | %8.4f (%4.2fx) | %8.4f (%4.2fx) | %8.4f (%4.2fx)\n",
                   lbl, M, nt, t0, t1, t0 / t1, t2, t0 / t2, t3, t0 / t3);
          }
        }
      }
    }

    CUDA_CHECK(cudaFree(d_xq4));
    CUDA_CHECK(cudaFree(d_xs4));
    CUDA_CHECK(cudaFree(d_w1));
    CUDA_CHECK(cudaFree(d_s1));
    CUDA_CHECK(cudaFree(d_w3));
    CUDA_CHECK(cudaFree(d_s3));
    CUDA_CHECK(cudaFree(d_w2));
    CUDA_CHECK(cudaFree(d_s2));
    CUDA_CHECK(cudaFree(d_c1));
    CUDA_CHECK(cudaFree(d_c3));
    CUDA_CHECK(cudaFree(d_c2));
    CUDA_CHECK(cudaFree(d_hq));
    CUDA_CHECK(cudaFree(d_hs));
    CUDA_CHECK(cudaFree(d_hq_ref));
    CUDA_CHECK(cudaFree(d_hs_ref));
    CUDA_CHECK(cudaFree(d_hq_got));
    CUDA_CHECK(cudaFree(d_hs_got));
    CUDA_CHECK(cudaFree(d_y_ref));
    CUDA_CHECK(cudaFree(d_y_got));
    CUDA_CHECK(cudaFree(d_ntiles));
    CUDA_CHECK(cudaFree(d_tiles));
    CUDA_CHECK(cudaFree(d_perm_tok));
    CUDA_CHECK(cudaFree(d_perm_w));
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_mm));
  CUDA_CHECK(cudaFree(d_max));

  printf("\n=== TOTAL FAILURES: %d ===\n", failures);
  return failures == 0 ? 0 : 1;
}
