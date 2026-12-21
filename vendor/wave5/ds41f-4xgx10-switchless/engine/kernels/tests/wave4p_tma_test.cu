#include <cuda_bf16.h>
#include <cuda_runtime.h>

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

namespace {

struct Shape {
  int N;
  int K;
};

__global__ void k_fill_fp8_data(uint8_t* xq, uint8_t* xs, uint8_t* W, uint8_t* S,
                                size_t n_xq, size_t n_xs, size_t n_W, size_t n_S) {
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
    // Valid finite e4m3 (exponent 0..13, avoid Inf/NaN and extreme overflow in bf16).
    const uint8_t sign = (uint8_t)((r & 1u) << 7);
    const uint8_t exp = (uint8_t)(((r >> 1) % 7u) + 3u);
    const uint8_t mant = (uint8_t)((r >> 4) & 7u);
    return (uint8_t)(sign | (exp << 3) | mant);
  };
  for (size_t i = idx; i < n_xq; i += stride) xq[i] = to_e4m3(hash(i + 11u));
  for (size_t i = idx; i < n_W; i += stride) W[i] = to_e4m3(hash(i + 1000003u));
  for (size_t i = idx; i < n_xs; i += stride) xs[i] = (uint8_t)(124u + (hash(i + 77u) % 5u));
  for (size_t i = idx; i < n_S; i += stride) S[i] = (uint8_t)(124u + (hash(i + 99991u) % 5u));
}

__global__ void k_fill_fp4_data(uint8_t* xq4, uint8_t* xs4, uint8_t* W4, uint8_t* S4,
                                size_t n_xq4, size_t n_xs4, size_t n_W4, size_t n_S4) {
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
  for (size_t i = idx; i < n_xq4; i += stride) xq4[i] = (uint8_t)(hash(i + 31u) & 0xFFu);
  for (size_t i = idx; i < n_W4; i += stride) W4[i] = (uint8_t)(hash(i + 2000003u) & 0xFFu);
  for (size_t i = idx; i < n_xs4; i += stride) xs4[i] = (uint8_t)(124u + (hash(i + 53u) % 5u));
  for (size_t i = idx; i < n_S4; i += stride) S4[i] = (uint8_t)(124u + (hash(i + 88883u) % 5u));
}

__global__ void k_compare_bf16(const __nv_bfloat16* ref, const __nv_bfloat16* got, size_t n,
                               unsigned long long* mismatches, float* max_abs) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  unsigned long long local_mm = 0;
  float local_max = 0.0f;
  const uint16_t* r16 = reinterpret_cast<const uint16_t*>(ref);
  const uint16_t* g16 = reinterpret_cast<const uint16_t*>(got);
  for (size_t i = idx; i < n; i += stride) {
    if (r16[i] != g16[i]) {
      local_mm++;
      const float rf = __bfloat162float(ref[i]);
      const float gf = __bfloat162float(got[i]);
      const float d = fabsf(rf - gf);
      if (isnan(d) || d > local_max) local_max = isnan(d) ? INFINITY : d;
    }
  }
  if (local_mm > 0) atomicAdd(mismatches, local_mm);
  if (local_max > 0.0f) {
    unsigned int* addr = reinterpret_cast<unsigned int*>(max_abs);
    unsigned int cur = *addr;
    while (local_max > __uint_as_float(cur)) {
      const unsigned int old = atomicCAS(addr, cur, __float_as_uint(local_max));
      if (old == cur) break;
      cur = old;
    }
  }
}

struct CmpResult {
  unsigned long long mismatches = 0;
  float max_abs = 0.0f;
};

CmpResult compare_bf16(const __nv_bfloat16* d_ref, const __nv_bfloat16* d_got, size_t n,
                       unsigned long long* d_mm, float* d_max) {
  CUDA_CHECK(cudaMemset(d_mm, 0, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(d_max, 0, sizeof(float)));
  k_compare_bf16<<<192, 256>>>(d_ref, d_got, n, d_mm, d_max);
  CUDA_CHECK(cudaGetLastError());
  CmpResult r{};
  CUDA_CHECK(cudaMemcpy(&r.mismatches, d_mm, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&r.max_abs, d_max, sizeof(float), cudaMemcpyDeviceToHost));
  return r;
}

template <class Fn>
float bench_ms(Fn&& fn, int warmup, int iters, cudaEvent_t ev0, cudaEvent_t ev1) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(ev0, 0));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(ev1, 0));
  CUDA_CHECK(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
  return ms / (float)iters;
}

}  // namespace

int main(int argc, char** argv) {
  bool do_bench = true;
  bool do_fp8 = true;
  bool do_fp4 = true;
  int iters = 50;
  int warmup = 10;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--no-bench") do_bench = false;
    else if (arg == "--fp8-only") do_fp4 = false;
    else if (arg == "--fp4-only") do_fp8 = false;
    else if (arg == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
  }

  printf("=== Wave 4P TMA Test (sm_121a) ===\n");
  auto fn = dsk::w4p::resolve_tensor_map_encode_tiled();
  if (!fn) {
    fprintf(stderr, "FAIL: resolve_tensor_map_encode_tiled() returned null\n");
    return 1;
  }
  printf("cuTensorMapEncodeTiled resolved dynamically: OK (%p)\n", reinterpret_cast<void*>(fn));

  // Sanity-check alignment rejection
  {
    CUtensorMap desc{};
    uint8_t dummy[128]{};
    const uintptr_t aligned_addr = (reinterpret_cast<uintptr_t>(dummy) + 15u) & ~uintptr_t(15u);
    const void* p_ok = reinterpret_cast<const void*>(aligned_addr);
    const void* p_bad = reinterpret_cast<const void*>(aligned_addr + 4u);
    if (dsk::w4p::encode_tma_2d_u8(&desc, p_bad, 64, 128, 64, 64, 128, true)) {
      fprintf(stderr, "FAIL: accepted unaligned ptr\n");
      return 1;
    }
    if (dsk::w4p::encode_tma_2d_u8(&desc, p_ok, 64, 128, 68, 64, 128, true)) {
      fprintf(stderr, "FAIL: accepted unaligned stride\n");
      return 1;
    }
    if (dsk::w4p::encode_tma_2d_u8(&desc, p_ok, 128, 128, 128, 128, 64, true)) {
      fprintf(stderr, "FAIL: accepted box_w=128 with SWIZZLE_64B\n");
      return 1;
    }
    printf("Alignment & swizzle guards: OK\n");
  }

  const std::vector<Shape> shapes = {{4096, 6144}, {16384, 6144}, {6144, 2048}};
  const std::vector<int> parity_ms = {17, 64, 65, 127, 128, 257, 512, 1024, 2048, 4096};
  const std::vector<int> bench_ms_list = {64, 128, 257, 512, 1024, 2048, 4096};

  constexpr int kMaxM = 4096;
  constexpr int kMaxN = 16384;
  constexpr int kMaxK = 6144;

  // Keep total GPU footprint < 420 MiB (well below 1.5 GiB ceiling).
  uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_W = nullptr, *d_S = nullptr;
  __nv_bfloat16 *d_yref = nullptr, *d_ygot = nullptr;
  unsigned long long* d_mm = nullptr;
  float* d_max = nullptr;

  CUDA_CHECK(cudaMalloc(&d_xq, (size_t)kMaxM * kMaxK));
  CUDA_CHECK(cudaMalloc(&d_xs, (size_t)kMaxM * (kMaxK / 32)));
  CUDA_CHECK(cudaMalloc(&d_W, (size_t)kMaxN * kMaxK));
  CUDA_CHECK(cudaMalloc(&d_S, (size_t)kMaxN * (kMaxK / 32)));  // fits both FP8 (N/32)*(K/32) and MXFP4 N*(K/32)
  CUDA_CHECK(cudaMalloc(&d_yref, (size_t)kMaxM * kMaxN * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_ygot, (size_t)kMaxM * kMaxN * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_mm, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_max, sizeof(float)));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  int failures = 0;

  // ---- FP8 TESTS ----
  if (do_fp8) {
    printf("\n--- FP8 GEMM: k_gemm_fp8_tma vs k_gemm_fp8 ---\n");
    k_fill_fp8_data<<<256, 256>>>(d_xq, d_xs, d_W, d_S,
                                  (size_t)kMaxM * kMaxK, (size_t)kMaxM * (kMaxK / 32),
                                  (size_t)kMaxN * kMaxK, (size_t)(kMaxN / 32) * (kMaxK / 32));
    CUDA_CHECK(cudaDeviceSynchronize());

    for (const Shape& sh : shapes) {
      for (int M : parity_ms) {
        const size_t n_out = (size_t)M * sh.N;
        dsk::Fp8Seg seg_ref{d_W, d_S, d_yref, sh.N, 0};
        dsk::Fp8Seg seg_got{d_W, d_S, d_ygot, sh.N, 0};
        CUDA_CHECK(cudaMemset(d_yref, 0x5A, n_out * 2));
        if (!dsk::gemm_fp8_tma_variant_p(d_xq, d_xs, M, &seg_ref, 1, sh.K, 0, 0)) {
          fprintf(stderr, "FAIL: fp8 ref launch N=%d K=%d M=%d\n", sh.N, sh.K, M);
          ++failures;
          continue;
        }
        CUDA_CHECK(cudaMemset(d_ygot, 0xA5, n_out * 2));
        if (!dsk::gemm_fp8_tma_variant_p(d_xq, d_xs, M, &seg_got, 1, sh.K, 0, 1)) {
          fprintf(stderr, "FAIL: fp8 tma launch N=%d K=%d M=%d\n", sh.N, sh.K, M);
          ++failures;
          continue;
        }
        const CmpResult r = compare_bf16(d_yref, d_ygot, n_out, d_mm, d_max);
        if (r.mismatches != 0 || r.max_abs != 0.0f) {
          fprintf(stderr, "FAIL: FP8 parity N=%d K=%d M=%d mismatches=%llu max_abs=%g\n",
                  sh.N, sh.K, M, r.mismatches, r.max_abs);
          ++failures;
        }
      }
      printf("FP8 parity N=%d K=%d (M=17..4096, A2D+B4D+STSM vs LDGSTS): %s\n",
             sh.N, sh.K, failures == 0 ? "EXACT BITWISE PASS (0 diff)" : "CHECK FAILURES");
    }

    if (do_bench) {
      printf("\n%-12s %5s | %9s %7s | %9s %7s %6s\n",
             "Shape(NxK)", "M", "LDGSTS ms", "TFLOPS", "TMA ms", "TFLOPS", "speedup");
      for (const Shape& sh : shapes) {
        dsk::Fp8Seg seg{d_W, d_S, d_ygot, sh.N, 0};
        for (int M : bench_ms_list) {
          const double flops = 2.0 * (double)M * (double)sh.N * (double)sh.K;
          auto t0 = bench_ms([&] { dsk::gemm_fp8_tma_variant_p(d_xq, d_xs, M, &seg, 1, sh.K, 0, 0); }, warmup, iters, ev0, ev1);
          auto t1 = bench_ms([&] { dsk::gemm_fp8_tma_variant_p(d_xq, d_xs, M, &seg, 1, sh.K, 0, 1); }, warmup, iters, ev0, ev1);
          char sname[32];
          snprintf(sname, sizeof(sname), "%dx%d", sh.N, sh.K);
          printf("%-12s %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx\n",
                 sname, M, t0, flops / (t0 * 1e9), t1, flops / (t1 * 1e9), t0 / t1);
        }
      }
    }
  }

  // ---- MXFP4 TESTS ----
  if (do_fp4) {
    printf("\n--- MXFP4 GEMM: k_gemm_mxf4_k128_tma vs k_gemm_mxf4_k128_p ---\n");
    k_fill_fp4_data<<<256, 256>>>(d_xq, d_xs, d_W, d_S,
                                  (size_t)kMaxM * (kMaxK / 2), (size_t)kMaxM * (kMaxK / 32),
                                  (size_t)kMaxN * (kMaxK / 2), (size_t)kMaxN * (kMaxK / 32));
    CUDA_CHECK(cudaDeviceSynchronize());

    for (const Shape& sh : shapes) {
      int sh_fail = 0;
      for (int M : parity_ms) {
        const size_t n_out = (size_t)M * sh.N;
        CUDA_CHECK(cudaMemset(d_yref, 0x5A, n_out * 2));
        dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W, d_S, sh.N, sh.K, d_yref, 0, 0);
        CUDA_CHECK(cudaMemset(d_ygot, 0xA5, n_out * 2));
        dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W, d_S, sh.N, sh.K, d_ygot, 0, 1);
        const CmpResult r = compare_bf16(d_yref, d_ygot, n_out, d_mm, d_max);
        if (r.mismatches != 0 || r.max_abs != 0.0f) {
          fprintf(stderr, "FAIL: MXFP4 parity N=%d K=%d M=%d mismatches=%llu max_abs=%g\n",
                  sh.N, sh.K, M, r.mismatches, r.max_abs);
          ++failures;
          ++sh_fail;
        }
      }
      printf("MXFP4 parity N=%d K=%d (M=17..4096, A2D+W4D+S3D vs LDGSTS): %s\n",
             sh.N, sh.K, sh_fail == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
    }

    if (do_bench) {
      printf("\n%-12s %5s | %9s %7s | %9s %7s %6s\n",
             "Shape(NxK)", "M", "LDGSTS ms", "TFLOPS", "TMA ms", "TFLOPS", "speedup");
      for (const Shape& sh : shapes) {
        for (int M : bench_ms_list) {
          const double flops = 2.0 * (double)M * (double)sh.N * (double)sh.K;
          auto t0 = bench_ms([&] { dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W, d_S, sh.N, sh.K, d_ygot, 0, 0); }, warmup, iters, ev0, ev1);
          auto t1 = bench_ms([&] { dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W, d_S, sh.N, sh.K, d_ygot, 0, 1); }, warmup, iters, ev0, ev1);
          char sname[32];
          snprintf(sname, sizeof(sname), "%dx%d", sh.N, sh.K);
          printf("%-12s %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx\n",
                 sname, M, t0, flops / (t0 * 1e9), t1, flops / (t1 * 1e9), t0 / t1);
        }
      }
    }
  }

  // Verify host override path via gemm_fp8_p
  {
    const int M = 1024, N = 6144, K = 2048;
    dsk::Fp8Seg seg_ref{d_W, d_S, d_yref, N, 0};
    dsk::Fp8Seg seg_got{d_W, d_S, d_ygot, N, 0};
    dsk::set_pf_tma_override(0);
    dsk::gemm_fp8_p(d_xq, d_xs, M, &seg_ref, 1, K, 0);
    dsk::set_pf_tma_override(1);
    dsk::gemm_fp8_p(d_xq, d_xs, M, &seg_got, 1, K, 0);
    dsk::set_pf_tma_override(-1);
    const CmpResult r = compare_bf16(d_yref, d_ygot, (size_t)M * N, d_mm, d_max);
    if (r.mismatches != 0 || r.max_abs != 0.0f) {
      fprintf(stderr, "FAIL: gemm_fp8_p override parity mismatches=%llu max_abs=%g\n", r.mismatches, r.max_abs);
      ++failures;
    } else {
      printf("gemm_fp8_p DSGB10_PF_TMA override (0 vs 1): EXACT BITWISE PASS (0 diff)\n");
    }
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_xq));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_W));
  CUDA_CHECK(cudaFree(d_S));
  CUDA_CHECK(cudaFree(d_yref));
  CUDA_CHECK(cudaFree(d_ygot));
  CUDA_CHECK(cudaFree(d_mm));
  CUDA_CHECK(cudaFree(d_max));

  printf("\nTOTAL FAILURES: %d\n", failures);
  return failures == 0 ? 0 : 1;
}
