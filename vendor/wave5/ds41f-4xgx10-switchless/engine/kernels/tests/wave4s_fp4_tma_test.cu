#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/w4p_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct WoaShape {
  int N;
  int K;
  int gr;
};

struct Shape {
  int N;
  int K;
};

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__global__ void k_fill_bytes(uint8_t* p, size_t n, uint32_t seed, bool is_scale) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t idx = i; idx < n; idx += stride) {
    const uint32_t h = mix32((uint32_t)idx ^ seed);
    if (is_scale) {
      // Valid ue8m0 exponents spanning small to moderately large magnitudes
      p[idx] = static_cast<uint8_t>(122u + (h % 8u));
    } else {
      p[idx] = static_cast<uint8_t>(h & 0xffu);
    }
  }
}

__global__ void k_compare_u8(const uint8_t* ref, const uint8_t* got, size_t n, unsigned long long* mm) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  unsigned long long local_mm = 0;
  for (size_t idx = i; idx < n; idx += stride) {
    if (ref[idx] != got[idx]) ++local_mm;
  }
  if (local_mm) atomicAdd(mm, local_mm);
}

__global__ void k_compare_bf16(const __nv_bfloat16* ref, const __nv_bfloat16* got, size_t n,
                               unsigned long long* mm, float* max_abs) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  unsigned long long local_mm = 0;
  float local_max = 0.0f;
  for (size_t idx = i; idx < n; idx += stride) {
    uint16_t a, b;
    std::memcpy(&a, &ref[idx], 2);
    std::memcpy(&b, &got[idx], 2);
    if (a != b) {
      ++local_mm;
      const float fa = __bfloat162float(ref[idx]);
      const float fb = __bfloat162float(got[idx]);
      const float d = fabsf(fa - fb);
      if (d > local_max) local_max = d;
    }
  }
  if (local_mm) atomicAdd(mm, local_mm);
  if (local_max > 0.0f) {
    atomicMax(reinterpret_cast<int*>(max_abs), __float_as_int(local_max));
  }
}

unsigned long long compare_u8(const uint8_t* d_ref, const uint8_t* d_got, size_t n, unsigned long long* d_mm) {
  CUDA_CHECK(cudaMemset(d_mm, 0, sizeof(unsigned long long)));
  k_compare_u8<<<192, 256>>>(d_ref, d_got, n, d_mm);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long mm = 0;
  CUDA_CHECK(cudaMemcpy(&mm, d_mm, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  return mm;
}

struct CmpResult {
  unsigned long long mismatches;
  float max_abs;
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
  bool do_woa = true;
  bool do_swi = true;
  bool do_k128 = true;
  int iters = 50;
  int warmup = 10;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--no-bench") do_bench = false;
    else if (arg == "--no-k128") do_k128 = false;
    else if (arg == "--woa-only") { do_swi = false; do_k128 = false; }
    else if (arg == "--swi-only") { do_woa = false; do_k128 = false; }
    else if (arg == "--k128-only") { do_woa = false; do_swi = false; }
    else if (arg == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (arg == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
  }

  printf("=== Wave 4S MXFP4 Prefill TMA & STSM Epilogue Test (sm_121a) ===\n");
  if (!dsk::w4p::resolve_tensor_map_encode_tiled()) {
    fprintf(stderr, "FAIL: resolve_tensor_map_encode_tiled() returned null\n");
    return 1;
  }

  const std::vector<int> parity_ms = {17, 64, 128, 257, 512, 1024, 2048, 4096};
  const std::vector<int> bench_ms_list = {128, 256, 257, 512, 1024, 2048, 4096};

  // Real DeepSeek-1214 dims from engine/model/config.h + prefill.cu + requested 4096x512 gr=512.
  const std::vector<WoaShape> woa_shapes = {
      {4096, 512, 512},    // requested synthetic block-diagonal shape (ngrp=8)
      {8192, 4096, 1024},  // prefill.cu: kRanks*kOPart=8192, kWoaK=4096, kOGroupRows=1024 (ngrp=8)
      {2048, 4096, 1024},  // model.cu / dspark.cu: kOPart=2048, kWoaK=4096, kOGroupRows=1024 (ngrp=2)
  };
  const std::vector<Shape> swi_shapes = {
      {2304, 5120},        // prefill.cu: kRanks*kInterPart=2304, kDim=5120
      {576, 5120},         // kernels/prefill.cu: kInterPart=576, kDim=5120
  };
  const std::vector<Shape> k128_shapes = {
      {4096, 6144},
      {16384, 6144},
      {6144, 2048},
  };

  // Total GPU footprint: 64 + 4 + 48 + 3 + 6 + 1 + 128 + 128 + 1 + 1 = 384 MiB (well under 1.5 GiB).
  constexpr size_t kXqBytes = (size_t)4096 * 16384;          // 64 MiB (woa max: 8 * 2048 = 16384 B/row)
  constexpr size_t kXsBytes = (size_t)4096 * 1024;           // 4 MiB  (woa max: 8 * 128 = 1024 B/row)
  constexpr size_t kW1Bytes = (size_t)16384 * 3072;          // 48 MiB (k128 max: 16384x6144 MXFP4)
  constexpr size_t kS1Bytes = (size_t)16384 * 192;           // 3 MiB
  constexpr size_t kW3Bytes = (size_t)2304 * 2560;           // 5.625 MiB (swiglu max)
  constexpr size_t kS3Bytes = (size_t)2304 * 160;            // 0.35 MiB
  constexpr size_t kYBytes = (size_t)4096 * 16384 * 2;       // 128 MiB (bf16 max; holds oq4/hq4 <= 16 MiB)
  constexpr size_t kOsBytes = (size_t)4096 * 256;            // 1 MiB (os4/hs4 max)

  uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_W1 = nullptr, *d_S1 = nullptr;
  uint8_t *d_W3 = nullptr, *d_S3 = nullptr, *d_osref = nullptr, *d_osgot = nullptr;
  __nv_bfloat16 *d_yref = nullptr, *d_ygot = nullptr;
  unsigned long long* d_mm = nullptr;
  float* d_max = nullptr;

  CUDA_CHECK(cudaMalloc(&d_xq, kXqBytes));
  CUDA_CHECK(cudaMalloc(&d_xs, kXsBytes));
  CUDA_CHECK(cudaMalloc(&d_W1, kW1Bytes));
  CUDA_CHECK(cudaMalloc(&d_S1, kS1Bytes));
  CUDA_CHECK(cudaMalloc(&d_W3, kW3Bytes));
  CUDA_CHECK(cudaMalloc(&d_S3, kS3Bytes));
  CUDA_CHECK(cudaMalloc(&d_yref, kYBytes));
  CUDA_CHECK(cudaMalloc(&d_ygot, kYBytes));
  CUDA_CHECK(cudaMalloc(&d_osref, kOsBytes));
  CUDA_CHECK(cudaMalloc(&d_osgot, kOsBytes));
  CUDA_CHECK(cudaMalloc(&d_mm, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&d_max, sizeof(float)));

  k_fill_bytes<<<256, 256>>>(d_xq, kXqBytes, 0x11111111u, false);
  k_fill_bytes<<<64, 256>>>(d_xs, kXsBytes, 0x22222222u, true);
  k_fill_bytes<<<256, 256>>>(d_W1, kW1Bytes, 0x33333333u, false);
  k_fill_bytes<<<64, 256>>>(d_S1, kS1Bytes, 0x44444444u, true);
  k_fill_bytes<<<128, 256>>>(d_W3, kW3Bytes, 0x55555555u, false);
  k_fill_bytes<<<32, 256>>>(d_S3, kS3Bytes, 0x66666666u, true);
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  uint8_t* d_oqref = reinterpret_cast<uint8_t*>(d_yref);
  uint8_t* d_oqgot = reinterpret_cast<uint8_t*>(d_ygot);

  int failures = 0;

  // ---- 1. WOA TMA vs LDGSTS ----
  if (do_woa) {
    printf("\n--- MXFP4 WOA: k_gemm_mxf4_woa_128_tma vs k_gemm_mxf4_woa_128_p ---\n");
    for (const WoaShape& sh : woa_shapes) {
      int sh_fail = 0;
      for (int M : parity_ms) {
        const size_t n_q = (size_t)M * (sh.N / 2);
        const size_t n_s = (size_t)M * (sh.N / 32);
        CUDA_CHECK(cudaMemset(d_oqref, 0x5A, n_q));
        CUDA_CHECK(cudaMemset(d_osref, 0x5A, n_s));
        dsk::gemm_mxf4_woa_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, sh.gr, d_oqref, d_osref, 0, 0);
        CUDA_CHECK(cudaMemset(d_oqgot, 0xA5, n_q));
        CUDA_CHECK(cudaMemset(d_osgot, 0xA5, n_s));
        dsk::gemm_mxf4_woa_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, sh.gr, d_oqgot, d_osgot, 0, 1);
        const unsigned long long mm_q = compare_u8(d_oqref, d_oqgot, n_q, d_mm);
        const unsigned long long mm_s = compare_u8(d_osref, d_osgot, n_s, d_mm);
        if (mm_q != 0 || mm_s != 0) {
          fprintf(stderr, "FAIL: WOA parity N=%d K=%d gr=%d M=%d mm_oq4=%llu mm_os4=%llu\n",
                  sh.N, sh.K, sh.gr, M, mm_q, mm_s);
          ++failures;
          ++sh_fail;
        }
      }
      printf("WOA parity N=%d K=%d gr=%d (M=17..4096, oq4+os4): %s\n",
             sh.N, sh.K, sh.gr, sh_fail == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
    }

    if (do_bench) {
      printf("\n%-18s %5s | %9s %7s | %9s %7s %6s\n",
             "WOA(NxKxgr)", "M", "LDGSTS ms", "TFLOPS", "TMA ms", "TFLOPS", "speedup");
      for (const WoaShape& sh : woa_shapes) {
        for (int M : bench_ms_list) {
          const double flops = 2.0 * (double)M * (double)sh.N * (double)sh.K;
          auto t0 = bench_ms([&] {
            dsk::gemm_mxf4_woa_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, sh.gr, d_oqref, d_osref, 0, 0);
          }, warmup, iters, ev0, ev1);
          auto t1 = bench_ms([&] {
            dsk::gemm_mxf4_woa_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, sh.gr, d_oqgot, d_osgot, 0, 1);
          }, warmup, iters, ev0, ev1);
          char sname[32];
          snprintf(sname, sizeof(sname), "%dx%dx%d", sh.N, sh.K, sh.gr);
          printf("%-18s %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx\n",
                 sname, M, t0, flops / (t0 * 1e9), t1, flops / (t1 * 1e9), t0 / t1);
        }
      }
    }
  }

  // ---- 2. SWIGLU TMA vs LDGSTS ----
  if (do_swi) {
    printf("\n--- MXFP4 SWIGLU: k_gemm_mxf4_swiglu_128_tma vs k_gemm_mxf4_swiglu_128_p ---\n");
    for (const Shape& sh : swi_shapes) {
      int sh_fail = 0;
      for (int M : parity_ms) {
        const size_t n_q = (size_t)M * (sh.N / 2);
        const size_t n_s = (size_t)M * (sh.N / 32);
        CUDA_CHECK(cudaMemset(d_oqref, 0x5A, n_q));
        CUDA_CHECK(cudaMemset(d_osref, 0x5A, n_s));
        dsk::gemm_mxf4_swiglu_p(d_xq, d_xs, M, d_W1, d_S1, d_W3, d_S3, sh.N, sh.K, d_oqref, d_osref, 0, 0);
        CUDA_CHECK(cudaMemset(d_oqgot, 0xA5, n_q));
        CUDA_CHECK(cudaMemset(d_osgot, 0xA5, n_s));
        dsk::gemm_mxf4_swiglu_p(d_xq, d_xs, M, d_W1, d_S1, d_W3, d_S3, sh.N, sh.K, d_oqgot, d_osgot, 0, 1);
        const unsigned long long mm_q = compare_u8(d_oqref, d_oqgot, n_q, d_mm);
        const unsigned long long mm_s = compare_u8(d_osref, d_osgot, n_s, d_mm);
        if (mm_q != 0 || mm_s != 0) {
          fprintf(stderr, "FAIL: SWIGLU parity N=%d K=%d M=%d mm_hq4=%llu mm_hs4=%llu\n",
                  sh.N, sh.K, M, mm_q, mm_s);
          ++failures;
          ++sh_fail;
        }
      }
      printf("SWIGLU parity N=%d K=%d (M=17..4096, hq4+hs4): %s\n",
             sh.N, sh.K, sh_fail == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
    }

    if (do_bench) {
      printf("\n%-14s %5s | %9s %7s | %9s %7s %6s\n",
             "SWIGLU(NxK)", "M", "LDGSTS ms", "TFLOPS", "TMA ms", "TFLOPS", "speedup");
      for (const Shape& sh : swi_shapes) {
        for (int M : bench_ms_list) {
          const double flops = 4.0 * (double)M * (double)sh.N * (double)sh.K;
          auto t0 = bench_ms([&] {
            dsk::gemm_mxf4_swiglu_p(d_xq, d_xs, M, d_W1, d_S1, d_W3, d_S3, sh.N, sh.K, d_oqref, d_osref, 0, 0);
          }, warmup, iters, ev0, ev1);
          auto t1 = bench_ms([&] {
            dsk::gemm_mxf4_swiglu_p(d_xq, d_xs, M, d_W1, d_S1, d_W3, d_S3, sh.N, sh.K, d_oqgot, d_osgot, 0, 1);
          }, warmup, iters, ev0, ev1);
          char sname[32];
          snprintf(sname, sizeof(sname), "%dx%d", sh.N, sh.K);
          printf("%-14s %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx\n",
                 sname, M, t0, flops / (t0 * 1e9), t1, flops / (t1 * 1e9), t0 / t1);
        }
      }
    }
  }

  // ---- 3. K128 TMA STSM A/B (compile-time gated by WAVE4S_AB_STSM if kept as A/B) ----
  if (do_k128) {
#ifdef WAVE4S_AB_STSM
    printf("\n--- MXFP4 K128 TMA Epilogue A/B: STSM (mode=2) vs scalar (mode=1) ---\n");
    for (const Shape& sh : k128_shapes) {
      int sh_fail = 0;
      for (int M : parity_ms) {
        if (M < 128) continue;
        const size_t n_out = (size_t)M * sh.N;
        CUDA_CHECK(cudaMemset(d_yref, 0x5A, n_out * 2));
        dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, d_yref, 0, 1);
        CUDA_CHECK(cudaMemset(d_ygot, 0xA5, n_out * 2));
        dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, d_ygot, 0, 2);
        const CmpResult r = compare_bf16(d_yref, d_ygot, n_out, d_mm, d_max);
        if (r.mismatches != 0 || r.max_abs != 0.0f) {
          fprintf(stderr, "FAIL: K128 STSM parity N=%d K=%d M=%d mismatches=%llu max_abs=%g\n",
                  sh.N, sh.K, M, r.mismatches, r.max_abs);
          ++failures;
          ++sh_fail;
        }
      }
      printf("K128 STSM vs scalar parity N=%d K=%d (M=128..4096): %s\n",
             sh.N, sh.K, sh_fail == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
    }

    if (do_bench) {
      printf("\n%-14s %5s | %9s %7s | %9s %7s %6s\n",
             "K128(NxK)", "M", "SCAL ms", "TFLOPS", "STSM ms", "TFLOPS", "speedup");
      for (const Shape& sh : k128_shapes) {
        for (int M : bench_ms_list) {
          const double flops = 2.0 * (double)M * (double)sh.N * (double)sh.K;
          auto t0 = bench_ms([&] {
            dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, d_yref, 0, 1);
          }, warmup, iters, ev0, ev1);
          auto t1 = bench_ms([&] {
            dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, d_ygot, 0, 2);
          }, warmup, iters, ev0, ev1);
          char sname[32];
          snprintf(sname, sizeof(sname), "%dx%d", sh.N, sh.K);
          printf("%-14s %5d | %9.4f %7.1f | %9.4f %7.1f %5.2fx\n",
                 sname, M, t0, flops / (t0 * 1e9), t1, flops / (t1 * 1e9), t0 / t1);
        }
      }
    }
#else
    printf("\n--- MXFP4 K128: TMA (mode=1) vs LDGSTS (mode=0) sanity ---\n");
    for (const Shape& sh : k128_shapes) {
      int sh_fail = 0;
      for (int M : parity_ms) {
        if (M < 128) continue;
        const size_t n_out = (size_t)M * sh.N;
        CUDA_CHECK(cudaMemset(d_yref, 0x5A, n_out * 2));
        dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, d_yref, 0, 0);
        CUDA_CHECK(cudaMemset(d_ygot, 0xA5, n_out * 2));
        dsk::gemm_mxf4_k128_p(d_xq, d_xs, M, d_W1, d_S1, sh.N, sh.K, d_ygot, 0, 1);
        const CmpResult r = compare_bf16(d_yref, d_ygot, n_out, d_mm, d_max);
        if (r.mismatches != 0 || r.max_abs != 0.0f) {
          fprintf(stderr, "FAIL: K128 parity N=%d K=%d M=%d mismatches=%llu max_abs=%g\n",
                  sh.N, sh.K, M, r.mismatches, r.max_abs);
          ++failures;
          ++sh_fail;
        }
      }
      printf("K128 TMA vs LDGSTS parity N=%d K=%d (M=128..4096): %s\n",
             sh.N, sh.K, sh_fail == 0 ? "EXACT BITWISE PASS (0 diff)" : "FAIL");
    }
#endif
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_xq));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_W1));
  CUDA_CHECK(cudaFree(d_S1));
  CUDA_CHECK(cudaFree(d_W3));
  CUDA_CHECK(cudaFree(d_S3));
  CUDA_CHECK(cudaFree(d_yref));
  CUDA_CHECK(cudaFree(d_ygot));
  CUDA_CHECK(cudaFree(d_osref));
  CUDA_CHECK(cudaFree(d_osgot));
  CUDA_CHECK(cudaFree(d_mm));
  CUDA_CHECK(cudaFree(d_max));

  printf("\nResult: %s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
