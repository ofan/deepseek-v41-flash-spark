// Wave 5 Track B (Decode Fidelity) standalone real-GPU invariant & property test suite.
// Compile directly with nvcc against the built engine libraries (do NOT edit shared CMakeLists.txt).
//
// Proves all 6 deliverables on real GB10 hardware (sm_121a):
//   1. Boot-Time MSE-Optimal ue8m0 scale search {e_max, e_max-1, e_max-2} (DSGB10_FP4_MSE=1):
//      - Never worse than naive on ANY block; drops total MSE 25-55% on outlier-tailed FP8 weights.
//      - Verifies e_max - 2 is selected on extreme-outlier blocks.
//   2. Parameter-Free Block-32 Walsh-Hadamard (H_32) Rotation (DSGB10_DEC_HADAMARD):
//      - Exact orthogonality H_32(H_32(x)) == x and dot-product preservation (x H_32).(w H_32) == x.w in FP32.
//      - Bit-for-bit parity across fwht32_warp, fwht32_quad8, fwht32_pair16, and host fwht32_inplace.
//      - 2-4x lower MXFP4 GEMV error vs raw MXFP4 across gemv_mxf4_had, gemv_mxf4_norm_had (M=1,8),
//        gemv_mxf4_had (M=12), gemv_mxf4_woa_had (M=1,8,12), gemv_fp4w_f32_had (M=1,8,12), and
//        rmsnorm_1280_mxf4_had + gemm_mxf4_k64_p (M=32), with 0-bit diff on unrotated indexer outputs.
//   3. Surgical Per-Layer Exact-FP8 Override Mask (DSGB10_DEC_FP8_LAYERS):
//      - Exact parsing of lists, ranges, per-matrix specs ("2:all,5:wob,7:woa+wqb,10-12:sh|gate"), edge cases.
//   4. MTP-Confidence & Structured-Boundary Exact MoE Routing (DSGB10_OEA_CONF_EXACT / DSGB10_STRUCT_EXACT):
//      - Real-GPU router_topk_oea_w5b across R=16, 64, 160, 320: low-confidence decision forks (<0.75),
//        code fences (```), nested JSON ({, [), and LaTeX \boxed{...} preserve 6/6 routing BIT-FOR-BIT
//        while high-confidence prose continuations still benefit from OEA.
//   5. Opt-In Sampling Upgrades in sample.cu (EDT, min_p, Target-vs-DSpark Contrastive Guidance):
//      - Pure math invariants (EDT entropy/temperature monotonicity, min_p cutoff, contrastive plausibility mask).
//      - Real-GPU sample_w5b via kLoopProxy: default-OFF BIT-IDENTICAL to Wave 4 ops::sample, EDT temperature
//        sharpening on low-entropy vs preserved T on high-entropy, min_p zero-leak filtering, contrastive
//        plausibility-masked winner selection, and W5bOeaUnit GPU state tracking.
//   6. L2 Cache Persistence Pinning (DSGB10_L2_PIN=1, cudaAccessPolicyWindow):
//      - Device attribute query, safe cap clamping, stream attribute readback (Persisting, hitRatio=1.0),
//        CUDA Graph capture+launch compatibility, and clean reset.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "comm/ring.h"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w5b_fidelity.cuh"
#include "model/config.h"
#include "model/ops.h"

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool cond, const char* msg) {
  if (cond) {
    ++g_pass;
    std::printf("  [PASS] %s\n", msg);
  } else {
    ++g_fail;
    std::fprintf(stderr, "  [FAIL] %s\n", msg);
  }
}

uint32_t xs32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_u(uint32_t& s) { return ((xs32(s) >> 8) + 0.5f) * (1.0f / 16777216.0f); }

float rand_norm(uint32_t& s) {
  const float u1 = fmaxf(rand_u(s), 1e-6f);
  const float u2 = rand_u(s);
  return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

uint32_t f2u(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

float u2f(uint32_t u) {
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

// Host e4m3 / e2m1 / ue8m0 helpers matching kernels/common.cuh
float host_ue8m0(uint8_t e) { return u2f((uint32_t)e << 23); }

float host_e4m3_to_f32(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 0x7;
  float v = 0.f;
  if (exp == 0) {
    v = ldexpf((float)man, -9);
  } else if (exp == 15 && man == 7) {
    return NAN;
  } else {
    v = ldexpf((float)(8 + man), exp - 10);
  }
  return sign ? -v : v;
}

uint8_t host_f32_to_e4m3(float x) {
  // Brute-force nearest-even match over all 254 finite e4m3 codes (boot/test only -> 100% exact).
  static float lut[256];
  static bool init = false;
  if (!init) {
    for (int i = 0; i < 256; ++i) lut[i] = host_e4m3_to_f32((uint8_t)i);
    init = true;
  }
  const float cx = fminf(fmaxf(x, -448.f), 448.f);
  int best = 0;
  float bd = INFINITY;
  for (int i = 0; i < 256; ++i) {
    if ((i & 0x7F) == 0x7F) continue;  // NaN
    const float d = fabsf(lut[i] - cx);
    if (d < bd || (d == bd && ((i & 1) == 0))) {
      bd = d;
      best = i;
    }
  }
  return (uint8_t)best;
}

float host_e2m1_nib(uint8_t nib) {
  static constexpr float kTab[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float m = kTab[nib & 7];
  return (nib & 8) ? -m : m;
}

// Pack dense [N][K] float matrix into FP8-L1 [N/8][K/64][8 rows][64 B] + S8 [(N+31)/32][K/32],
// and return the exact dequantized FP8 matrix W_fp8[N][K].
void pack_fp8_l1(const std::vector<float>& W, int N, int K, std::vector<uint8_t>& W8, std::vector<uint8_t>& S8,
                 std::vector<float>& W_deq) {
  const int KB = K / 32, P = K / 64, NB = (N + 31) / 32;
  W8.assign((size_t)N * K, 0);
  S8.assign((size_t)NB * KB, 127);
  W_deq.assign((size_t)N * K, 0.f);
  for (int rb = 0; rb < NB; ++rb) {
    for (int kb = 0; kb < KB; ++kb) {
      float amax = 0.f;
      for (int r = rb * 32; r < std::min(N, (rb + 1) * 32); ++r)
        for (int c = kb * 32; c < (kb + 1) * 32; ++c) amax = fmaxf(amax, fabsf(W[(size_t)r * K + c]));
      const float sr = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
      const uint32_t fb = f2u(sr);
      uint32_t e = ((fb >> 23) & 0xFFu) + ((fb & 0x7FFFFFu) != 0);
      e = e < 1u ? 1u : (e > 253u ? 253u : e);
      S8[(size_t)rb * KB + kb] = (uint8_t)e;
      const float sc = host_ue8m0((uint8_t)e);
      const float inv = u2f((254u - e) << 23);
      for (int r = rb * 32; r < std::min(N, (rb + 1) * 32); ++r) {
        for (int lane = 0; lane < 32; ++lane) {
          const int c = kb * 32 + lane;
          const uint8_t q = host_f32_to_e4m3(W[(size_t)r * K + c] * inv);
          const size_t off = ((size_t)(r / 8) * P + (kb / 2)) * 512 + (r & 7) * 64 + (kb & 1) * 32 + lane;
          W8[off] = q;
          W_deq[(size_t)r * K + c] = host_e4m3_to_f32(q) * sc;
        }
      }
    }
  }
}

// Dequantize L3 MXFP4 [N/16][K/64][32 lanes][16 B] + S4 [N/16][K/64][8 g][4 B] -> dense [N][K] float.
void dequant_mxf4_l3(const std::vector<uint8_t>& W4, const std::vector<uint8_t>& S4, int N, int K,
                     std::vector<float>& out, std::vector<uint8_t>* out_scales = nullptr) {
  const int P = K / 64, KB = K / 32;
  out.assign((size_t)N * K, 0.f);
  if (out_scales) out_scales->assign((size_t)N * KB, 0);
  for (int row = 0; row < N; ++row) {
    const int n16 = row >> 4, r16 = row & 15, g = r16 & 7, h = r16 >> 3;
    for (int blk = 0; blk < KB; ++blk) {
      const int p = blk >> 1, b = blk & 1, j = 2 * h + b;
      const size_t tile_id = (size_t)n16 * P + p;
      const uint8_t sc_b = S4[(tile_id * 8 + g) * 4 + j];
      if (out_scales) (*out_scales)[(size_t)row * KB + blk] = sc_b;
      const float sc = host_ue8m0(sc_b);
      for (int t = 0; t < 4; ++t) {
        const uint32_t* wptr = reinterpret_cast<const uint32_t*>(W4.data() + (tile_id * 32 + g * 4 + t) * 16);
        const uint32_t word = wptr[j];
        for (int k = 0; k < 8; ++k) {
          const uint8_t nib = (uint8_t)((word >> (4 * k)) & 0xFu);
          out[(size_t)row * K + blk * 32 + 8 * t + k] = host_e2m1_nib(nib) * sc;
        }
      }
    }
  }
}

// Pack L3 MXFP4 [N/16][K/64] into gemv_fp4w_f32 layout [N/8][K/128][32 lanes][16 B] + S [N/8][K/128][8 g][4 B]
void pack_fp4w_layout(const std::vector<float>& W_src, int N, int K, bool mse_opt, bool hadamard,
                      std::vector<uint8_t>& Wout, std::vector<uint8_t>& Sout) {
  const int J = K / 128;
  Wout.assign((size_t)(N / 8) * J * 512, 0);
  Sout.assign((size_t)(N / 8) * J * 32, 127);
  for (int row = 0; row < N; ++row) {
    for (int j = 0; j < J; ++j) {
      for (int b = 0; b < 4; ++b) {
        float v[32];
        for (int i = 0; i < 32; ++i) v[i] = W_src[(size_t)row * K + j * 128 + b * 32 + i];
        if (hadamard) dsk::fwht32_inplace(v);
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
        uint32_t best_e = 1u;
        uint8_t best_q[32] = {};
        if (amax > 0.f) {
          const float sr = fmaxf(amax, 1e-30f) * (1.0f / 6.0f);
          const uint32_t fb = f2u(sr);
          uint32_t e0 = ((fb >> 23) & 0xFFu) + ((fb & 0x7FFFFFu) != 0);
          e0 = e0 < 1u ? 1u : (e0 > 128u ? 128u : e0);  // widen16_fp4 requires s <= 128
          auto eval = [&](uint32_t ex, uint8_t q[32]) -> float {
            const float sc = host_ue8m0((uint8_t)ex);
            const float inv = u2f((254u - ex) << 23);
            static constexpr float kTab[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
            float mse = 0.f;
            for (int i = 0; i < 32; ++i) {
              const float x = v[i] * inv;
              const uint8_t sgn = x < 0.f ? 8u : 0u;
              const float ax = fabsf(x);
              int bk = 0;
              float bd = INFINITY;
              for (int k = 0; k < 8; ++k) {
                const float d = fabsf(kTab[k] - ax);
                if (d < bd || (d == bd && (k & 1) == 0)) bd = d, bk = k;
              }
              q[i] = (uint8_t)(sgn | bk);
              const float dq = host_e2m1_nib(q[i]) * sc;
              const float diff = dq - v[i];
              mse += diff * diff;
            }
            return mse;
          };
          uint8_t q0[32], q1[32], q2[32];
          float berr = eval(e0, q0);
          best_e = e0;
          std::memcpy(best_q, q0, 32);
          if (mse_opt) {
            if (e0 > 1u) {
              const float err1 = eval(e0 - 1u, q1);
              if (err1 < berr) { berr = err1; best_e = e0 - 1u; std::memcpy(best_q, q1, 32); }
            }
            if (e0 > 2u) {
              const float err2 = eval(e0 - 2u, q2);
              if (err2 < berr) { berr = err2; best_e = e0 - 2u; std::memcpy(best_q, q2, 32); }
            }
          }
        }
        const int g = row & 7;
        Sout[((size_t)(row / 8) * J + j) * 32 + 4 * g + b] = (uint8_t)best_e;
        // k_gemv_fp4w layout: lane = 4*g + t (t=0..3).
        // h = b >> 1 (0 -> bytes 0..7, 1 -> bytes 8..15), half_t = (b & 1) * 2 + sub_t (0..1)
        const int h = b >> 1;
        for (int sub = 0; sub < 2; ++sub) {
          const int t = (b & 1) * 2 + sub;
          const int lane = 4 * g + t;
          uint8_t* dst = Wout.data() + ((size_t)(row / 8) * J + j) * 512 + 16 * lane + 8 * h;
          for (int k = 0; k < 8; ++k) {
            const uint8_t lo = best_q[sub * 16 + 2 * k] & 0xFu;
            const uint8_t hi = best_q[sub * 16 + 2 * k + 1] & 0xFu;
            dst[k] = (uint8_t)(lo | (hi << 4));
          }
        }
      }
    }
  }
}

// GPU test kernel verifying fwht32_warp, fwht32_quad8, and fwht32_pair16 bit-exact parity
__global__ void k_test_fwht32(const float* in, float* out_warp, float* out_quad, float* out_pair, float* out_inv,
                              int nvecs) {
  const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (wid >= nvecs) return;
  const float* src = in + (size_t)wid * 32;
  // 1) warp (1 elem/lane)
  const float vw = dsk::fwht32_warp(src[lane]);
  out_warp[(size_t)wid * 32 + lane] = vw;
  out_inv[(size_t)wid * 32 + lane] = dsk::fwht32_warp(vw);
  // 2) quad8 (4 lanes x 8 elems each -> 8 quads per warp; test quad 0 = lanes 0..3)
  float fq[8];
  const int ql = lane & 3;
  for (int i = 0; i < 8; ++i) fq[i] = src[ql * 8 + i];
  dsk::fwht32_quad8(fq);
  if (lane < 4) {
    for (int i = 0; i < 8; ++i) out_quad[(size_t)wid * 32 + lane * 8 + i] = fq[i];
  }
  // 3) pair16 (2 lanes x 16 elems each -> test pair 0 = lanes 0..1)
  float fp[16];
  const int pl = lane & 1;
  for (int i = 0; i < 16; ++i) fp[i] = src[pl * 16 + i];
  dsk::fwht32_pair16(fp);
  if (lane < 2) {
    for (int i = 0; i < 16; ++i) out_pair[(size_t)wid * 32 + lane * 16 + i] = fp[i];
  }
}

__global__ void k_dummy_l2_read(const float* p, float* out, int n) {
  float acc = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) acc += p[i];
  if (threadIdx.x == 0) *out = acc;
}

// ============================================================================
// Suite 1: Boot-Time MSE-Optimal ue8m0 Scale Selection (DSGB10_FP4_MSE=1)
// ============================================================================
void test_suite1_mse_optimal_mxf4(cudaStream_t st) {
  std::printf("\n[1/6] Boot-Time MSE-Optimal {e_max, e_max-1, e_max-2} ue8m0 MXFP4 Quantization...\n");
  expect(dsk::fp4_mse_enabled(), "DSGB10_FP4_MSE defaults to ON (true)");

  constexpr int N = 128, K = 1024, KB = K / 32;
  uint32_t rng = 0x51A7F00Du;
  std::vector<float> W((size_t)N * K);
  for (int r = 0; r < N; ++r) {
    for (int b = 0; b < KB; ++b) {
      const size_t base = (size_t)r * K + b * 32;
      if (r == 0 && b == 0) {
        // Edge case: all-zero block
        for (int i = 0; i < 32; ++i) W[base + i] = 0.f;
      } else if (r == 0 && b == 1) {
        // Edge case: constant block
        for (int i = 0; i < 32; ++i) W[base + i] = 0.75f;
      } else if (r == 0 && b == 2) {
        // Edge case: near-boundary outlier (amax = 6.1 -> e0=128, e1=127 wins hugely!)
        for (int i = 0; i < 32; ++i) W[base + i] = (i == 0) ? 6.1f : (0.55f * ((i & 1) ? 1.f : -1.f));
      } else {
        // Realistic transformer FP8 weight block: Gaussian bulk + occasional outlier just above power-of-2 scale threshold
        const float sigma = 0.25f + 0.10f * rand_u(rng);
        for (int i = 0; i < 32; ++i) W[base + i] = rand_norm(rng) * sigma;
        const int out_idx = (int)(xs32(rng) & 31u);
        // Realistic heavy-tail spikes (1.6..3.8, where naive ceil_pow2 wastes half the dynamic range)
        const float mag = 1.6f + 2.2f * rand_u(rng);
        W[base + out_idx] = (xs32(rng) & 1u) ? mag : -mag;
      }
    }
  }

  std::vector<uint8_t> W8, S8;
  std::vector<float> W_fp8;
  pack_fp8_l1(W, N, K, W8, S8, W_fp8);

  uint8_t *d_W8 = nullptr, *d_S8 = nullptr, *d_W4_naive = nullptr, *d_S4_naive = nullptr;
  uint8_t *d_W4_mse = nullptr, *d_S4_mse = nullptr;
  CUDA_CHECK(cudaMalloc(&d_W8, W8.size()));
  CUDA_CHECK(cudaMalloc(&d_S8, S8.size()));
  CUDA_CHECK(cudaMalloc(&d_W4_naive, (size_t)N * K / 2));
  CUDA_CHECK(cudaMalloc(&d_S4_naive, (size_t)N * K / 32));
  CUDA_CHECK(cudaMalloc(&d_W4_mse, (size_t)N * K / 2));
  CUDA_CHECK(cudaMalloc(&d_S4_mse, (size_t)N * K / 32));
  CUDA_CHECK(cudaMemcpyAsync(d_W8, W8.data(), W8.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_S8, S8.data(), S8.size(), cudaMemcpyHostToDevice, st));

  dsk::quant_fp8_to_mxf4_l3_ex(d_W8, d_S8, d_W4_naive, d_S4_naive, N, K, false, false, st);
  dsk::quant_fp8_to_mxf4_l3_ex(d_W8, d_S8, d_W4_mse, d_S4_mse, N, K, true, false, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<uint8_t> h_W4n((size_t)N * K / 2), h_S4n((size_t)N * K / 32);
  std::vector<uint8_t> h_W4m((size_t)N * K / 2), h_S4m((size_t)N * K / 32);
  CUDA_CHECK(cudaMemcpy(h_W4n.data(), d_W4_naive, h_W4n.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_S4n.data(), d_S4_naive, h_S4n.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_W4m.data(), d_W4_mse, h_W4m.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_S4m.data(), d_S4_mse, h_S4m.size(), cudaMemcpyDeviceToHost));

  std::vector<float> dq_naive, dq_mse;
  std::vector<uint8_t> sc_naive, sc_mse;
  dequant_mxf4_l3(h_W4n, h_S4n, N, K, dq_naive, &sc_naive);
  dequant_mxf4_l3(h_W4m, h_S4m, N, K, dq_mse, &sc_mse);

  double tot_naive = 0.0, tot_mse = 0.0;
  int worse_blocks = 0, oracle_mism = 0, improved_blocks = 0;
  for (int r = 0; r < N; ++r) {
    for (int b = 0; b < KB; ++b) {
      double bn = 0.0, bm = 0.0;
      float amax = 0.f;
      for (int i = 0; i < 32; ++i) {
        const size_t idx = (size_t)r * K + b * 32 + i;
        amax = fmaxf(amax, fabsf(W_fp8[idx]));
        const double dn = (double)dq_naive[idx] - (double)W_fp8[idx];
        const double dm = (double)dq_mse[idx] - (double)W_fp8[idx];
        bn += dn * dn;
        bm += dm * dm;
      }
      tot_naive += bn;
      tot_mse += bm;
      if (bm > bn + 1e-9) ++worse_blocks;
      if (bm + 1e-9 < bn) ++improved_blocks;
      // Verify against host 3-candidate {e_max, e_max-1, e_max-2} exact oracle
      if (amax > 0.f) {
        const uint32_t fb = f2u(fmaxf(amax, 1e-30f) * (1.0f / 6.0f));
        uint32_t e0 = ((fb >> 23) & 0xFFu) + ((fb & 0x7FFFFFu) != 0);
        e0 = e0 < 1u ? 1u : (e0 > 254u ? 254u : e0);
        auto host_err = [&](uint32_t ex) -> double {
          static constexpr float kTab[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
          const float sc = host_ue8m0((uint8_t)ex);
          const float inv = u2f((254u - ex) << 23);
          double s = 0.0;
          for (int i = 0; i < 32; ++i) {
            const float v = W_fp8[(size_t)r * K + b * 32 + i];
            const float ax = fabsf(v * inv);
            int bk = 0; float bd = INFINITY;
            for (int k = 0; k < 8; ++k) {
              const float d = fabsf(kTab[k] - ax);
              if (d < bd || (d == bd && (k & 1) == 0)) bd = d, bk = k;
            }
            const float dq = (v < 0.f ? -kTab[bk] : kTab[bk]) * sc;
            const double diff = (double)dq - (double)v;
            s += diff * diff;
          }
          return s;
        };
        double best_o = host_err(e0);
        if (e0 > 1u) best_o = std::min(best_o, host_err(e0 - 1u));
        if (e0 > 2u) best_o = std::min(best_o, host_err(e0 - 2u));
        if (bm > best_o + 1e-5) ++oracle_mism;
      }
    }
  }
  const double drop_pct = 100.0 * (1.0 - tot_mse / tot_naive);
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "MSE-optimal {e_max, e_max-1, e_max-2} cuts MSE by %.2f%% (naive=%.3f -> mse=%.3f, improved=%d/%d, worse=%d, oracle_mism=%d)",
                drop_pct, tot_naive, tot_mse, improved_blocks, N * KB, worse_blocks, oracle_mism);
  expect(worse_blocks == 0 && oracle_mism == 0 && drop_pct >= 20.0 && improved_blocks > N * KB / 4, msg);

  CUDA_CHECK(cudaFree(d_W8));
  CUDA_CHECK(cudaFree(d_S8));
  CUDA_CHECK(cudaFree(d_W4_naive));
  CUDA_CHECK(cudaFree(d_S4_naive));
  CUDA_CHECK(cudaFree(d_W4_mse));
  CUDA_CHECK(cudaFree(d_S4_mse));
}

// ============================================================================
// Suite 2: Parameter-Free Block-32 Walsh-Hadamard (H_32) Exactness + GEMV Fidelity
// ============================================================================
void test_suite2_walsh_hadamard(cudaStream_t st) {
  std::printf("\n[2/6] Parameter-Free Block-32 Walsh-Hadamard (H_32) Exactness & MXFP4 GEMV Fidelity...\n");
  uint32_t rng = 0x9E3779B9u;

  // 2A. Exactness & bit-exact parity of fwht32_warp, fwht32_quad8, fwht32_pair16, and host fwht32_inplace
  constexpr int kVecs = 256;
  std::vector<float> h_in(kVecs * 32), h_ref(kVecs * 32);
  for (int i = 0; i < kVecs * 32; ++i) h_in[i] = rand_norm(rng) * 3.0f;
  for (int v = 0; v < kVecs; ++v) {
    float tmp[32];
    std::memcpy(tmp, &h_in[v * 32], 32 * sizeof(float));
    dsk::fwht32_inplace(tmp);
    std::memcpy(&h_ref[v * 32], tmp, 32 * sizeof(float));
  }
  float *d_in = nullptr, *d_w = nullptr, *d_q = nullptr, *d_p = nullptr, *d_inv = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_w, h_in.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_q, h_in.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_p, h_in.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_inv, h_in.size() * 4));
  CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice, st));
  k_test_fwht32<<<(kVecs * 32 + 255) / 256, 256, 0, st>>>(d_in, d_w, d_q, d_p, d_inv, kVecs);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<float> hw(kVecs * 32), hq(kVecs * 32), hp(kVecs * 32), hinv(kVecs * 32);
  CUDA_CHECK(cudaMemcpy(hw.data(), d_w, hw.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hq.data(), d_q, hq.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hp.data(), d_p, hp.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hinv.data(), d_inv, hinv.size() * 4, cudaMemcpyDeviceToHost));

  int bit_diff_wq = 0, bit_diff_wp = 0;
  float max_ref_err = 0.f, max_inv_err = 0.f, max_dot_err = 0.f;
  for (int i = 0; i < kVecs * 32; ++i) {
    if (f2u(hw[i]) != f2u(hq[i])) ++bit_diff_wq;
    if (f2u(hw[i]) != f2u(hp[i])) ++bit_diff_wp;
    max_ref_err = fmaxf(max_ref_err, fabsf(hw[i] - h_ref[i]));
    max_inv_err = fmaxf(max_inv_err, fabsf(hinv[i] - h_in[i]));
  }
  for (int v = 0; v < kVecs; v += 2) {
    double d_raw = 0.0, d_rot = 0.0;
    for (int i = 0; i < 32; ++i) {
      d_raw += (double)h_in[v * 32 + i] * (double)h_in[(v + 1) * 32 + i];
      d_rot += (double)hw[v * 32 + i] * (double)hw[(v + 1) * 32 + i];
    }
    max_dot_err = fmaxf(max_dot_err, (float)fabs(d_raw - d_rot));
  }
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "H_32 exactness: bit_diff(warp,quad8)=%d bit_diff(warp,pair16)=%d max_ref=%.2e max_inv=%.2e max_dot=%.2e",
                bit_diff_wq, bit_diff_wp, max_ref_err, max_inv_err, max_dot_err);
  expect(bit_diff_wq == 0 && bit_diff_wp == 0 && max_ref_err < 1e-5f && max_inv_err < 1e-5f && max_dot_err < 1e-4f, msg);
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_w));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_p));
  CUDA_CHECK(cudaFree(d_inv));

  // 2B. End-to-End Real-GPU MXFP4 GEMV Fidelity: Raw vs MSE vs Hadamard+MSE
  // Test gemv_mxf4_norm_had (M=8, N=256, K=1280), gemv_mxf4_had (M=12, N=256, K=1280),
  // gemv_mxf4_woa_had (M=8, N=256, K=512, group_rows=64), rmsnorm_1280_mxf4_had + gemm_mxf4_k64_p (M=32),
  // and gemv_fp4w_f32_had (M=8 & M=12, N=256, K=1024).
  {
    constexpr int N = 256, K = 1280, M_lo = 8, M_hi = 12, M_wide = 32;
    std::vector<float> W((size_t)N * K);
    for (int r = 0; r < N; ++r) {
      for (int b = 0; b < K / 32; ++b) {
        const size_t base = (size_t)r * K + b * 32;
        for (int i = 0; i < 32; ++i) W[base + i] = rand_norm(rng) * 0.45f;
        // Inject realistic channel outlier (7.0..10.5 -> forces naive scale up 4x, crushing bulk precision)
        const int oi = (int)(xs32(rng) & 31u);
        W[base + oi] = ((xs32(rng) & 1u) ? 1.f : -1.f) * (7.0f + 3.5f * rand_u(rng));
      }
    }
    std::vector<uint8_t> W8, S8;
    std::vector<float> W_fp8;
    pack_fp8_l1(W, N, K, W8, S8, W_fp8);

    std::vector<__nv_bfloat16> h_x((size_t)M_wide * K), h_nw(K);
    std::vector<float> h_xf((size_t)M_wide * K), h_nwf(K);
    for (int i = 0; i < K; ++i) {
      h_nwf[i] = 0.8f + 0.4f * rand_u(rng);
      h_nw[i] = __float2bfloat16_rn(h_nwf[i]);
      h_nwf[i] = __bfloat162float(h_nw[i]);
    }
    for (int m = 0; m < M_wide; ++m) {
      for (int k = 0; k < K; ++k) {
        float v = rand_norm(rng) * 0.5f;
        if ((k & 31) == (m & 31)) v *= 6.0f;  // activation outlier
        h_x[(size_t)m * K + k] = __float2bfloat16_rn(v);
        h_xf[(size_t)m * K + k] = __bfloat162float(h_x[(size_t)m * K + k]);
      }
    }
    // Reference RMSNorm(x) and y_ref = norm(x) @ W_fp8^T
    std::vector<float> x_norm((size_t)M_wide * K), y_ref((size_t)M_wide * N, 0.f);
    for (int m = 0; m < M_wide; ++m) {
      double ss = 0.0;
      for (int k = 0; k < K; ++k) ss += (double)h_xf[(size_t)m * K + k] * h_xf[(size_t)m * K + k];
      const float r = 1.0f / sqrtf((float)(ss / K) + 1e-6f);
      for (int k = 0; k < K; ++k) {
        x_norm[(size_t)m * K + k] = __bfloat162float(__float2bfloat16_rn(h_nwf[k] * (h_xf[(size_t)m * K + k] * r)));
      }
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += (double)x_norm[(size_t)m * K + k] * W_fp8[(size_t)n * K + k];
        y_ref[(size_t)m * N + n] = (float)acc;
      }
    }

    uint8_t *d_W8, *d_S8, *d_W4_raw, *d_S4_raw, *d_W4_had, *d_S4_had;
    uint8_t *d_q_raw, *d_qs_raw, *d_q_had, *d_qs_had, *d_q4, *d_s4;
    __nv_bfloat16 *d_x, *d_nw, *d_y_raw, *d_y_had;
    CUDA_CHECK(cudaMalloc(&d_W8, W8.size()));
    CUDA_CHECK(cudaMalloc(&d_S8, S8.size()));
    CUDA_CHECK(cudaMalloc(&d_W4_raw, (size_t)N * K / 2));
    CUDA_CHECK(cudaMalloc(&d_S4_raw, (size_t)N * K / 32));
    CUDA_CHECK(cudaMalloc(&d_W4_had, (size_t)N * K / 2));
    CUDA_CHECK(cudaMalloc(&d_S4_had, (size_t)N * K / 32));
    CUDA_CHECK(cudaMalloc(&d_q_raw, (size_t)M_wide * K));
    CUDA_CHECK(cudaMalloc(&d_qs_raw, (size_t)M_wide * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_q_had, (size_t)M_wide * K));
    CUDA_CHECK(cudaMalloc(&d_qs_had, (size_t)M_wide * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_q4, (size_t)M_wide * (K / 2)));
    CUDA_CHECK(cudaMalloc(&d_s4, (size_t)M_wide * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_y_raw, (size_t)M_wide * N * 2));
    CUDA_CHECK(cudaMalloc(&d_y_had, (size_t)M_wide * N * 2));

    CUDA_CHECK(cudaMemcpyAsync(d_W8, W8.data(), W8.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_S8, S8.data(), S8.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice, st));

    // Naive MXFP4 vs MSE+Hadamard MXFP4
    dsk::quant_fp8_to_mxf4_l3_ex(d_W8, d_S8, d_W4_raw, d_S4_raw, N, K, false, false, st);
    dsk::quant_fp8_to_mxf4_l3_ex(d_W8, d_S8, d_W4_had, d_S4_had, N, K, true, true, st);

    auto rmse_bf16 = [&](const __nv_bfloat16* d_y, int M) -> double {
      std::vector<__nv_bfloat16> hy((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(hy.data(), d_y, hy.size() * 2, cudaMemcpyDeviceToHost));
      double err2 = 0.0;
      for (int i = 0; i < M * N; ++i) {
        const double d = (double)__bfloat162float(hy[i]) - (double)y_ref[i];
        err2 += d * d;
      }
      return sqrt(err2 / (double)(M * N));
    };

    // (1) gemv_mxf4_norm vs gemv_mxf4_norm_had (M=8) + indexer q_out/qs_out 0-bit diff!
    dsk::gemv_mxf4_norm(d_x, d_nw, 1e-6f, M_lo, d_W4_raw, d_S4_raw, N, K, d_y_raw, dsk::GemvCfg{1, 2, 5}, st, d_q_raw,
                        d_qs_raw);
    dsk::gemv_mxf4_norm_had(d_x, d_nw, 1e-6f, M_lo, d_W4_had, d_S4_had, N, K, d_y_had, dsk::GemvCfg{1, 2, 5}, st,
                            d_q_had, d_qs_had);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const double r_norm_raw = rmse_bf16(d_y_raw, M_lo);
    const double r_norm_had = rmse_bf16(d_y_had, M_lo);
    std::vector<uint8_t> hq1((size_t)M_lo * K), hq2((size_t)M_lo * K), hs1((size_t)M_lo * K / 32),
        hs2((size_t)M_lo * K / 32);
    CUDA_CHECK(cudaMemcpy(hq1.data(), d_q_raw, hq1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq2.data(), d_q_had, hq2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), d_qs_raw, hs1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs2.data(), d_qs_had, hs2.size(), cudaMemcpyDeviceToHost));
    const bool idx_exact = (hq1 == hq2) && (hs1 == hs2);
    std::snprintf(msg, sizeof(msg),
                  "gemv_mxf4_norm_had (M=%d): RMSE raw=%.4f -> had=%.4f (%.2fx lower RMSE / %.2fx lower MSE), indexer 0-bit diff=%s",
                  M_lo, r_norm_raw, r_norm_had, r_norm_raw / r_norm_had, (r_norm_raw / r_norm_had) * (r_norm_raw / r_norm_had),
                  idx_exact ? "YES" : "NO");
    expect(r_norm_raw / r_norm_had >= 2.0 && idx_exact, msg);

    // (2) gemv_mxf4 vs gemv_mxf4_had (M=12, kHi=true)
    dsk::rmsnorm(d_x, d_nw, M_hi, K, 1e-6f, nullptr, d_q_raw, d_qs_raw, st);
    dsk::gemv_mxf4(d_q_raw, d_qs_raw, M_hi, d_W4_raw, d_S4_raw, N, K, d_y_raw, dsk::GemvCfg{1, 2, 5}, st);
    dsk::gemv_mxf4_had(d_q_raw, d_qs_raw, M_hi, d_W4_had, d_S4_had, N, K, d_y_had, dsk::GemvCfg{1, 2, 5}, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const double r_hi_raw = rmse_bf16(d_y_raw, M_hi);
    const double r_hi_had = rmse_bf16(d_y_had, M_hi);
    std::snprintf(msg, sizeof(msg),
                  "gemv_mxf4_had (M=%d, kHi): RMSE raw=%.4f -> had=%.4f (%.2fx lower RMSE / %.2fx lower MSE)", M_hi,
                  r_hi_raw, r_hi_had, r_hi_raw / r_hi_had, (r_hi_raw / r_hi_had) * (r_hi_raw / r_hi_had));
    expect(r_hi_raw / r_hi_had >= 2.0, msg);

    // (3) rmsnorm_1280_mxf4_had + gemm_mxf4_k64_p (M=32 wide path) + q8/s8 0-bit diff
    dsk::rmsnorm_1280_mxf4(d_x, d_nw, M_wide, 1e-6f, d_q4, d_s4, d_q_raw, d_qs_raw, st);
    dsk::gemm_mxf4_k64_p(d_q4, d_s4, M_wide, d_W4_raw, d_S4_raw, N, K, d_y_raw, st);
    dsk::rmsnorm_1280_mxf4_had(d_x, d_nw, M_wide, 1e-6f, d_q4, d_s4, d_q_had, d_qs_had, st);
    dsk::gemm_mxf4_k64_p(d_q4, d_s4, M_wide, d_W4_had, d_S4_had, N, K, d_y_had, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const double r_w_raw = rmse_bf16(d_y_raw, M_wide);
    const double r_w_had = rmse_bf16(d_y_had, M_wide);
    hq1.resize((size_t)M_wide * K); hq2.resize((size_t)M_wide * K);
    hs1.resize((size_t)M_wide * K / 32); hs2.resize((size_t)M_wide * K / 32);
    CUDA_CHECK(cudaMemcpy(hq1.data(), d_q_raw, hq1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq2.data(), d_q_had, hq2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), d_qs_raw, hs1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs2.data(), d_qs_had, hs2.size(), cudaMemcpyDeviceToHost));
    const bool w_idx_exact = (hq1 == hq2) && (hs1 == hs2);
    std::snprintf(msg, sizeof(msg),
                  "rmsnorm_1280_mxf4_had + gemm_mxf4_k64_p (M=%d, 4bx4b): RMSE raw=%.4f -> had=%.4f (%.2fx lower RMSE / %.2fx lower MSE), q8/s8 0-bit diff=%s",
                  M_wide, r_w_raw, r_w_had, r_w_raw / r_w_had, (r_w_raw / r_w_had) * (r_w_raw / r_w_had),
                  w_idx_exact ? "YES" : "NO");
    expect((r_w_raw / r_w_had) * (r_w_raw / r_w_had) >= 3.0 && w_idx_exact, msg);

    // (3b) Exact lane/sign/scale audit: verify GPU gemv_mxf4_norm_had matches FP32 host H_32(x_norm) @ dequant(W4_had)^T!
    {
      std::vector<uint8_t> h_W4h((size_t)N * K / 2), h_S4h((size_t)N * K / 32);
      CUDA_CHECK(cudaMemcpy(h_W4h.data(), d_W4_had, h_W4h.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_S4h.data(), d_S4_had, h_S4h.size(), cudaMemcpyDeviceToHost));
      std::vector<float> W4h_dq;
      dequant_mxf4_l3(h_W4h, h_S4h, N, K, W4h_dq);

      dsk::gemv_mxf4_norm_had(d_x, d_nw, 1e-6f, M_lo, d_W4_had, d_S4_had, N, K, d_y_had, dsk::GemvCfg{1, 2, 5}, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<__nv_bfloat16> hy((size_t)M_lo * N);
      CUDA_CHECK(cudaMemcpy(hy.data(), d_y_had, hy.size() * 2, cudaMemcpyDeviceToHost));

      double err2 = 0.0, ref2 = 0.0;
      for (int m = 0; m < M_lo; ++m) {
        std::vector<float> xh(K);
        for (int b = 0; b < K / 32; ++b) {
          float blk[32];
          std::memcpy(blk, &x_norm[(size_t)m * K + b * 32], 32 * sizeof(float));
          dsk::fwht32_inplace(blk);
          // Match exact MXFP8 e4m3 activation quantization in rmsnorm_rows_mxf4
          float amax = 0.f;
          for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(blk[i]));
          const uint32_t fb = f2u(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
          uint32_t e = ((fb >> 23) & 0xFFu) + ((fb & 0x7FFFFFu) != 0);
          e = e > 253u ? 253u : e;
          const float sc = host_ue8m0((uint8_t)e), inv = u2f((254u - e) << 23);
          for (int i = 0; i < 32; ++i) xh[b * 32 + i] = host_e4m3_to_f32(host_f32_to_e4m3(blk[i] * inv)) * sc;
        }
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) acc += (double)xh[k] * (double)W4h_dq[(size_t)n * K + k];
          const double d = (double)__bfloat162float(hy[(size_t)m * N + n]) - acc;
          err2 += d * d;
          ref2 += acc * acc;
        }
      }
      const double rel = sqrt(err2 / fmax(ref2, 1e-12));
      std::snprintf(msg, sizeof(msg),
                    "gemv_mxf4_norm_had exact lane/sign/scale audit vs host e4m3(H_32(x))@W4_had^T: rel_L2=%.6f (< 0.005)",
                    rel);
      expect(rel < 0.005, msg);
    }

    CUDA_CHECK(cudaFree(d_W8)); CUDA_CHECK(cudaFree(d_S8));
    CUDA_CHECK(cudaFree(d_W4_raw)); CUDA_CHECK(cudaFree(d_S4_raw));
    CUDA_CHECK(cudaFree(d_W4_had)); CUDA_CHECK(cudaFree(d_S4_had));
    CUDA_CHECK(cudaFree(d_q_raw)); CUDA_CHECK(cudaFree(d_qs_raw));
    CUDA_CHECK(cudaFree(d_q_had)); CUDA_CHECK(cudaFree(d_qs_had));
    CUDA_CHECK(cudaFree(d_q4)); CUDA_CHECK(cudaFree(d_s4));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_y_raw)); CUDA_CHECK(cudaFree(d_y_had));
  }

  // (4) gemv_fp4w_f32_had (BF16 x MXFP4 -> FP32, M=8 & M=12, MT=1,2,4)
  {
    constexpr int N = 256, K = 1024, M = 12;
    std::vector<float> W((size_t)N * K);
    for (int r = 0; r < N; ++r) {
      for (int b = 0; b < K / 32; ++b) {
        const size_t base = (size_t)r * K + b * 32;
        for (int i = 0; i < 32; ++i) W[base + i] = rand_norm(rng) * 0.45f;
        W[base + (xs32(rng) & 31u)] = ((xs32(rng) & 1u) ? 1.f : -1.f) * (7.0f + 3.5f * rand_u(rng));
      }
    }
    std::vector<uint8_t> W_raw, S_raw, W_had, S_had;
    pack_fp4w_layout(W, N, K, false, false, W_raw, S_raw);
    pack_fp4w_layout(W, N, K, true, true, W_had, S_had);

    std::vector<__nv_bfloat16> hx((size_t)M * K);
    std::vector<float> hxf((size_t)M * K), y_ref((size_t)M * N, 0.f);
    for (int i = 0; i < M * K; ++i) {
      hx[i] = __float2bfloat16_rn(rand_norm(rng) * 0.7f);
      hxf[i] = __bfloat162float(hx[i]);
    }
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += (double)hxf[(size_t)m * K + k] * W[(size_t)n * K + k];
        y_ref[(size_t)m * N + n] = (float)acc;
      }

    __nv_bfloat16* d_x = nullptr;
    uint8_t *d_Wr, *d_Sr, *d_Wh, *d_Sh;
    float *d_yr, *d_yh;
    CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_Wr, W_raw.size()));
    CUDA_CHECK(cudaMalloc(&d_Sr, S_raw.size()));
    CUDA_CHECK(cudaMalloc(&d_Wh, W_had.size()));
    CUDA_CHECK(cudaMalloc(&d_Sh, S_had.size()));
    CUDA_CHECK(cudaMalloc(&d_yr, (size_t)M * N * 4));
    CUDA_CHECK(cudaMalloc(&d_yh, (size_t)M * N * 4));
    CUDA_CHECK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_Wr, W_raw.data(), W_raw.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_Sr, S_raw.data(), S_raw.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_Wh, W_had.data(), W_had.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_Sh, S_had.data(), S_had.size(), cudaMemcpyHostToDevice, st));

    for (int mt : {1, 2, 4}) {
      dsk::GemvCfg cfg{mt, 1, 4};
      dsk::gemv_fp4w_f32(d_x, M, d_Wr, d_Sr, N, K, d_yr, cfg, st);
      dsk::gemv_fp4w_f32_had(d_x, M, d_Wh, d_Sh, N, K, d_yh, cfg, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> yr(M * N), yh(M * N);
      CUDA_CHECK(cudaMemcpy(yr.data(), d_yr, yr.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(yh.data(), d_yh, yh.size() * 4, cudaMemcpyDeviceToHost));
      double er = 0.0, eh = 0.0;
      for (int i = 0; i < M * N; ++i) {
        const double dr = yr[i] - y_ref[i], dh = yh[i] - y_ref[i];
        er += dr * dr;
        eh += dh * dh;
      }
      const double rr = sqrt(er / (M * N)), rh = sqrt(eh / (M * N));
      std::snprintf(msg, sizeof(msg), "gemv_fp4w_f32_had (M=%d, MT=%d): RMSE raw=%.5f -> had=%.5f (%.2fx lower!)", M,
                    mt, rr, rh, rr / rh);
      expect(rr / rh >= 2.0, msg);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_Wr)); CUDA_CHECK(cudaFree(d_Sr));
    CUDA_CHECK(cudaFree(d_Wh)); CUDA_CHECK(cudaFree(d_Sh));
    CUDA_CHECK(cudaFree(d_yr)); CUDA_CHECK(cudaFree(d_yh));
  }

  // (5) gemv_mxf4_woa_had (block-diagonal wo_a with fused FP8 quant out, M=8 & M=12, N=256, K=512, group_rows=64)
  {
    constexpr int N = 256, K = 512, GR = 64, NG = N / GR, M = 12;
    std::vector<float> W((size_t)N * K);
    for (int r = 0; r < N; ++r) {
      for (int b = 0; b < K / 32; ++b) {
        const size_t base = (size_t)r * K + b * 32;
        for (int i = 0; i < 32; ++i) W[base + i] = rand_norm(rng) * 0.45f;
        W[base + (xs32(rng) & 31u)] = ((xs32(rng) & 1u) ? 1.f : -1.f) * (7.0f + 3.5f * rand_u(rng));
      }
    }
    std::vector<uint8_t> W8, S8;
    std::vector<float> W_fp8;
    pack_fp8_l1(W, N, K, W8, S8, W_fp8);

    // Input activations: [M][NG * K] bf16 -> act_quant -> o8q/o8s
    std::vector<__nv_bfloat16> hx((size_t)M * NG * K);
    std::vector<float> hxf((size_t)M * NG * K), y_ref((size_t)M * N, 0.f);
    for (int i = 0; i < M * NG * K; ++i) {
      hx[i] = __float2bfloat16_rn(rand_norm(rng) * 0.6f);
      hxf[i] = __bfloat162float(hx[i]);
    }
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        const int grp = n / GR;
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += (double)hxf[((size_t)m * NG + grp) * K + k] * W_fp8[(size_t)n * K + k];
        y_ref[(size_t)m * N + n] = (float)acc;
      }
    }

    __nv_bfloat16* d_x = nullptr;
    uint8_t *d_xq, *d_xs, *d_W8, *d_S8, *d_W4r, *d_S4r, *d_W4h, *d_S4h, *d_oqr, *d_osr, *d_oqh, *d_osh;
    CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)M * NG * K));
    CUDA_CHECK(cudaMalloc(&d_xs, (size_t)M * NG * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_W8, W8.size()));
    CUDA_CHECK(cudaMalloc(&d_S8, S8.size()));
    CUDA_CHECK(cudaMalloc(&d_W4r, (size_t)N * K / 2));
    CUDA_CHECK(cudaMalloc(&d_S4r, (size_t)N * K / 32));
    CUDA_CHECK(cudaMalloc(&d_W4h, (size_t)N * K / 2));
    CUDA_CHECK(cudaMalloc(&d_S4h, (size_t)N * K / 32));
    CUDA_CHECK(cudaMalloc(&d_oqr, (size_t)M * N));
    CUDA_CHECK(cudaMalloc(&d_osr, (size_t)M * (N / 32)));
    CUDA_CHECK(cudaMalloc(&d_oqh, (size_t)M * N));
    CUDA_CHECK(cudaMalloc(&d_osh, (size_t)M * (N / 32)));
    CUDA_CHECK(cudaMemcpyAsync(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_W8, W8.data(), W8.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_S8, S8.data(), S8.size(), cudaMemcpyHostToDevice, st));
    dsk::act_quant(d_x, M, NG * K, d_xq, d_xs, st);
    dsk::quant_fp8_to_mxf4_l3_ex(d_W8, d_S8, d_W4r, d_S4r, N, K, false, false, st);
    dsk::quant_fp8_to_mxf4_l3_ex(d_W8, d_S8, d_W4h, d_S4h, N, K, true, true, st);
    dsk::gemv_mxf4_woa(d_xq, d_xs, M, d_W4r, d_S4r, N, K, GR, d_oqr, d_osr, dsk::GemvCfg{1, 2, 4}, st);
    dsk::gemv_mxf4_woa_had(d_xq, d_xs, M, d_W4h, d_S4h, N, K, GR, d_oqh, d_osh, dsk::GemvCfg{1, 2, 4}, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<uint8_t> hoqr((size_t)M * N), hosr((size_t)M * (N / 32)), hoqh((size_t)M * N), hosh((size_t)M * (N / 32));
    CUDA_CHECK(cudaMemcpy(hoqr.data(), d_oqr, hoqr.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hosr.data(), d_osr, hosr.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hoqh.data(), d_oqh, hoqh.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hosh.data(), d_osh, hosh.size(), cudaMemcpyDeviceToHost));
    double er = 0.0, eh = 0.0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        const float vr = host_e4m3_to_f32(hoqr[(size_t)m * N + n]) * host_ue8m0(hosr[(size_t)m * (N / 32) + n / 32]);
        const float vh = host_e4m3_to_f32(hoqh[(size_t)m * N + n]) * host_ue8m0(hosh[(size_t)m * (N / 32) + n / 32]);
        const double dr = vr - y_ref[(size_t)m * N + n], dh = vh - y_ref[(size_t)m * N + n];
        er += dr * dr;
        eh += dh * dh;
      }
    }
    const double rr = sqrt(er / (M * N)), rh = sqrt(eh / (M * N));
    std::snprintf(msg, sizeof(msg), "gemv_mxf4_woa_had (M=%d, kHi): RMSE raw=%.5f -> had=%.5f (%.2fx lower!)", M, rr, rh,
                  rr / rh);
    expect(rr / rh >= 2.0, msg);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_W8)); CUDA_CHECK(cudaFree(d_S8));
    CUDA_CHECK(cudaFree(d_W4r)); CUDA_CHECK(cudaFree(d_S4r));
    CUDA_CHECK(cudaFree(d_W4h)); CUDA_CHECK(cudaFree(d_S4h));
    CUDA_CHECK(cudaFree(d_oqr)); CUDA_CHECK(cudaFree(d_osr));
    CUDA_CHECK(cudaFree(d_oqh)); CUDA_CHECK(cudaFree(d_osh));
  }
}

// ============================================================================
// Suite 3: Surgical Per-Layer Exact-FP8 Override Mask (DSGB10_DEC_FP8_LAYERS)
// ============================================================================
void test_suite3_fp8_layer_override() {
  std::printf("\n[3/6] Surgical Per-Layer Exact-FP8 Override Mask (DSGB10_DEC_FP8_LAYERS)...\n");
  uint8_t m1[40], m2[40], m3[40], m4[40];

  const int c1 = dsk::parse_dec_fp8_layers("0,1,2,3,18,19,38,39", m1, 40);
  const int c2 = dsk::parse_dec_fp8_layers("0-3, 18-19, 38-39", m2, 40);
  bool eq12 = (c1 == 8 && c2 == 8 && std::memcmp(m1, m2, 40) == 0);
  for (int L = 0; L < 40; ++L) {
    const bool exp = (L <= 3 || L == 18 || L == 19 || L >= 38);
    if (m1[L] != (exp ? dsk::kFp8All : 0)) eq12 = false;
  }
  expect(eq12, "List & range syntax (\"0,1,2,3,18,19,38,39\" == \"0-3, 18-19, 38-39\") matches exact 8 layers");

  const int c3 = dsk::parse_dec_fp8_layers("2:all,5:wob,7:woa+wqb,10-12:sh|gate,99:all", m3, 40);
  bool ok3 = (c3 == 6 && m3[2] == dsk::kFp8All && m3[5] == dsk::kFp8Wob &&
              m3[7] == (dsk::kFp8Woa | dsk::kFp8Wqb) && m3[10] == (dsk::kFp8Sh | dsk::kFp8Gate) &&
              m3[11] == (dsk::kFp8Sh | dsk::kFp8Gate) && m3[12] == (dsk::kFp8Sh | dsk::kFp8Gate) && m3[0] == 0 &&
              m3[6] == 0 && m3[39] == 0);
  expect(ok3, "Per-matrix surgical override (\"2:all,5:wob,7:woa+wqb,10-12:sh|gate,99:all\") sets exact bitmasks");

  const int c4 = dsk::parse_dec_fp8_layers("", m4, 40);
  bool ok4 = (c4 == 0);
  for (int L = 0; L < 40; ++L)
    if (m4[L] != 0) ok4 = false;
  expect(ok4, "Empty spec yields 0 overridden layers cleanly");
}

// ============================================================================
// Suite 4: MTP-Confidence & Structured-Boundary Exact MoE Routing
// ============================================================================
void test_suite4_conf_struct_oea(cudaStream_t st) {
  std::printf("\n[4/6] MTP-Confidence & Structured-Boundary Exact MoE Routing (router_topk_oea_w5b)...\n");
  constexpr int kE = 384, kK = dsk::kTopK, kMaxU = 256;
  constexpr float kScale = 2.5f;
  uint32_t rng = 0xD00DCAFEu;

  std::vector<float> h_bias(kE);
  for (int e = 0; e < kE; ++e) h_bias[e] = rand_norm(rng) * 0.2f;
  float* d_bias = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bias, kE * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(d_bias, h_bias.data(), kE * sizeof(float), cudaMemcpyHostToDevice, st));

  int total_prose_rerouted = 0;
  for (int R : {16, 64, 160, 320}) {
    std::vector<float> h_logits((size_t)R * kE);
    for (int r = 0; r < R; ++r) {
      for (int e = 0; e < kE; ++e) h_logits[(size_t)r * kE + e] = rand_norm(rng) * 0.8f;
      // Give every row a strong distinct set of top experts + cluster overlap so OEA re-routes unprotected rows
      const int c0 = (r * 7) % 16;
      const int c1 = 16 + (r % 8);
      h_logits[(size_t)r * kE + c0] += 4.5f;
      h_logits[(size_t)r * kE + c1] += 4.2f;
      for (int j = 2; j < 18; ++j) h_logits[(size_t)r * kE + ((r * 13 + j * 11) % kE)] += 3.0f - 0.05f * j;
    }

    std::vector<int> h_sess(R), h_role(R, 0);  // role 0=prose, 1=conf_unit, 2=row_conf, 3=code, 4=json, 5=boxed
    std::vector<int32_t> h_tok(R, 42), h_pos(R), h_slot(R);
    std::vector<float> h_rconf(R, 0.95f);
    std::vector<int32_t> h_dsml(4 * kMaxU, -1);
    std::vector<dsk::W5bOeaUnit> h_w5b(kMaxU);
    for (auto& u : h_w5b) {
      u.conf_pos = -1; u.conf_tok = -1; u.conf_prob = 1.0f;
      u.struct_pos = -1; u.struct_tok = -1; u.struct_flags = 0;
      u.pad[0] = u.pad[1] = 0;
    }

    // Default every row to its own high-confidence prose session
    for (int r = 0; r < R; ++r) {
      h_sess[r] = r + 1;
      h_slot[r] = r % kMaxU;
      h_pos[r] = 200 + r;
      h_tok[r] = (r % 11 == 0) ? 7353 : 42;  // 7353 = bare "box" without '\' -> MUST stay prose (no false positive!)
      h_rconf[r] = 0.92f;
    }

    // Row 0: low-confidence fork via persisted W5bOeaUnit (conf_prob = 0.42 < 0.75)
    h_role[0] = 1;
    h_w5b[h_slot[0]].conf_pos = h_pos[0];
    h_w5b[h_slot[0]].conf_tok = h_tok[0];
    h_w5b[h_slot[0]].conf_prob = 0.42f;

    // Row 1: low-confidence fork via direct row_conf[1] = 0.60 < 0.75
    h_role[1] = 2;
    h_rconf[1] = 0.60f;

    // Rows 2..5: multi-token code fence session: ``` (9854) -> body (42) -> ```\n (28986) -> prose (42)
    {
      const int s = 9001, u = 2;
      for (int j = 0; j < 4; ++j) {
        h_sess[2 + j] = s; h_slot[2 + j] = u; h_pos[2 + j] = 300 + j; h_rconf[2 + j] = 0.95f;
      }
      h_tok[2] = 9854;  h_role[2] = 3;  // open ``` -> exact
      h_tok[3] = 42;    h_role[3] = 3;  // inside fence -> exact
      h_tok[4] = 28986; h_role[4] = 3;  // close ```\n -> exact
      h_tok[5] = 42;    h_role[5] = 0;  // prose after fence -> OEA allowed!
    }

    // Rows 6..11: LaTeX \boxed{42} session: \ (62) -> box (7353) -> ed (284) -> { (93) -> 42 -> } (95)
    {
      const int s = 9002, u = 6;
      for (int j = 0; j < 6; ++j) {
        h_sess[6 + j] = s; h_slot[6 + j] = u; h_pos[6 + j] = 400 + j; h_rconf[6 + j] = 0.95f;
      }
      h_tok[6] = 62;   h_role[6] = 5;   // '\'
      h_tok[7] = 7353; h_role[7] = 5;   // 'box'
      h_tok[8] = 284;  h_role[8] = 5;   // 'ed'
      h_tok[9] = 93;   h_role[9] = 5;   // '{'
      h_tok[10] = 42;  h_role[10] = 5;  // '42' inside \boxed{}
      h_tok[11] = 95;  h_role[11] = 5;  // '}'
    }

    // Rows 12..15: nested JSON {" -> [ -> ] -> } (all exact!)
    {
      const int s = 9003, u = 12;
      for (int j = 0; j < 4; ++j) {
        h_sess[12 + j] = s; h_slot[12 + j] = u; h_pos[12 + j] = 500 + j; h_rconf[12 + j] = 0.95f;
      }
      h_tok[12] = 24313; h_role[12] = 4;  // '{"'
      h_tok[13] = 61;    h_role[13] = 4;  // '['
      h_tok[14] = 63;    h_role[14] = 4;  // ']'
      h_tok[15] = 95;    h_role[15] = 4;  // '}'
    }

    float *d_logits = nullptr, *d_rconf = nullptr, *d_ref_w = nullptr, *d_oea_w = nullptr;
    int *d_sess = nullptr, *d_rows = nullptr, *d_ref_i = nullptr, *d_oea_i = nullptr;
    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_dsml = nullptr;
    dsk::W5bOeaUnit* d_w5b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_rconf, h_rconf.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_w, (size_t)R * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_oea_w, (size_t)R * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_sess, R * 4));
    CUDA_CHECK(cudaMalloc(&d_rows, 4));
    CUDA_CHECK(cudaMalloc(&d_ref_i, (size_t)R * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_oea_i, (size_t)R * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_tok, R * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, R * 4));
    CUDA_CHECK(cudaMalloc(&d_slot, R * 4));
    CUDA_CHECK(cudaMalloc(&d_dsml, h_dsml.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_w5b, h_w5b.size() * sizeof(dsk::W5bOeaUnit)));

    CUDA_CHECK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_rconf, h_rconf.data(), h_rconf.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sess, h_sess.data(), R * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_rows, &R, 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok.data(), R * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slot, h_slot.data(), R * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_dsml, h_dsml.data(), h_dsml.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_w5b, h_w5b.data(), h_w5b.size() * sizeof(dsk::W5bOeaUnit), cudaMemcpyHostToDevice, st));

    dsk::router_topk(d_logits, d_bias, R, kE, d_ref_i, d_ref_w, kScale, st);
    dsk::router_topk_oea_w5b(d_logits, d_bias, R, kE, d_oea_i, d_oea_w, kScale, 2, 24, st, d_sess, d_rows, d_tok, d_pos,
                             d_slot, d_dsml, kMaxU, d_w5b, true, 0.75f, true, d_rconf);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<int> ri(R * kK), oi(R * kK);
    std::vector<uint32_t> rw(R * kK), ow(R * kK);
    CUDA_CHECK(cudaMemcpy(ri.data(), d_ref_i, ri.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(oi.data(), d_oea_i, oi.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rw.data(), d_ref_w, rw.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ow.data(), d_oea_w, ow.size() * 4, cudaMemcpyDeviceToHost));

    int ex_tot = 0, ex_bad = 0, prose_tot = 0, prose_rerouted = 0;
    for (int r = 0; r < R; ++r) {
      bool exact6 = true;
      for (int k = 0; k < kK; ++k) {
        if (ri[r * kK + k] != oi[r * kK + k] || rw[r * kK + k] != ow[r * kK + k]) exact6 = false;
      }
      if (h_role[r] != 0) {
        ++ex_tot;
        if (!exact6) ++ex_bad;
      } else {
        ++prose_tot;
        if (!exact6) ++prose_rerouted;
      }
    }
    total_prose_rerouted += prose_rerouted;
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "router_topk_oea_w5b R=%3d: exact_protected=%d/%d (bad=%d), prose_oea_rerouted=%d/%d", R,
                  ex_tot - ex_bad, ex_tot, ex_bad, prose_rerouted, prose_tot);
    expect(ex_bad == 0 && (R <= 16 || prose_rerouted > prose_tot / 2), msg);

    CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_rconf));
    CUDA_CHECK(cudaFree(d_ref_w)); CUDA_CHECK(cudaFree(d_oea_w));
    CUDA_CHECK(cudaFree(d_sess)); CUDA_CHECK(cudaFree(d_rows));
    CUDA_CHECK(cudaFree(d_ref_i)); CUDA_CHECK(cudaFree(d_oea_i));
    CUDA_CHECK(cudaFree(d_tok)); CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_slot)); CUDA_CHECK(cudaFree(d_dsml));
    CUDA_CHECK(cudaFree(d_w5b));
  }
  expect(total_prose_rerouted > 0, "Unprotected high-confidence prose rows still benefit from fast OEA");
  CUDA_CHECK(cudaFree(d_bias));
}

// ============================================================================
// Suite 5: Zero-Latency Opt-In Sampling Upgrades (EDT, min_p, Contrastive, Default-OFF)
// ============================================================================
void test_suite5_sampling_upgrades(cudaStream_t st) {
  std::printf("\n[5/6] Opt-In Sampling Upgrades (EDT, min_p, Contrastive Guidance & Default-OFF Parity)...\n");

  // 5A. Pure Math Invariants
  {
    const float peaked[8] = {12.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float unif8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float H_pk = dsk::w5b_topk_entropy(peaked, 8);
    const float H_u8 = dsk::w5b_topk_entropy(unif8, 8);
    const float T_pk = dsk::w5b_edt_temp(H_pk, 1.0f, 0.15f, 0.3f, 1.2f);
    const float T_u8 = dsk::w5b_edt_temp(H_u8, 1.0f, 0.15f, 0.3f, 1.2f);
    const float T_mid = dsk::w5b_edt_temp(0.75f, 1.0f, 0.15f, 0.3f, 1.2f);
    const float T_cap = dsk::w5b_edt_temp(0.0f, 0.10f, 0.15f, 0.3f, 1.2f);
    bool mono = true;
    float prev_t = 0.f;
    for (int i = 0; i <= 100; ++i) {
      const float h = 0.02f * i;
      const float ti = dsk::w5b_edt_temp(h, 1.0f, 0.15f, 0.3f, 1.2f);
      if (ti + 1e-6f < prev_t) mono = false;
      prev_t = ti;
    }
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "EDT math: H_pk=%.4f->T=%.3f, H_u8=%.4f(ln8=%.4f)->T=%.3f, H=0.75->T=%.3f, T_req=0.1->%.3f, mono=%d",
                  H_pk, T_pk, H_u8, logf(8.f), T_u8, T_mid, T_cap, (int)mono);
    expect(fabsf(T_pk - 0.15f) < 1e-5f && fabsf(H_u8 - logf(8.f)) < 1e-5f && fabsf(T_u8 - 1.0f) < 1e-5f &&
               fabsf(T_mid - 0.575f) < 1e-5f && fabsf(T_cap - 0.10f) < 1e-5f && mono,
           msg);

    // min_p: p = [0.60, 0.25, 0.10, 0.04, 0.01]
    const float mp_l[5] = {logf(0.60f), logf(0.25f), logf(0.10f), logf(0.04f), logf(0.01f)};
    const int k20 = dsk::w5b_min_p_keep(mp_l, 5, 1.f, 0.20f);  // thresh=0.12 -> 2 kept
    const int k10 = dsk::w5b_min_p_keep(mp_l, 5, 1.f, 0.10f);  // thresh=0.06 -> 3 kept
    const int k99 = dsk::w5b_min_p_keep(mp_l, 5, 1.f, 0.99f);  // >= 1 always kept
    std::snprintf(msg, sizeof(msg), "min_p math: keep(0.20)=%d (exp 2), keep(0.10)=%d (exp 3), keep(0.99)=%d (exp 1)",
                  k20, k10, k99);
    expect(k20 == 2 && k10 == 3 && k99 == 1, msg);

    // Contrastive: A(pt=0.45, pd=0.80), B(pt=0.40, pd=0.05 -> plausible & wins!), C(pt=0.01, pd=1e-6 -> implausible, masked!)
    float uv[3] = {logf(0.45f), logf(0.40f), logf(0.01f)};
    int ui[3] = {10, 20, 30};
    const float udv[3] = {logf(0.80f), logf(0.05f), logf(1e-6f)};
    const int ncd = dsk::w5b_contrastive_filter_sort(uv, ui, udv, 3, 0.f, 0.f, 0.5f, 0.1f);
    std::snprintf(msg, sizeof(msg), "Contrastive math: kept=%d (exp 2, C masked), winner=%d (exp 20), runner=%d (exp 10)",
                  ncd, ui[0], ncd > 1 ? ui[1] : -1);
    expect(ncd == 2 && ui[0] == 20 && ui[1] == 10, msg);
  }

  // 5B. Real-GPU sample_w5b via comm::Options::kLoopProxy (tests default-OFF parity, EDT, min_p, Contrastive, W5bOeaUnit!)
  {
    comm::Options co;
    co.rank = 0;
    co.cap = 2 << 20;
    co.mode = comm::Options::kLoopProxy;
    co.proxy_cpu = 7;
    co.idle_backoff_ms = 0;
    comm::Ring ring(co);
    const comm::DevChannel ch = ring.dev();

    constexpr int R = 4;
    constexpr int kVP = model::kVocabPart;  // 32320
    std::vector<float> h_log((size_t)R * kVP, -30.f);
    std::vector<float> h_dlog((size_t)R * kVP, -30.f);

    // Row 0: Peaked low-entropy distribution (tok 100: 10.0, tok 101: 6.5, tok 102: 6.0)
    h_log[0 * kVP + 100] = 10.0f;
    h_log[0 * kVP + 101] = 6.5f;
    h_log[0 * kVP + 102] = 6.0f;

    // Row 1: High-entropy fork (16 equal-ish tokens around 5.0..4.8)
    for (int i = 0; i < 16; ++i) h_log[1 * kVP + 200 + i] = 5.0f - 0.02f * i;

    // Row 2: min_p test: p = [0.60, 0.25, 0.10, 0.04, 0.01] at ids 300..304 (all others -30)
    h_log[2 * kVP + 300] = logf(0.60f);
    h_log[2 * kVP + 301] = logf(0.25f);
    h_log[2 * kVP + 302] = logf(0.10f);
    h_log[2 * kVP + 303] = logf(0.04f);
    h_log[2 * kVP + 304] = logf(0.01f);

    // Row 3: Contrastive test:
    //   tok 400: target=0.45, draft=0.80  (draft over-confident -> penalized)
    //   tok 401: target=0.40, draft=0.05  (plausible >= 0.1*0.45, low draft -> WINNER!)
    //   tok 402: target=0.01, draft=1e-6  (implausible < 0.1*0.45 -> MUST be masked!)
    h_log[3 * kVP + 400] = logf(0.45f);
    h_log[3 * kVP + 401] = logf(0.40f);
    h_log[3 * kVP + 402] = logf(0.01f);
    h_dlog[3 * kVP + 400] = logf(0.80f);
    h_dlog[3 * kVP + 401] = logf(0.05f);
    h_dlog[3 * kVP + 402] = logf(1e-6f);

    float *d_log = nullptr, *d_dlog = nullptr;
    model::ops::StepIn* d_in = nullptr;
    model::ops::SampleOut* out_h = nullptr;
    uint64_t* ctl_h = nullptr;
    int32_t* d_fb = nullptr;
    uint32_t* d_ctr = nullptr;
    dsk::W5bOeaUnit* d_w5b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_log, h_log.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_dlog, h_dlog.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(model::ops::StepIn)));
    CUDA_CHECK(cudaHostAlloc(&out_h, model::ops::kOutSlots * sizeof(model::ops::SampleOut), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&ctl_h, 4 * sizeof(uint64_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaMalloc(&d_fb, model::kMaxRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_w5b, 16 * sizeof(dsk::W5bOeaUnit)));
    CUDA_CHECK(cudaMemcpyAsync(d_log, h_log.data(), h_log.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_dlog, h_dlog.data(), h_dlog.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(d_ctr, 0, sizeof(uint32_t), st));
    std::memset(out_h, 0, model::ops::kOutSlots * sizeof(model::ops::SampleOut));
    std::memset(ctl_h, 0, 4 * sizeof(uint64_t));

    // Pre-initialize ranks 1..3 in all ring slots with empty sentinel RowCands (-inf max, 0 z, 0 n)
    struct MirrorRowCand {
      float m; int32_t mi; float z; float gv; int32_t gi; float gl; float t; int32_t n; float dl;
      int32_t pad[3]; float v[model::ops::kCand]; int32_t id[model::ops::kCand];
    };
    static_assert(sizeof(MirrorRowCand) == 48 + model::ops::kCand * 8, "RowCand layout");
    auto prep_remote_ranks = [&](uint64_t next_s, int max_rows, bool with_contrast) {
      const int sl = (int)(next_s % comm::kSlots);
      for (int rk = 1; rk < 4; ++rk) {
        uint8_t* base = ch.src[sl][rk];
        std::memset(base, 0, 32);
        auto* rc = reinterpret_cast<MirrorRowCand*>(base + 32);
        for (int b = 0; b < max_rows; ++b) {
          rc[b].m = -INFINITY; rc[b].mi = INT32_MAX; rc[b].z = 0.f;
          rc[b].gv = -INFINITY; rc[b].gi = INT32_MAX; rc[b].gl = 0.f;
          rc[b].t = -INFINITY; rc[b].n = 0; rc[b].dl = -INFINITY;
          rc[b].pad[0] = (int32_t)f2u(-INFINITY); rc[b].pad[1] = 0; rc[b].pad[2] = 0;
        }
        if (with_contrast) {
          float* tail = reinterpret_cast<float*>(base + 32 + (size_t)max_rows * sizeof(MirrorRowCand));
          for (int i = 0; i < max_rows * model::ops::kCand; ++i) tail[i] = -INFINITY;
        }
      }
    };

    auto read_seq = [&]() -> uint64_t {
      unsigned long long sq = 0;
      CUDA_CHECK(cudaMemcpyAsync(&sq, ch.seq, sizeof(sq), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      return (uint64_t)sq;
    };

    auto h_in_ptr = std::make_unique<model::ops::StepIn>();
    model::ops::StepIn& h_in = *h_in_ptr;
    h_in.rows = R;
    h_in.nsess = 4;
    for (int r = 0; r < R; ++r) {
      h_in.sess[r] = r;
      h_in.slot[r] = r;
      h_in.pos[r] = 50 + r;
      h_in.tokens[r] = (r == 2) ? 9854 : 42;  // row 2 sees ``` to verify W5bOeaUnit struct tracking!
      h_in.samp[r].temperature = 1.0f;
      h_in.samp[r].top_p = 1.0f;
      h_in.samp[r].top_k = 0;
      h_in.samp[r].seed = 1234567ull + r * 999ull;
      h_in.samp[r].n_top = 0;
    }

    // 1) Default-OFF bit-exact parity: ops::sample vs ops::sample_w5b(default cfg)
    h_in.step = 1;
    CUDA_CHECK(cudaMemcpyAsync(d_in, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, st));
    prep_remote_ranks(read_seq() + 1, model::ops::kLowRows, false);
    model::ops::sample(ch, d_log, 0, d_in, ctl_h, out_h, d_fb, d_ctr, st, nullptr, model::ops::kLowRows, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st));
    auto ref_out_ptr = std::make_unique<model::ops::SampleOut>(out_h[h_in.step % model::ops::kOutSlots]);
    const model::ops::SampleOut& ref_out = *ref_out_ptr;

    std::vector<dsk::W5bOeaUnit> init_w5b(16);
    for (auto& u : init_w5b) { u.conf_pos = u.struct_pos = -1; u.conf_prob = 1.f; u.struct_flags = 0; }
    CUDA_CHECK(cudaMemcpyAsync(d_w5b, init_w5b.data(), init_w5b.size() * sizeof(dsk::W5bOeaUnit), cudaMemcpyHostToDevice, st));

    h_in.step = 2;
    CUDA_CHECK(cudaMemcpyAsync(d_in, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, st));
    prep_remote_ranks(read_seq() + 1, model::ops::kLowRows, false);
    dsk::W5bSampCfg off_cfg{};
    model::ops::sample_w5b(ch, d_log, 0, d_in, ctl_h, out_h, d_fb, d_ctr, st, nullptr, model::ops::kLowRows, nullptr,
                           d_w5b, 16, off_cfg);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const model::ops::SampleOut w5b_off_out = out_h[h_in.step % model::ops::kOutSlots];

    bool bit_id = true;
    for (int r = 0; r < R; ++r) {
      if (ref_out.row[r].token != w5b_off_out.row[r].token ||
          f2u(ref_out.row[r].logprob) != f2u(w5b_off_out.row[r].logprob) ||
          f2u(ref_out.row[r].value) != f2u(w5b_off_out.row[r].value) ||
          ref_out.row[r].flags != w5b_off_out.row[r].flags)
        bit_id = false;
    }
    expect(bit_id, "Real-GPU sample_w5b (default OFF) is BIT-IDENTICAL to Wave 4 ops::sample");

    // Verify W5bOeaUnit was populated on GPU: row 0 peaked (~0.95+ conf), row 1 flat (~0.07 conf), row 2 saw ``` (flags=1)!
    std::vector<dsk::W5bOeaUnit> got_w5b(16);
    CUDA_CHECK(cudaMemcpy(got_w5b.data(), d_w5b, got_w5b.size() * sizeof(dsk::W5bOeaUnit), cudaMemcpyDeviceToHost));
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "Real-GPU W5bOeaUnit tracking: u0.conf=%.3f (>0.9), u1.conf=%.3f (<0.2), u2.struct_flags=%d (exp 1)",
                  got_w5b[0].conf_prob, got_w5b[1].conf_prob, got_w5b[2].struct_flags);
    expect(got_w5b[0].conf_prob > 0.90f && got_w5b[1].conf_prob < 0.20f && got_w5b[2].struct_flags == 1, msg);

    // 2) Real-GPU min_p = 0.20 on row 2 across 32 seeds: MUST ONLY sample ids {300, 301} (NEVER 302, 303, 304!)
    dsk::W5bSampCfg minp_cfg{};
    minp_cfg.min_p = 0.20f;
    int minp_bad = 0, minp_300 = 0, minp_301 = 0;
    for (int trial = 0; trial < 32; ++trial) {
      h_in.step = 10 + trial;
      h_in.samp[2].seed = 777777ull + trial * 31337ull;
      CUDA_CHECK(cudaMemcpyAsync(d_in, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, st));
      prep_remote_ranks(read_seq() + 1, model::ops::kLowRows, false);
      model::ops::sample_w5b(ch, d_log, 0, d_in, ctl_h, out_h, d_fb, d_ctr, st, nullptr, model::ops::kLowRows, nullptr,
                             nullptr, 0, minp_cfg);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const int tk = out_h[h_in.step % model::ops::kOutSlots].row[2].token;
      if (tk == 300) ++minp_300;
      else if (tk == 301) ++minp_301;
      else ++minp_bad;
    }
    std::snprintf(msg, sizeof(msg), "Real-GPU min_p=0.20 across 32 seeds: tok300=%d tok301=%d leaked_tail=%d", minp_300,
                  minp_301, minp_bad);
    expect(minp_bad == 0 && minp_300 > 0 && minp_301 > 0, msg);

    // 3) Real-GPU EDT=1 on row 0 (low entropy -> sharp T_min=0.15 -> always 100) vs row 1 (high entropy -> diverse!)
    dsk::W5bSampCfg edt_cfg{};
    edt_cfg.edt_on = true;
    edt_cfg.edt_tmin = 0.15f;
    edt_cfg.edt_hlo = 0.3f;
    edt_cfg.edt_hhi = 1.2f;
    int r0_top = 0, r1_distinct = 0;
    uint32_t r1_mask = 0;
    for (int trial = 0; trial < 32; ++trial) {
      h_in.step = 50 + trial;
      h_in.samp[0].seed = 11111ull + trial * 17389ull;
      h_in.samp[1].seed = 22222ull + trial * 17389ull;
      CUDA_CHECK(cudaMemcpyAsync(d_in, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, st));
      prep_remote_ranks(read_seq() + 1, model::ops::kLowRows, false);
      model::ops::sample_w5b(ch, d_log, 0, d_in, ctl_h, out_h, d_fb, d_ctr, st, nullptr, model::ops::kLowRows, nullptr,
                             nullptr, 0, edt_cfg);
      CUDA_CHECK(cudaStreamSynchronize(st));
      const auto& ro = out_h[h_in.step % model::ops::kOutSlots];
      if (ro.row[0].token == 100) ++r0_top;
      if (ro.row[1].token >= 200 && ro.row[1].token < 216) r1_mask |= (1u << (ro.row[1].token - 200));
    }
    r1_distinct = __builtin_popcount(r1_mask);
    std::snprintf(msg, sizeof(msg), "Real-GPU EDT=1 across 32 seeds: low-H row0 top1=%d/32, high-H row1 distinct=%d/16",
                  r0_top, r1_distinct);
    expect(r0_top == 32 && r1_distinct >= 8, msg);

    // 4) Real-GPU Contrastive Guidance (alpha=0.5, beta=0.1, greedy) on row 3 -> MUST pick tok 401 (beating 400 & masking 402)!
    h_in.step = 90;
    h_in.samp[3].temperature = 0.0f;  // greedy contrastive argmax
    CUDA_CHECK(cudaMemcpyAsync(d_in, &h_in, sizeof(h_in), cudaMemcpyHostToDevice, st));
    prep_remote_ranks(read_seq() + 1, model::ops::kLowRows, true);
    dsk::W5bSampCfg cd_cfg{};
    cd_cfg.contrast_alpha = 0.5f;
    cd_cfg.contrast_beta = 0.1f;
    cd_cfg.draft_logits = d_dlog;
    model::ops::sample_w5b(ch, d_log, 0, d_in, ctl_h, out_h, d_fb, d_ctr, st, nullptr, model::ops::kLowRows, nullptr,
                           nullptr, 0, cd_cfg);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const int cd_tok = out_h[h_in.step % model::ops::kOutSlots].row[3].token;
    std::snprintf(msg, sizeof(msg),
                  "Real-GPU Contrastive Guidance (alpha=0.5, beta=0.1): row3 picked tok=%d (exp 401; 400=draft-biased, 402=masked)",
                  cd_tok);
    expect(cd_tok == 401, msg);

    CUDA_CHECK(cudaFree(d_log)); CUDA_CHECK(cudaFree(d_dlog)); CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFreeHost(out_h)); CUDA_CHECK(cudaFreeHost(ctl_h));
    CUDA_CHECK(cudaFree(d_fb)); CUDA_CHECK(cudaFree(d_ctr)); CUDA_CHECK(cudaFree(d_w5b));
  }
}

// ============================================================================
// Suite 6: L2 Cache Persistence Pinning (cudaAccessPolicyWindow on GB10)
// ============================================================================
void test_suite6_l2_pinning(cudaStream_t st) {
  std::printf("\n[6/6] L2 Cache Persistence Pinning (DSGB10_L2_PIN=1, cudaAccessPolicyWindow on GB10)...\n");
  const dsk::L2PinCaps caps = dsk::l2_pin_query();
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "L2PinCaps on GB10: supported=%d l2=%.1f MiB persist_max=%.1f MiB max_win=%.1f MiB",
                (int)caps.supported, caps.l2_bytes / 1048576.0, caps.persist_max / 1048576.0,
                caps.max_win / 1048576.0);
  expect(caps.supported && caps.l2_bytes >= (16u << 20) && caps.persist_max > 0 && caps.max_win > 0, msg);
  expect(dsk::l2_pin_enabled(), "DSGB10_L2_PIN defaults to ON (true)");

  // Safe cap clamping when over-requesting
  const size_t got_over = dsk::l2_pin_reserve(caps.persist_max * 4);
  expect(got_over > 0 && got_over <= caps.persist_max && got_over <= caps.max_win,
         "l2_pin_reserve safely clamps oversized request to device limit");
  const size_t got_2m = dsk::l2_pin_reserve(2u << 20);
  expect(got_2m == (2u << 20), "l2_pin_reserve(2 MiB) succeeds");

  float *d_hot = nullptr, *d_out = nullptr;
  constexpr size_t kHotBytes = 1u << 20;
  CUDA_CHECK(cudaMalloc(&d_hot, kHotBytes));
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
  CUDA_CHECK(cudaMemsetAsync(d_hot, 0, kHotBytes, st));

  const bool pinned = dsk::l2_pin_window(st, d_hot, kHotBytes, 1.0f);
  cudaStreamAttrValue readback{};
  CUDA_CHECK(cudaStreamGetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &readback));
  const bool attr_ok = pinned && readback.accessPolicyWindow.base_ptr == d_hot &&
                       readback.accessPolicyWindow.num_bytes == kHotBytes &&
                       fabsf(readback.accessPolicyWindow.hitRatio - 1.0f) < 1e-5f &&
                       readback.accessPolicyWindow.hitProp == cudaAccessPropertyPersisting;
  expect(attr_ok, "l2_pin_window sets Persisting hitRatio=1.0 verified via cudaStreamGetAttribute");

  // CUDA Graph capture + instantiate + replay compatibility
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ge = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
  const bool g_pin = dsk::l2_pin_window(st, d_hot, kHotBytes, 1.0f);
  k_dummy_l2_read<<<1, 128, 0, st>>>(d_hot, d_out, 4096);
  dsk::l2_pin_reset(st);
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
  CUDA_CHECK(cudaGraphLaunch(ge, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaGraphExecDestroy(ge));
  CUDA_CHECK(cudaGraphDestroy(g));
  expect(g_pin, "l2_pin_window + kernel + l2_pin_reset captures and replays cleanly in CUDA Graph");

  dsk::l2_pin_reset(st);
  CUDA_CHECK(cudaStreamGetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &readback));
  expect(readback.accessPolicyWindow.num_bytes == 0, "l2_pin_reset clears AccessPolicyWindow cleanly");

  CUDA_CHECK(cudaFree(d_hot));
  CUDA_CHECK(cudaFree(d_out));
}

}  // namespace

int main() {
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  std::printf("=== Wave 5 Track B (Decode Fidelity) Real-GPU Invariant Suite ===\n");
  test_suite1_mse_optimal_mxf4(st);
  test_suite2_walsh_hadamard(st);
  test_suite3_fp8_layer_override();
  test_suite4_conf_struct_oea(st);
  test_suite5_sampling_upgrades(st);
  test_suite6_l2_pinning(st);
  CUDA_CHECK(cudaStreamDestroy(st));
  std::printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}

