// Wave 5 Phase F standalone real-GPU invariant & fidelity test suite:
//   1. Bit-exact lossless fp8x decode paths (gemv_fp8x_f32 + gemv_fp8x_bf16 + gemv_fp8x_multi_bf16 +
//      gemv_fp8x_norm_bf16) across in-model shapes (gate_8, cert.h8, wqb+ix_wqb, wob, wqa+wkv, sh_w1/w2):
//      0 bit diffs + compression ratio + incompressible fallback guard.
//   2. Mathematically exact RMSNorm-folded AWQ identity: RMSNorm(x) * W == RMSNorm_folded(x) * (alpha * W)
//      (both unrotated and H_32-rotated, including BF16 gamma compensation & zero-gamma edge cases).
//   3. Activation-weighted Hessian {e0, e0-1, e0-2} + RMSNorm-folded AWQ + H_32 on heavy-tailed outlier
//      channels: 3-5x+ lower activation-weighted GEMV error where naive unweighted e0-2 clips & explodes,
//      plus direct verification of outlier protection vs dead-channel precision gain.
//   4. W5AWQ1 GPU collectors (awq_accum_rmsnorm_bf16, awq_accum_mxfp8, max_n cap) + binary save/load
//      round-trip + rank-local wob guard + corruption rejection.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w5b_fidelity.cuh"
#include "kernels/w5f_awq_fp8x.cuh"
#include "model/config.h"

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

uint16_t bf2u(__nv_bfloat16 b) {
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

float host_e4m3_to_f32(uint8_t b) {
  __nv_fp8_e4m3 v;
  std::memcpy(&v, &b, 1);
  return float(v);
}

uint8_t host_f32_to_e4m3(float x) {
  __nv_fp8_e4m3 v(x);
  uint8_t b;
  std::memcpy(&b, &v, 1);
  return b;
}

float host_ue8m0_to_f32(uint8_t e) {
  const uint32_t bits = (uint32_t)e << 23;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// Quantize row-major float W[N][K] -> natural FP8 [N][K] + S8 [(N+31)/32][K/32] (32x32 block scale)
// and upload L1-tiled W8 + S8 to device. Also returns exact FP32 dequantized matrix W_dq[N][K].
void make_fp8_l1_weights(const std::vector<float>& W_src, int N, int K, uint8_t** d_W8_l1, uint8_t** d_S8,
                         std::vector<float>* W_dq_out = nullptr) {
  const int NB = (N + 31) / 32;
  const int KB = K / 32;
  std::vector<uint8_t> h_W_nat((size_t)N * K);
  std::vector<uint8_t> h_S8((size_t)NB * KB);
  if (W_dq_out) W_dq_out->assign((size_t)N * K, 0.f);

  for (int nb = 0; nb < NB; ++nb) {
    for (int kb = 0; kb < KB; ++kb) {
      float amax = 0.f;
      for (int r = nb * 32; r < std::min(N, (nb + 1) * 32); ++r)
        for (int c = kb * 32; c < (kb + 1) * 32; ++c) amax = fmaxf(amax, fabsf(W_src[(size_t)r * K + c]));
      uint8_t e = 127;
      if (amax > 0.f) {
        const float sr = fmaxf(amax, 1e-30f) / 448.0f;
        uint32_t fb = f2u(sr);
        uint32_t ex = ((fb >> 23) & 0xFFu) + ((fb & 0x7FFFFFu) != 0);
        e = (uint8_t)(ex < 1u ? 1u : (ex > 253u ? 253u : ex));
      }
      h_S8[(size_t)nb * KB + kb] = e;
      const float sc = host_ue8m0_to_f32(e);
      const float inv = 1.0f / sc;
      for (int r = nb * 32; r < std::min(N, (nb + 1) * 32); ++r) {
        for (int c = kb * 32; c < (kb + 1) * 32; ++c) {
          const uint8_t q = host_f32_to_e4m3(W_src[(size_t)r * K + c] * inv);
          h_W_nat[(size_t)r * K + c] = q;
          if (W_dq_out) (*W_dq_out)[(size_t)r * K + c] = host_e4m3_to_f32(q) * sc;
        }
      }
    }
  }

  uint8_t* d_nat = nullptr;
  CUDA_CHECK(cudaMalloc(&d_nat, h_W_nat.size()));
  CUDA_CHECK(cudaMalloc(d_W8_l1, h_W_nat.size()));
  CUDA_CHECK(cudaMalloc(d_S8, h_S8.size()));
  CUDA_CHECK(cudaMemcpy(d_nat, h_W_nat.data(), h_W_nat.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(*d_S8, h_S8.data(), h_S8.size(), cudaMemcpyHostToDevice));
  dsk::tile_fp8(d_nat, *d_W8_l1, N, K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_nat));
}

// =================================================================================================
// TEST 1: Bit-exact lossless fp8x in-model decode paths (0 bit diffs + compression ratio + guard)
// =================================================================================================
void test_1_fp8x_decode_paths() {
  std::printf("\n=== [Test 1] Lossless fp8x In-Model Decode Paths (0 Bit Diffs + Compression Ratio) ===\n");
  uint32_t rng = 0x5F1001u;

  // 1A: gemv_fp8x_f32 vs gemv_fp8w_f32 on gate_8 (384x5120, cgate={1,1,8}) and cert.h8-like (512x5120, {2,1,8})
  {
    struct Case {
      const char* name;
      int N, K;
      dsk::GemvCfg cfg;
    } cases[] = {
        {"gate_8 (384x5120)", model::kExperts, model::kDim, dsk::GemvCfg{1, 1, 8, true, true}},
        {"cert.h8 slice (512x5120)", 512, model::kDim, dsk::GemvCfg{2, 1, 8, true, true}},
    };
    for (const auto& tc : cases) {
      std::vector<float> h_W((size_t)tc.N * tc.K);
      for (float& v : h_W) v = 0.08f * rand_norm(rng);
      uint8_t *d_W8 = nullptr, *d_S8 = nullptr;
      make_fp8_l1_weights(h_W, tc.N, tc.K, &d_W8, &d_S8);

      size_t coded_bytes = 0;
      int raw_tiles = 0;
      uint8_t* d_X = dsk::fp8x_encode(d_W8, tc.N, tc.K, &coded_bytes, &raw_tiles, 0);
      const uint64_t bad = dsk::fp8x_check(d_X, d_W8, tc.N, tc.K, 0);
      const size_t raw_bytes = (size_t)tc.N * tc.K;
      const double ratio = (double)raw_bytes / (double)coded_bytes;
      const double saved = 100.0 * (double)(raw_bytes - coded_bytes) / (double)raw_bytes;

      int max_M = 16;
      std::vector<__nv_bfloat16> h_x((size_t)max_M * tc.K);
      for (auto& v : h_x) v = __float2bfloat16_rn(0.5f * rand_norm(rng));
      __nv_bfloat16* d_x = nullptr;
      float *d_yref = nullptr, *d_yfp8x = nullptr;
      CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMalloc(&d_yref, (size_t)max_M * tc.N * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_yfp8x, (size_t)max_M * tc.N * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

      uint64_t bit_diffs = 0;
      for (int M : {1, 4, 8, 12, 16}) {
        dsk::gemv_fp8w_f32(d_x, M, d_W8, d_S8, tc.N, tc.K, d_yref, tc.cfg, 0);
        dsk::gemv_fp8x_f32(d_x, M, d_X, d_S8, tc.N, tc.K, d_yfp8x, tc.cfg, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hr((size_t)M * tc.N), hx((size_t)M * tc.N);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_yref, hr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hx.data(), d_yfp8x, hx.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hr.size(); ++i)
          if (f2u(hr[i]) != f2u(hx[i])) ++bit_diffs;
      }

      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "1A %s: fp8x_check bad=%llu, gemv_fp8x_f32 bit_diffs=%llu (M=1..16), %.2fx (%.1f%% saved, raw=%d)",
                    tc.name, (unsigned long long)bad, (unsigned long long)bit_diffs, ratio, saved, raw_tiles);
      expect(bad == 0 && bit_diffs == 0 && coded_bytes < raw_bytes, msg);

      CUDA_CHECK(cudaFree(d_x));
      CUDA_CHECK(cudaFree(d_yref));
      CUDA_CHECK(cudaFree(d_yfp8x));
      CUDA_CHECK(cudaFree(d_X));
      CUDA_CHECK(cudaFree(d_W8));
      CUDA_CHECK(cudaFree(d_S8));
    }
  }

  // 1B: gemv_fp8x_bf16 vs gemv_fp8 (tiled=true, matching model.cu c8/c8k) on wob, sh_w1, sh_w2
  {
    struct Case {
      const char* name;
      int N, K;
      dsk::GemvCfg cfg;
    } cases[] = {
        {"wob slice (512x2048)", 512, model::kOPart, dsk::GemvCfg{1, 1, 16, true, true}},
        {"sh_w1 (576x5120)", model::kInterPart, model::kDim, dsk::GemvCfg{1, 1, 16, true, true}},
        {"sh_w2 slice (512x576)", 512, model::kInterPart, dsk::GemvCfg{1, 1, 8, true, true}},
    };
    for (const auto& tc : cases) {
      std::vector<float> h_W((size_t)tc.N * tc.K);
      for (float& v : h_W) v = 0.08f * rand_norm(rng);
      uint8_t *d_W8 = nullptr, *d_S8 = nullptr;
      make_fp8_l1_weights(h_W, tc.N, tc.K, &d_W8, &d_S8);

      size_t coded_bytes = 0;
      int raw_tiles = 0;
      uint8_t* d_X = dsk::fp8x_encode(d_W8, tc.N, tc.K, &coded_bytes, &raw_tiles, 0);
      const uint64_t bad = dsk::fp8x_check(d_X, d_W8, tc.N, tc.K, 0);
      const size_t raw_bytes = (size_t)tc.N * tc.K;
      const double saved = 100.0 * (double)(raw_bytes - coded_bytes) / (double)raw_bytes;

      constexpr int max_M = 16;
      std::vector<__nv_bfloat16> h_x((size_t)max_M * tc.K);
      for (auto& v : h_x) v = __float2bfloat16_rn(0.5f * rand_norm(rng));
      __nv_bfloat16 *d_x = nullptr, *d_yref = nullptr, *d_yfx = nullptr;
      uint8_t *d_xq = nullptr, *d_xs = nullptr;
      CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
      CUDA_CHECK(cudaMalloc(&d_xq, (size_t)max_M * tc.K));
      CUDA_CHECK(cudaMalloc(&d_xs, (size_t)max_M * (tc.K / 32)));
      CUDA_CHECK(cudaMalloc(&d_yref, (size_t)max_M * tc.N * 2));
      CUDA_CHECK(cudaMalloc(&d_yfx, (size_t)max_M * tc.N * 2));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
      dsk::act_quant(d_x, max_M, tc.K, d_xq, d_xs, 0);

      uint64_t bit_diffs = 0;
      for (int M : {1, 8, 12, 16}) {
        dsk::gemv_fp8(d_xq, d_xs, M, d_W8, d_S8, tc.N, tc.K, d_yref, tc.cfg, 0);
        dsk::gemv_fp8x_bf16(d_xq, d_xs, M, d_X, d_S8, tc.N, tc.K, d_yfx, tc.cfg, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hr((size_t)M * tc.N), hx((size_t)M * tc.N);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_yref, hr.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hx.data(), d_yfx, hx.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hr.size(); ++i)
          if (bf2u(hr[i]) != bf2u(hx[i])) ++bit_diffs;
      }

      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "1B %s: fp8x_check bad=%llu, gemv_fp8x_bf16 bit_diffs=%llu (M=1,8,12,16), %.1f%% saved", tc.name,
                    (unsigned long long)bad, (unsigned long long)bit_diffs, saved);
      expect(bad == 0 && bit_diffs == 0 && coded_bytes < raw_bytes, msg);

      CUDA_CHECK(cudaFree(d_x));
      CUDA_CHECK(cudaFree(d_xq));
      CUDA_CHECK(cudaFree(d_xs));
      CUDA_CHECK(cudaFree(d_yref));
      CUDA_CHECK(cudaFree(d_yfx));
      CUDA_CHECK(cudaFree(d_X));
      CUDA_CHECK(cudaFree(d_W8));
      CUDA_CHECK(cudaFree(d_S8));
    }
  }

  // 1C: Fused 2-segment normed paths (tiled=true): wqa+wkv (320+128 x 5120) and wqb+ix_wqb (512+256 x 1280)
  {
    struct SegCase {
      const char* name;
      int N0, N1, K;
      bool write_y;
    } scases[] = {
        {"wqa+wkv fused norm (320+128 x 5120)", model::kQaPart, model::kKvPart, model::kDim, true},
        {"wqb+ix_wqb fused norm (512+256 x 1280)", 512, 256, model::kQLora, false},
    };
    const dsk::GemvCfg c8k{1, 1, 8, true, true};
    for (const auto& sc : scases) {
      std::vector<float> h_W0((size_t)sc.N0 * sc.K), h_W1((size_t)sc.N1 * sc.K);
      for (float& v : h_W0) v = 0.08f * rand_norm(rng);
      for (float& v : h_W1) v = 0.08f * rand_norm(rng);
      uint8_t *d_W0 = nullptr, *d_S0 = nullptr, *d_W1 = nullptr, *d_S1 = nullptr;
      make_fp8_l1_weights(h_W0, sc.N0, sc.K, &d_W0, &d_S0);
      make_fp8_l1_weights(h_W1, sc.N1, sc.K, &d_W1, &d_S1);
      size_t cb0 = 0, cb1 = 0;
      uint8_t* d_X0 = dsk::fp8x_encode(d_W0, sc.N0, sc.K, &cb0, nullptr, 0);
      uint8_t* d_X1 = dsk::fp8x_encode(d_W1, sc.N1, sc.K, &cb1, nullptr, 0);
      const uint64_t bad = dsk::fp8x_check(d_X0, d_W0, sc.N0, sc.K, 0) + dsk::fp8x_check(d_X1, d_W1, sc.N1, sc.K, 0);

      constexpr int max_M = 16;
      std::vector<__nv_bfloat16> h_x((size_t)max_M * sc.K), h_nw(sc.K);
      for (auto& v : h_x) v = __float2bfloat16_rn(0.7f * rand_norm(rng));
      for (auto& v : h_nw) v = __float2bfloat16_rn(0.5f + 1.5f * rand_u(rng));

      __nv_bfloat16 *d_x = nullptr, *d_nw = nullptr;
      __nv_bfloat16 *d_r0 = nullptr, *d_r1 = nullptr, *d_x0 = nullptr, *d_x1 = nullptr;
      __nv_bfloat16 *d_yr = nullptr, *d_yx = nullptr;
      CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
      CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * 2));
      CUDA_CHECK(cudaMalloc(&d_r0, (size_t)max_M * sc.N0 * 2));
      CUDA_CHECK(cudaMalloc(&d_r1, (size_t)max_M * sc.N1 * 2));
      CUDA_CHECK(cudaMalloc(&d_x0, (size_t)max_M * sc.N0 * 2));
      CUDA_CHECK(cudaMalloc(&d_x1, (size_t)max_M * sc.N1 * 2));
      CUDA_CHECK(cudaMalloc(&d_yr, (size_t)max_M * sc.K * 2));
      CUDA_CHECK(cudaMalloc(&d_yx, (size_t)max_M * sc.K * 2));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));

      uint64_t diffs = 0;
      for (int M : {1, 8, 12, 16}) {
        const dsk::Fp8Seg seg_r[2] = {{d_W0, d_S0, d_r0, sc.N0}, {d_W1, d_S1, d_r1, sc.N1}};
        const dsk::Fp8xSeg seg_x[2] = {{d_X0, d_S0, d_x0, sc.N0}, {d_X1, d_S1, d_x1, sc.N1}};
        dsk::gemv_fp8_norm(d_x, d_nw, model::kNormEps, M, seg_r, 2, sc.K, c8k, 0, sc.write_y ? d_yr : nullptr);
        dsk::gemv_fp8x_norm_bf16(d_x, d_nw, model::kNormEps, M, seg_x, 2, sc.K, c8k, 0, sc.write_y ? d_yx : nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        auto cmp = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
          std::vector<__nv_bfloat16> ha(n), hb(n);
          CUDA_CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < n; ++i)
            if (bf2u(ha[i]) != bf2u(hb[i])) ++diffs;
        };
        cmp(d_r0, d_x0, (size_t)M * sc.N0);
        cmp(d_r1, d_x1, (size_t)M * sc.N1);
        if (sc.write_y) cmp(d_yr, d_yx, (size_t)M * sc.K);
      }

      char msg[256];
      std::snprintf(msg, sizeof(msg), "1C %s: fp8x_check bad=%llu, gemv_fp8x_norm_bf16 bit_diffs=%llu (M=1..16)",
                    sc.name, (unsigned long long)bad, (unsigned long long)diffs);
      expect(bad == 0 && diffs == 0 && (cb0 + cb1) < (size_t)(sc.N0 + sc.N1) * sc.K, msg);

      CUDA_CHECK(cudaFree(d_x));
      CUDA_CHECK(cudaFree(d_nw));
      CUDA_CHECK(cudaFree(d_r0));
      CUDA_CHECK(cudaFree(d_r1));
      CUDA_CHECK(cudaFree(d_x0));
      CUDA_CHECK(cudaFree(d_x1));
      CUDA_CHECK(cudaFree(d_yr));
      CUDA_CHECK(cudaFree(d_yx));
      CUDA_CHECK(cudaFree(d_X0));
      CUDA_CHECK(cudaFree(d_X1));
      CUDA_CHECK(cudaFree(d_W0));
      CUDA_CHECK(cudaFree(d_S0));
      CUDA_CHECK(cudaFree(d_W1));
      CUDA_CHECK(cudaFree(d_S1));
    }
  }

  // 1D: Incompressible uniform-random byte matrix guard (coded_bytes >= raw_bytes -> rejected cleanly, 0 bit errors)
  {
    constexpr int N = 64, K = 512;
    std::vector<uint8_t> h_rand((size_t)N * K);
    for (uint8_t& b : h_rand) b = (uint8_t)(xs32(rng) & 0xFFu);
    uint8_t* d_W = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, h_rand.size()));
    CUDA_CHECK(cudaMemcpy(d_W, h_rand.data(), h_rand.size(), cudaMemcpyHostToDevice));
    size_t coded_bytes = 0;
    int raw_tiles = 0;
    uint8_t* d_X = dsk::fp8x_encode(d_W, N, K, &coded_bytes, &raw_tiles, 0);
    const uint64_t bad = dsk::fp8x_check(d_X, d_W, N, K, 0);
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "1D Incompressible guard: bad=%llu, coded=%zu >= raw=%zu (raw_tiles=%d -> would skip & free)",
                  (unsigned long long)bad, coded_bytes, h_rand.size(), raw_tiles);
    expect(bad == 0 && coded_bytes >= h_rand.size() && raw_tiles > 0, msg);
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
  }
}

// =================================================================================================
// TEST 2: Exact FP32 Identity: RMSNorm(x) * W == RMSNorm_folded(x) * (alpha * W) (+ H_32)
// =================================================================================================
void test_2_rmsnorm_fold_identity() {
  std::printf("\n=== [Test 2] Mathematically Exact RMSNorm-Folded AWQ Identity ===\n");
  uint32_t rng = 0x5F2002u;
  constexpr int M = 8, N = 256, K = model::kQLora;  // 1280

  std::vector<__nv_bfloat16> h_gamma(K), h_gamma_awq(K);
  std::vector<float> h_s(K), h_alpha_eff(K), h_hess_eff(K);
  for (int j = 0; j < K; ++j) {
    h_gamma[j] = (j == 17) ? __float2bfloat16_rn(0.f) : __float2bfloat16_rn(0.25f + 3.0f * rand_u(rng));
    if (j % 32 == 0) h_s[j] = 25.0f + 15.0f * rand_u(rng);  // huge outlier channel
    else if (j % 32 == 31) h_s[j] = 0.05f;                  // dead channel
    else h_s[j] = 0.5f + 0.5f * rand_u(rng);
  }
  dsk::fold_rmsnorm_awq_host(h_gamma.data(), h_s.data(), K, 0.5f, h_gamma_awq.data(), h_alpha_eff.data(),
                             h_hess_eff.data());

  // 2A: Verify exact per-channel identity float(gamma_awq[j]) * alpha_eff[j] == float(gamma[j])
  float max_chan_err = 0.f;
  int clamped_hi = 0, clamped_lo = 0;
  for (int j = 0; j < K; ++j) {
    const float g0 = __bfloat162float(h_gamma[j]);
    const float gf = __bfloat162float(h_gamma_awq[j]);
    const float err = fabsf(gf * h_alpha_eff[j] - g0);
    max_chan_err = fmaxf(max_chan_err, err);
    if (h_alpha_eff[j] > 3.5f) ++clamped_hi;
    if (h_alpha_eff[j] < 0.35f) ++clamped_lo;
  }
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "2A BF16-compensated channel fold identity: max|gamma_awq*alpha_eff - gamma|=%.2e (hi=%d, lo=%d)",
                max_chan_err, clamped_hi, clamped_lo);
  expect(max_chan_err < 1e-6f && clamped_hi > 0 && clamped_lo > 0 && __bfloat162float(h_gamma_awq[17]) == 0.f &&
             h_alpha_eff[17] == 1.0f,
         msg);

  // 2B: Verify exact FP32 GEMV identity (unrotated AND H_32-rotated)
  std::vector<float> h_x((size_t)M * K), h_W((size_t)N * K);
  for (float& v : h_x) v = rand_norm(rng);
  for (float& v : h_W) v = 0.1f * rand_norm(rng);

  double num_plain = 0.0, num_had = 0.0, den = 0.0;
  for (int m = 0; m < M; ++m) {
    double ss = 0.0;
    for (int j = 0; j < K; ++j) ss += (double)h_x[(size_t)m * K + j] * h_x[(size_t)m * K + j];
    const float inv_r = 1.0f / sqrtf((float)(ss / K) + model::kNormEps);
    std::vector<float> y_orig(K), y_fold(K), y_fold_h(K);
    for (int j = 0; j < K; ++j) {
      const float xj = h_x[(size_t)m * K + j] * inv_r;
      y_orig[j] = __bfloat162float(h_gamma[j]) * xj;
      y_fold[j] = __bfloat162float(h_gamma_awq[j]) * xj;
      y_fold_h[j] = y_fold[j];
    }
    for (int b = 0; b < K; b += 32) dsk::fwht32_inplace(y_fold_h.data() + b);

    for (int n = 0; n < N; ++n) {
      double dot_orig = 0.0, dot_fold = 0.0, dot_had = 0.0;
      for (int b = 0; b < K; b += 32) {
        float w_blk[32];
        for (int i = 0; i < 32; ++i) {
          const int j = b + i;
          const float w = h_W[(size_t)n * K + j];
          const float ws = w * h_alpha_eff[j];
          dot_orig += (double)y_orig[j] * w;
          dot_fold += (double)y_fold[j] * ws;
          w_blk[i] = ws;
        }
        dsk::fwht32_inplace(w_blk);
        for (int i = 0; i < 32; ++i) dot_had += (double)y_fold_h[b + i] * w_blk[i];
      }
      const double d1 = dot_fold - dot_orig;
      const double d2 = dot_had - dot_orig;
      num_plain += d1 * d1;
      num_had += d2 * d2;
      den += dot_orig * dot_orig;
    }
  }
  const double rel_plain = std::sqrt(num_plain / den);
  const double rel_had = std::sqrt(num_had / den);
  std::snprintf(msg, sizeof(msg),
                "2B Exact FP32 GEMV identity: plain rel_err=%.2e, H_32-rotated rel_err=%.2e (both < 1e-5)", rel_plain,
                rel_had);
  expect(rel_plain < 1e-5 && rel_had < 1e-5, msg);
}

// =================================================================================================
// TEST 3: Heavy-Tailed Outlier Channels — Hessian {e0, e0-1, e0-2} + AWQ + H_32 vs Naive Unweighted
// =================================================================================================
void test_3_hessian_awq_outlier_channels() {
  std::printf("\n=== [Test 3] Hessian-Weighted {e0,e0-1,e0-2} + AWQ + H_32 on Heavy-Tailed Outliers ===\n");
  uint32_t rng = 0x5F3003u;

  // 3A: Direct single-block invariant test:
  //   Block A: 1 large weight (w=4.5 -> e0=127 exact near 4.0, e0-1 clips to 3.0, e0-2 clips to 1.5!)
  //     on HIGH-activation outlier channel (h=10000), 31 small weights (~0.4):
  //     - Unweighted mse_mode=2 picks e0-1/e0-2 (clips the 4.5 outlier weight -> catastrophic!)
  //     - Hessian-weighted mse_mode=2 MUST pick e0 (ZERO clipping on outlier channel!)
  //   Block B: 1 large weight (w=4.5) on DEAD channel (h=1e-4), 31 active weights (~0.4, h=1.0):
  //     - Hessian-weighted mse_mode=2 MUST pick e0-2 (clips dead channel, +2 bits on 31 active channels!)
  {
    constexpr int N = 16, K = 64;
    std::vector<float> h_W((size_t)N * K, 0.f);
    std::vector<float> h_hess(K, 1.0f);
    h_hess[0] = 10000.0f;  // blk 0, chan 0: huge outlier activation!
    h_hess[32] = 0.0001f;  // blk 1, chan 0: dead activation!
    for (int r = 0; r < N; ++r) {
      // Block 0 (outlier): w0=3.75 (e0=1.0 -> dq=4.0 err=0.25; e0-1=0.5 clips to 3.0 err=0.75) + 31 weights ~0.75
      // (midway at e0=1.0 -> 31*0.25^2=1.94, exact at e0-1=0.5 -> 0): unweighted clips w0, Hessian protects w0!
      h_W[(size_t)r * K + 0] = 3.75f;
      for (int c = 1; c < 32; ++c) h_W[(size_t)r * K + c] = (c & 1 ? 1.f : -1.f) * 0.75f;
      // Block 1 (dead): w32=3.75 on dead chan (h=1e-4) + 31 active weights ~0.375 (exact at e0-2=0.25):
      // Hessian clips dead chan and selects e0-2 for +2 bits on all 31 active channels!
      h_W[(size_t)r * K + 32] = 3.75f;
      for (int c = 33; c < 64; ++c) h_W[(size_t)r * K + c] = (c & 1 ? 1.f : -1.f) * 0.375f;
    }
    uint8_t *d_W8 = nullptr, *d_S8 = nullptr;
    make_fp8_l1_weights(h_W, N, K, &d_W8, &d_S8);

    float* d_hess = nullptr;
    uint8_t *d_W4_e0 = nullptr, *d_S4_e0 = nullptr;
    uint8_t *d_W4_unw = nullptr, *d_S4_unw = nullptr;
    uint8_t *d_W4_hes = nullptr, *d_S4_hes = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hess, K * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_hess, h_hess.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    auto alloc4 = [&](uint8_t** w, uint8_t** s) {
      CUDA_CHECK(cudaMalloc(w, (size_t)N * K / 2));
      CUDA_CHECK(cudaMalloc(s, (size_t)N * K / 32));
    };
    alloc4(&d_W4_e0, &d_S4_e0);
    alloc4(&d_W4_unw, &d_S4_unw);
    alloc4(&d_W4_hes, &d_S4_hes);

    dsk::quant_fp8_to_mxf4_l3_mode(d_W8, d_S8, d_W4_e0, d_S4_e0, N, K, 0, false, 0);
    dsk::quant_fp8_to_mxf4_l3_mode(d_W8, d_S8, d_W4_unw, d_S4_unw, N, K, 2, false, 0);
    dsk::quant_fp8_to_mxf4_l3_awq(d_W8, d_S8, d_W4_hes, d_S4_hes, N, K, nullptr, d_hess, 2, false, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> s_e0((size_t)N * K / 32), s_unw((size_t)N * K / 32), s_hes((size_t)N * K / 32);
    CUDA_CHECK(cudaMemcpy(s_e0.data(), d_S4_e0, s_e0.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_unw.data(), d_S4_unw, s_unw.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_hes.data(), d_S4_hes, s_hes.size(), cudaMemcpyDeviceToHost));

    int unw_clipped_outlier = 0, hes_protected_outlier = 0, hes_e2_on_dead = 0;
    for (int r = 0; r < N; ++r) {
      const int g = r & 7, h = r >> 3;
      const int idx_a = g * 4 + 2 * h + 0;
      const int idx_b = g * 4 + 2 * h + 1;
      if (s_unw[idx_a] < s_e0[idx_a]) ++unw_clipped_outlier;
      if (s_hes[idx_a] == s_e0[idx_a]) ++hes_protected_outlier;
      if (s_hes[idx_b] == (uint8_t)(s_e0[idx_b] - 2)) ++hes_e2_on_dead;
    }
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "3A Block scale invariant: unw_clipped_outlier=%d/16, hess_protected_outlier=%d/16, "
                  "hess_e0-2_on_dead=%d/16",
                  unw_clipped_outlier, hes_protected_outlier, hes_e2_on_dead);
    expect(unw_clipped_outlier == 16 && hes_protected_outlier == 16 && hes_e2_on_dead == 16, msg);

    CUDA_CHECK(cudaFree(d_hess));
    CUDA_CHECK(cudaFree(d_W4_e0));
    CUDA_CHECK(cudaFree(d_S4_e0));
    CUDA_CHECK(cudaFree(d_W4_unw));
    CUDA_CHECK(cudaFree(d_S4_unw));
    CUDA_CHECK(cudaFree(d_W4_hes));
    CUDA_CHECK(cudaFree(d_S4_hes));
    CUDA_CHECK(cudaFree(d_W8));
    CUDA_CHECK(cudaFree(d_S8));
  }

  // Helper to evaluate all 6 GPU GEMV quantization configs on a given (gamma, W) regime
  auto run_regime = [&](const char* label, bool spike_on_outlier) {
    constexpr int M = 8, N = 512, K = model::kQLora;
    std::vector<__nv_bfloat16> h_gamma(K);
    std::vector<float> h_s_true(K);
    for (int j = 0; j < K; ++j) {
      if (j % 32 == 3) h_gamma[j] = __float2bfloat16_rn(22.0f);       // extreme LLM outlier channel
      else if (j % 32 == 27) h_gamma[j] = __float2bfloat16_rn(0.05f); // dead channel
      else h_gamma[j] = __float2bfloat16_rn(0.55f);
    }

    std::vector<__nv_bfloat16> h_xraw((size_t)M * K);
    for (auto& v : h_xraw) v = __float2bfloat16_rn(rand_norm(rng));

    std::vector<float> h_ynorm((size_t)M * K);
    std::vector<double> sum_sq(K, 0.0);
    for (int m = 0; m < M; ++m) {
      double ss = 0.0;
      for (int j = 0; j < K; ++j) {
        const float x = __bfloat162float(h_xraw[(size_t)m * K + j]);
        ss += (double)x * x;
      }
      const float inv_r = rsqrtf((float)(ss / K) + model::kNormEps);
      for (int j = 0; j < K; ++j) {
        const float y = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(h_gamma[j]) * (__bfloat162float(h_xraw[(size_t)m * K + j]) * inv_r)));
        h_ynorm[(size_t)m * K + j] = y;
        sum_sq[j] += (double)y * y;
      }
    }
    for (int j = 0; j < K; ++j) h_s_true[j] = (float)std::sqrt(sum_sq[j] / M);

    std::vector<float> h_W((size_t)N * K);
    for (int n = 0; n < N; ++n) {
      for (int j = 0; j < K; ++j) {
        float v = 0.10f * rand_norm(rng);
        if (spike_on_outlier) {
          // Regime 1: outlier-clipping regime (w=3.75 on outlier channel, ~0.75 on others) where naive unweighted
          // mse_mode=2 clips the outlier channel (e0-1 -> 3.0) and explodes GEMV error, while Hessian protects it!
          if (j % 32 == 3) v = (rand_u(rng) < 0.5f ? 1.f : -1.f) * (3.65f + 0.20f * rand_u(rng));
          else v = (rand_u(rng) < 0.5f ? 1.f : -1.f) * (0.72f + 0.08f * rand_u(rng));
        } else {
          // Regime 2: real-LLM normal weight on outlier activation channel + large weight spike on a normal/dead chan!
          if (j % 32 == 15) v = (rand_u(rng) < 0.5f ? 1.f : -1.f) * (1.30f + 0.20f * rand_u(rng));
          else if (j % 32 == 27 && ((n + j) % 2 == 0)) v = (rand_u(rng) < 0.5f ? 1.f : -1.f) * 1.35f;
        }
        h_W[(size_t)n * K + j] = v;
      }
    }
    uint8_t *d_W8 = nullptr, *d_S8 = nullptr;
    std::vector<float> h_W_dq;
    make_fp8_l1_weights(h_W, N, K, &d_W8, &d_S8, &h_W_dq);

    std::vector<float> h_yref((size_t)M * N, 0.f);
    double ref_energy = 0.0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int j = 0; j < K; ++j) acc += (double)h_ynorm[(size_t)m * K + j] * h_W_dq[(size_t)n * K + j];
        h_yref[(size_t)m * N + n] = (float)acc;
        ref_energy += acc * acc;
      }
    }

    std::vector<__nv_bfloat16> h_gamma_awq(K);
    std::vector<float> h_alpha_eff(K), h_hess_eff(K), h_hess_pure(K);
    dsk::fold_rmsnorm_awq_host(h_gamma.data(), h_s_true.data(), K, 0.5f, h_gamma_awq.data(), h_alpha_eff.data(),
                               h_hess_eff.data());
    for (int j = 0; j < K; ++j) h_hess_pure[j] = h_s_true[j] * h_s_true[j];

    __nv_bfloat16 *d_xraw = nullptr, *d_gamma = nullptr, *d_gamma_awq = nullptr, *d_yout = nullptr;
    float *d_alpha = nullptr, *d_hess_eff = nullptr, *d_hess_pure = nullptr;
    uint8_t *d_W4 = nullptr, *d_S4 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xraw, h_xraw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_gamma, K * 2));
    CUDA_CHECK(cudaMalloc(&d_gamma_awq, K * 2));
    CUDA_CHECK(cudaMalloc(&d_yout, (size_t)M * N * 2));
    CUDA_CHECK(cudaMalloc(&d_alpha, K * 4));
    CUDA_CHECK(cudaMalloc(&d_hess_eff, K * 4));
    CUDA_CHECK(cudaMalloc(&d_hess_pure, K * 4));
    CUDA_CHECK(cudaMalloc(&d_W4, (size_t)N * K / 2));
    CUDA_CHECK(cudaMalloc(&d_S4, (size_t)N * K / 32));
    CUDA_CHECK(cudaMemcpy(d_xraw, h_xraw.data(), h_xraw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma_awq, h_gamma_awq.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha_eff.data(), K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hess_eff, h_hess_eff.data(), K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hess_pure, h_hess_pure.data(), K * 4, cudaMemcpyHostToDevice));

    auto eval_cfg = [&](const float* alpha_d, const float* hess_d, const __nv_bfloat16* gam_d, int mse_mode,
                        bool had) -> double {
      dsk::quant_fp8_to_mxf4_l3_awq(d_W8, d_S8, d_W4, d_S4, N, K, alpha_d, hess_d, mse_mode, had, 0);
      const dsk::GemvCfg cfg{1, 2, 5};
      if (had)
        dsk::gemv_mxf4_norm_had(d_xraw, gam_d, model::kNormEps, M, d_W4, d_S4, N, K, d_yout, cfg, 0);
      else
        dsk::gemv_mxf4_norm(d_xraw, gam_d, model::kNormEps, M, d_W4, d_S4, N, K, d_yout, cfg, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> hy((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(hy.data(), d_yout, hy.size() * 2, cudaMemcpyDeviceToHost));
      double err2 = 0.0;
      for (size_t i = 0; i < hy.size(); ++i) {
        const double d = (double)__bfloat162float(hy[i]) - (double)h_yref[i];
        err2 += d * d;
      }
      return std::sqrt(err2 / ref_energy);
    };

    const double err_naive_e0 = eval_cfg(nullptr, nullptr, d_gamma, 0, false);
    const double err_unw_e02 = eval_cfg(nullptr, nullptr, d_gamma, 2, false);
    const double err_hess_e02 = eval_cfg(nullptr, d_hess_pure, d_gamma, 2, false);
    const double err_awq_hess = eval_cfg(d_alpha, d_hess_eff, d_gamma_awq, 2, false);
    const double err_hess_had = eval_cfg(nullptr, d_hess_pure, d_gamma, 2, true);
    const double err_awq_had = eval_cfg(d_alpha, d_hess_eff, d_gamma_awq, 2, true);

    std::printf("  [%s] Rel-RMSE: naive_e0=%.4f | unw_e0-2=%.4f | hess_e0-2=%.4f | awq+hess=%.4f | hess+H32=%.4f | "
                "awq+hess+H32=%.4f\n",
                label, err_naive_e0, err_unw_e02, err_hess_e02, err_awq_hess, err_hess_had, err_awq_had);

    const double best_w5f = std::min({err_awq_hess, err_hess_had, err_awq_had});
    char msg[256];
    if (spike_on_outlier) {
      std::snprintf(msg, sizeof(msg),
                    "3B-1 (%s): unw_e0-2 explodes (%.4f vs e0=%.4f), hess rescues (%.2fx), hess/awq+H32 beats "
                    "unw_e0-2 by %.2fx",
                    label, err_unw_e02, err_naive_e0, err_unw_e02 / err_hess_e02, err_unw_e02 / best_w5f);
      expect(err_unw_e02 > err_naive_e0 * 1.8 && err_hess_e02 < err_unw_e02 * 0.5 &&
                 (err_unw_e02 / err_hess_had) >= 4.0 && (err_unw_e02 / err_awq_had) >= 5.0,
             msg);
    } else {
      std::snprintf(msg, sizeof(msg),
                    "3B-2 (%s): awq+hess beats naive_e0 by %.2fx, awq+hess+H32 beats naive_e0 by %.2fx & unw_e0-2 by %.2fx",
                    label, err_naive_e0 / err_awq_hess, err_naive_e0 / err_awq_had, err_unw_e02 / err_awq_had);
      expect((err_naive_e0 / err_awq_hess) >= 2.5 && (err_naive_e0 / err_awq_had) >= 4.0 &&
                 (err_unw_e02 / err_awq_had) >= 4.0,
             msg);
    }

    CUDA_CHECK(cudaFree(d_xraw));
    CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_gamma_awq));
    CUDA_CHECK(cudaFree(d_yout));
    CUDA_CHECK(cudaFree(d_alpha));
    CUDA_CHECK(cudaFree(d_hess_eff));
    CUDA_CHECK(cudaFree(d_hess_pure));
    CUDA_CHECK(cudaFree(d_W4));
    CUDA_CHECK(cudaFree(d_S4));
    CUDA_CHECK(cudaFree(d_W8));
    CUDA_CHECK(cudaFree(d_S8));
  };

  run_regime("Spike-on-Outlier", true);
  run_regime("LLM-Outlier-Act+Random-Weight-Spike", false);
}

// =================================================================================================
// TEST 4: W5AWQ1 GPU Collectors (awq_accum_rmsnorm_bf16 / awq_accum_mxfp8) + Save/Load Round-Trip
// =================================================================================================
void test_4_w5awq1_collector_roundtrip() {
  std::printf("\n=== [Test 4] W5AWQ1 GPU Collectors & Binary Save/Load Round-Trip ===\n");
  uint32_t rng = 0x5F4004u;
  constexpr int nL = 4;
  constexpr int Kwqb = model::kQLora;  // 1280
  constexpr int Kwob = model::kOPart;  // 2048
  constexpr int Ksh = model::kDim;     // 5120
  constexpr uint64_t target_n = 12;    // collect R=4 + R=8 = 12, then verify extra R=8 is ignored!

  float* d_inv = nullptr;
  double *d_swqb = nullptr, *d_swob = nullptr, *d_ssh = nullptr;
  uint64_t *d_cwqb = nullptr, *d_cwob = nullptr, *d_csh = nullptr;
  CUDA_CHECK(cudaMalloc(&d_inv, 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_swqb, (size_t)nL * Kwqb * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_swob, (size_t)nL * Kwob * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_ssh, (size_t)nL * Ksh * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&d_cwqb, (size_t)nL * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_cwob, (size_t)nL * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_csh, (size_t)nL * sizeof(uint64_t)));
  CUDA_CHECK(cudaMemset(d_swqb, 0, (size_t)nL * Kwqb * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_swob, 0, (size_t)nL * Kwob * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_ssh, 0, (size_t)nL * Ksh * sizeof(double)));
  CUDA_CHECK(cudaMemset(d_cwqb, 0, (size_t)nL * sizeof(uint64_t)));
  CUDA_CHECK(cudaMemset(d_cwob, 0, (size_t)nL * sizeof(uint64_t)));
  CUDA_CHECK(cudaMemset(d_csh, 0, (size_t)nL * sizeof(uint64_t)));

  std::vector<double> ref_wqb((size_t)nL * Kwqb, 0.0), ref_wob((size_t)nL * Kwob, 0.0), ref_sh((size_t)nL * Ksh, 0.0);

  __nv_bfloat16 *d_raw = nullptr, *d_gam = nullptr;
  uint8_t *d_oq = nullptr, *d_os = nullptr;
  CUDA_CHECK(cudaMalloc(&d_raw, (size_t)16 * Ksh * 2));
  CUDA_CHECK(cudaMalloc(&d_gam, (size_t)Ksh * 2));
  CUDA_CHECK(cudaMalloc(&d_oq, (size_t)16 * Kwob));
  CUDA_CHECK(cudaMalloc(&d_os, (size_t)16 * (Kwob / 32)));

  const int batches[3] = {4, 8, 8};
  for (int b = 0; b < 3; ++b) {
    const int R = batches[b];
    const bool active = (b < 2);
    for (int L = 0; L < nL; ++L) {
      {
        std::vector<__nv_bfloat16> hx((size_t)R * Kwqb), hg(Kwqb);
        for (auto& v : hx) v = __float2bfloat16_rn(rand_norm(rng));
        for (auto& v : hg) v = __float2bfloat16_rn(0.5f + 2.0f * rand_u(rng));
        CUDA_CHECK(cudaMemcpy(d_raw, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gam, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        dsk::awq_accum_rmsnorm_bf16(d_raw, d_gam, model::kNormEps, R, Kwqb, d_inv, d_swqb + (size_t)L * Kwqb,
                                    d_cwqb + L, target_n, 0);
        if (active) {
          for (int r = 0; r < R; ++r) {
            double ss = 0.0;
            for (int j = 0; j < Kwqb; ++j) {
              const float v = __bfloat162float(hx[(size_t)r * Kwqb + j]);
              ss += (double)v * v;
            }
            const float inv = 1.0f / sqrtf((float)(ss / Kwqb) + model::kNormEps);
            for (int j = 0; j < Kwqb; ++j) {
              const float y = __bfloat162float(hg[j]) * (__bfloat162float(hx[(size_t)r * Kwqb + j]) * inv);
              ref_wqb[(size_t)L * Kwqb + j] += (double)y * y;
            }
          }
        }
      }
      {
        std::vector<__nv_bfloat16> hx((size_t)R * Kwob);
        for (auto& v : hx) v = __float2bfloat16_rn(2.0f * rand_norm(rng));
        CUDA_CHECK(cudaMemcpy(d_raw, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        dsk::act_quant(d_raw, R, Kwob, d_oq, d_os, 0);
        dsk::awq_accum_mxfp8(d_oq, d_os, R, Kwob, d_swob + (size_t)L * Kwob, d_cwob + L, target_n, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (active) {
          std::vector<uint8_t> hq((size_t)R * Kwob), hs((size_t)R * (Kwob / 32));
          CUDA_CHECK(cudaMemcpy(hq.data(), d_oq, hq.size(), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hs.data(), d_os, hs.size(), cudaMemcpyDeviceToHost));
          for (int r = 0; r < R; ++r)
            for (int j = 0; j < Kwob; ++j) {
              const float v = host_e4m3_to_f32(hq[(size_t)r * Kwob + j]) *
                              host_ue8m0_to_f32(hs[(size_t)r * (Kwob / 32) + (j >> 5)]);
              ref_wob[(size_t)L * Kwob + j] += (double)v * v;
            }
        }
      }
      {
        std::vector<__nv_bfloat16> hx((size_t)R * Ksh), hg(Ksh);
        for (auto& v : hx) v = __float2bfloat16_rn(rand_norm(rng));
        for (auto& v : hg) v = __float2bfloat16_rn(0.3f + 3.0f * rand_u(rng));
        CUDA_CHECK(cudaMemcpy(d_raw, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gam, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
        dsk::awq_accum_rmsnorm_bf16(d_raw, d_gam, model::kNormEps, R, Ksh, d_inv, d_ssh + (size_t)L * Ksh,
                                    d_csh + L, target_n, 0);
        if (active) {
          for (int r = 0; r < R; ++r) {
            double ss = 0.0;
            for (int j = 0; j < Ksh; ++j) {
              const float v = __bfloat162float(hx[(size_t)r * Ksh + j]);
              ss += (double)v * v;
            }
            const float inv = 1.0f / sqrtf((float)(ss / Ksh) + model::kNormEps);
            for (int j = 0; j < Ksh; ++j) {
              const float y = __bfloat162float(hg[j]) * (__bfloat162float(hx[(size_t)r * Ksh + j]) * inv);
              ref_sh[(size_t)L * Ksh + j] += (double)y * y;
            }
          }
        }
      }
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint64_t> cwqb(nL), cwob(nL), csh(nL);
  std::vector<double> swqb((size_t)nL * Kwqb), swob((size_t)nL * Kwob), ssh((size_t)nL * Ksh);
  CUDA_CHECK(cudaMemcpy(cwqb.data(), d_cwqb, nL * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(cwob.data(), d_cwob, nL * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(csh.data(), d_csh, nL * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(swqb.data(), d_swqb, swqb.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(swob.data(), d_swob, swob.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ssh.data(), d_ssh, ssh.size() * 8, cudaMemcpyDeviceToHost));

  bool cnt_ok = true;
  for (int L = 0; L < nL; ++L)
    if (cwqb[L] != target_n || cwob[L] != target_n || csh[L] != target_n) cnt_ok = false;

  auto max_rel = [&](const std::vector<double>& got, const std::vector<double>& ref, std::vector<float>& rms_out) {
    rms_out.resize(got.size());
    double mr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      const double g_rms = std::sqrt(got[i] / (double)target_n);
      const double r_rms = std::sqrt(ref[i] / (double)target_n);
      rms_out[i] = (float)g_rms;
      if (r_rms > 1e-6) mr = std::max(mr, std::fabs(g_rms - r_rms) / r_rms);
    }
    return mr;
  };

  dsk::W5AwqData out{};
  out.n_layers = nL;
  out.k_wqb = Kwqb;
  out.k_wob = Kwob;
  out.k_sh13 = Ksh;
  out.wob_rank = 0;
  out.flags = dsk::kW5AwqHasWqb | dsk::kW5AwqHasWob | dsk::kW5AwqHasSh13;
  out.samples_wqb = out.samples_wob = out.samples_sh13 = target_n;

  const double mr_wqb = max_rel(swqb, ref_wqb, out.s_wqb);
  const double mr_wob = max_rel(swob, ref_wob, out.s_wob);
  const double mr_sh = max_rel(ssh, ref_sh, out.s_sh13);
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "4A GPU collector parity & max_n=12 cap: cnt_ok=%d, max_rel(wqb=%.2e, wob=%.2e, sh13=%.2e)",
                (int)cnt_ok, mr_wqb, mr_wob, mr_sh);
  expect(cnt_ok && mr_wqb < 1e-5 && mr_wob < 1e-5 && mr_sh < 1e-5, msg);

  // 4B: Binary W5AWQ1 save/load bit-exact round-trip + rank guard + bad-file rejection
  const std::string path = "/tmp/wave5f_fp8x_awq_test.w5awq1";
  std::string err;
  const bool saved = dsk::w5awq_save(path, out, &err);
  dsk::W5AwqData loaded{};
  const bool ok_load = saved && dsk::w5awq_load(path, loaded, &err);
  bool exact = ok_load && loaded.n_layers == out.n_layers && loaded.k_wqb == out.k_wqb &&
               loaded.k_wob == out.k_wob && loaded.k_sh13 == out.k_sh13 && loaded.wob_rank == out.wob_rank &&
               loaded.flags == out.flags && loaded.samples_wqb == target_n &&
               loaded.s_wqb == out.s_wqb && loaded.s_wob == out.s_wob && loaded.s_sh13 == out.s_sh13;
  const bool rank_guard_ok = (loaded.wob_layer(0, 0) != nullptr) && (loaded.wob_layer(0, 1) == nullptr) &&
                             (loaded.wqb_layer(0) != nullptr) && (loaded.sh13_layer(0) != nullptr);

  const std::string bad_path = "/tmp/wave5f_fp8x_awq_bad.bin";
  if (FILE* f = std::fopen(bad_path.c_str(), "wb")) {
    const char junk[64] = "BADMAGIC";
    std::fwrite(junk, 1, sizeof(junk), f);
    std::fclose(f);
  }
  dsk::W5AwqData bad_out{};
  const bool rejected = !dsk::w5awq_load(bad_path, bad_out, &err);
  std::remove(path.c_str());
  std::remove(bad_path.c_str());

  std::snprintf(msg, sizeof(msg),
                "4B W5AWQ1 binary round-trip: saved=%d loaded=%d bit_exact=%d rank_guard=%d bad_magic_rejected=%d",
                (int)saved, (int)ok_load, (int)exact, (int)rank_guard_ok, (int)rejected);
  expect(exact && rank_guard_ok && rejected, msg);

  CUDA_CHECK(cudaFree(d_inv));
  CUDA_CHECK(cudaFree(d_swqb));
  CUDA_CHECK(cudaFree(d_swob));
  CUDA_CHECK(cudaFree(d_ssh));
  CUDA_CHECK(cudaFree(d_cwqb));
  CUDA_CHECK(cudaFree(d_cwob));
  CUDA_CHECK(cudaFree(d_csh));
  CUDA_CHECK(cudaFree(d_raw));
  CUDA_CHECK(cudaFree(d_gam));
  CUDA_CHECK(cudaFree(d_oq));
  CUDA_CHECK(cudaFree(d_os));
}

}  // namespace

int main() {
  std::printf("Wave 5 Phase F (fp8x Live Wiring + Activation-Weighted Hessian / RMSNorm-Folded AWQ) GPU Test Suite\n");
  test_1_fp8x_decode_paths();
  test_2_rmsnorm_fold_identity();
  test_3_hessian_awq_outlier_channels();
  test_4_w5awq1_collector_roundtrip();
  std::printf("\nSummary: %d PASSED, %d FAILED\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}

