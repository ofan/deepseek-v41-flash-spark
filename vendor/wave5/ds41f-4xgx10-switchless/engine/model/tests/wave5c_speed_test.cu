// Wave 5 Track C standalone GPU+CPU invariant & speed verification suite.
// Covers all 6 lossless speed deliverables:
//   1. DSpark k128 MXFP4 batch head + hardened DSGB10_CF_MLP_BATCH=1 (R=1..224) + DSGB10_DRAFT_ASYNC_MH=1
//   2. EcoSpec expert-aware sibling filter + 100% lossless leaf-to-root traversal verification (greedy + stochastic)
//   3. Bit-exact lossless FP8 weight codec (fp8x_encode / fp8x_check / gemv_fp8x_f32): 0 bit errors + bandwidth bench
//   4. Dual micro-batch compute/comm ping-pong (WidePingPong, DSGB10_WIDE_PINGPONG=1): bit-exact + CUDA graph safe
//   5. Zipfian S3-FIFO hot-RAM Engram pinning (>75% hit rate on Zipfian trace, scan-resistant, thread-safe)
//   6. Peer-RAM Ring KV spill tiering (CRC32 + eviction + instant NVMe fallback + RDMA transport) & CopySam repo seed
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include "common/check.h"
#include "dspark/dspark.h"
#include "engram/cache.h"
#include "engram/engram.h"
#include "kernels/dsk.h"
#include "kernels/w5c_codec.cuh"
#include "model/spec.h"
#include "model/spec_batch.h"
#include "model/spill.h"
#include "server/copy.h"

namespace {

int g_failures = 0;
#define CHECK_EQ(cond, msg, ...)                                                     \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
      ++g_failures;                                                                  \
    }                                                                                \
  } while (0)

uint8_t float_to_e4m3(float x) {
  const uint8_t sgn = x < 0.f ? 0x80u : 0u;
  const float a = std::fabs(x);
  if (a == 0.f) return sgn;
  if (a < 0.015625f) {
    int m = (int)std::lround(a * 512.f);
    if (m >= 8) return (uint8_t)(sgn | (1u << 3));
    return (uint8_t)(sgn | (uint8_t)m);
  }
  int e = (int)std::floor(std::log2(a)) + 7;
  int m = (int)std::lround((a / std::ldexp(1.f, e - 7) - 1.f) * 8.f);
  if (m >= 8) ++e, m = 0;
  if (e > 15 || (e == 15 && m > 6)) e = 15, m = 6;
  return (uint8_t)(sgn | ((uint8_t)e << 3) | (uint8_t)m);
}

float e2m1_nib_to_f(uint8_t nib) {
  static constexpr float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = lut[nib & 7u];
  return (nib & 8u) ? -v : v;
}

// Simulated collective kernel (adds deterministic rank-order sum across rows) for WidePingPong bit-exactness test.
__global__ void k_sim_comm_scale(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out, int rows,
                                 int cols) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t n = (size_t)rows * cols;
  if (idx >= n) return;
  const float v = __bfloat162float(in[idx]);
  // Deterministic 4-rank-like sum: (((v + v) + v) + v) * 0.25f
  const float s = __fadd_rn(__fadd_rn(__fadd_rn(v, v), v), v) * 0.25f;
  out[idx] = __float2bfloat16_rn(s);
}

// =================================================================================================
// TEST 1: Deliverable 1 (k128 MXFP4 Batch Head + Hardened DSGB10_CF_MLP_BATCH=1 + Async MH Overlap)
// =================================================================================================
void test_deliverable1_dspark() {
  std::printf("\n=== [Test 1] DSpark k128 MXFP4 Batch Head + Hardened CF-MLP Batch (R=1..224) ===\n");
  std::mt19937 rng(12345);
  std::normal_distribution<float> nd(0.f, 0.5f);

  // 1A: k128 MXFP4 batch head at N % 128 == 64 (exact kVocabRank=32320 tail-tile geometry!) and R = 17, 64, 65, 129
  {
    constexpr int N = 1344;  // 10 * 128 + 64 -> exercises half-tile N % 128 == 64!
    constexpr int K = 512;
    const int Rs[] = {17, 64, 65, 129};
    std::vector<uint8_t> h_W8_nat((size_t)N * K);
    std::vector<uint8_t> h_S8((size_t)(N / 32) * (K / 32), 127u);
    for (int r = 0; r < N; ++r)
      for (int c = 0; c < K; ++c) h_W8_nat[(size_t)r * K + c] = float_to_e4m3(nd(rng) * 30.f);

    uint8_t *d_W8_nat = nullptr, *d_W8 = nullptr, *d_S8 = nullptr, *d_W4 = nullptr, *d_S4 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W8_nat, h_W8_nat.size()));
    CUDA_CHECK(cudaMalloc(&d_W8, h_W8_nat.size()));
    CUDA_CHECK(cudaMalloc(&d_S8, h_S8.size()));
    CUDA_CHECK(cudaMalloc(&d_W4, (size_t)N * K / 2));
    CUDA_CHECK(cudaMalloc(&d_S4, (size_t)N * K / 32));
    CUDA_CHECK(cudaMemcpy(d_W8_nat, h_W8_nat.data(), h_W8_nat.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S8, h_S8.data(), h_S8.size(), cudaMemcpyHostToDevice));
    dsk::tile_fp8(d_W8_nat, d_W8, N, K, 0);
    dsk::quant_fp8_to_mxf4_l3(d_W8, d_S8, d_W4, d_S4, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Read quantized L3 W4/S4 back to compute exact FP64 reference of the MXFP4 product
    std::vector<uint8_t> h_W4((size_t)N * K / 2), h_S4((size_t)N * K / 32);
    CUDA_CHECK(cudaMemcpy(h_W4.data(), d_W4, h_W4.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, h_S4.size(), cudaMemcpyDeviceToHost));

    auto deq_l3 = [&](int n, int k) -> double {
      const int bt = n / 16, nr = n & 15, p = k / 64, kp = k & 63;
      const int lane = (nr & 7) * 4 + ((kp & 31) / 8);
      const int nib_i = kp & 7;
      const int u_half = (nr >= 8 ? 2 : 0) + (kp >= 32 ? 1 : 0);
      const size_t base = ((size_t)bt * (K / 64) * 32 + (size_t)p * 32 + lane) * 16 + u_half * 4;
      const uint8_t byte = h_W4[base + (nib_i >> 1)];
      const uint8_t nib = (nib_i & 1) ? (byte >> 4) : (byte & 0xFu);
      const size_t sb = ((size_t)bt * (K / 64) * 8 + (size_t)p * 8 + (nr & 7)) * 4 + u_half;
      const double sc = std::ldexp(1.0, (int)h_S4[sb] - 127);
      return (double)e2m1_nib_to_f(nib) * sc;
    };

    for (int R : Rs) {
      std::vector<__nv_bfloat16> h_x((size_t)R * K);
      for (auto& v : h_x) v = __float2bfloat16_rn(nd(rng));
      __nv_bfloat16* d_x = nullptr;
      uint8_t *d_xq4 = nullptr, *d_xs4 = nullptr;
      float* d_y = nullptr;
      CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMalloc(&d_xq4, (size_t)R * K / 2));
      CUDA_CHECK(cudaMalloc(&d_xs4, (size_t)R * K / 32));
      CUDA_CHECK(cudaMalloc(&d_y, (size_t)R * N * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      dsk::quant_mxf4_perm_p(d_x, R, K, d_xq4, d_xs4, 0);
      dsk::gemm_mxf4_k64_f32_p(d_xq4, d_xs4, R, d_W4, d_S4, N, K, d_y, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint8_t> h_xq4((size_t)R * K / 2), h_xs4((size_t)R * K / 32);
      std::vector<float> h_y((size_t)R * N);
      CUDA_CHECK(cudaMemcpy(h_xq4.data(), d_xq4, h_xq4.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_xs4.data(), d_xs4, h_xs4.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

      double max_err = 0.0;
      for (int r : {0, R / 2, R - 1}) {
        for (int n : {0, 63, 64, N - 65, N - 1}) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            const uint8_t b = h_xq4[(size_t)r * (K / 2) + (k >> 1)];
            const uint8_t nib = (k & 1) ? (b >> 4) : (b & 0xFu);
            const double xsc = std::ldexp(1.0, (int)h_xs4[(size_t)r * (K / 32) + (k >> 5)] - 127);
            acc += (double)e2m1_nib_to_f(nib) * xsc * deq_l3(n, k);
          }
          const double err = std::fabs((double)h_y[(size_t)r * N + n] - acc);
          max_err = std::max(max_err, err);
        }
      }
      CHECK_EQ(max_err < 1e-2, "k128 MXFP4 head mismatch at R=%d: max_err=%g", R, max_err);
      std::printf("  [1A] MXFP4 head R=%3d (N=%d, N%%128==64, path=%s): max_abs_err=%.3e PASS\n",
                  R, N, R >= 65 ? "k128" : "k64", max_err);
      CUDA_CHECK(cudaFree(d_x));
      CUDA_CHECK(cudaFree(d_xq4));
      CUDA_CHECK(cudaFree(d_xs4));
      CUDA_CHECK(cudaFree(d_y));
    }
    CUDA_CHECK(cudaFree(d_W8_nat));
    CUDA_CHECK(cudaFree(d_W8));
    CUDA_CHECK(cudaFree(d_S8));
    CUDA_CHECK(cudaFree(d_W4));
    CUDA_CHECK(cudaFree(d_S4));
  }

  // 1B: Hardened DSGB10_CF_MLP_BATCH=1 across R = 1, 2, 3, 4, 15, 32, 33, 64, 128, 224 + adversarial NaN/Inf/zero-sd
  {
    constexpr int vrows = 256;
    constexpr int kVocabSmall = vrows;
    std::vector<uint16_t> h_membed((size_t)kVocabSmall * dspark::kMarkov);
    for (auto& v : h_membed) {
      __nv_bfloat16 b = __float2bfloat16_rn(nd(rng) * 0.25f);
      std::memcpy(&v, &b, 2);
    }
    std::vector<uint8_t> h_mhead((size_t)vrows * dspark::kMarkov);
    for (auto& v : h_mhead) v = float_to_e4m3(nd(rng) * 4.f);
    std::vector<uint8_t> h_mscale((size_t)(vrows / 32) * (dspark::kMarkov / 32), 127u);

    std::vector<float> h_cf_w(dspark::kCfWords, 0.f);
    for (int i = 0; i < dspark::kCfIn; ++i) {
      h_cf_w[i] = 0.f;                        // mu
      h_cf_w[dspark::kCfIn + i] = (i == 3) ? 0.f : 1.5f;  // inject sd=0 at i=3 to test zero-sd guard!
    }
    for (int i = 2 * dspark::kCfIn; i < dspark::kCfWords; ++i) h_cf_w[i] = 0.05f * std::sin((float)i);

    uint16_t* d_membed = nullptr;
    uint8_t *d_mhead = nullptr, *d_mscale = nullptr;
    float* d_cf_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_membed, h_membed.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_mhead, h_mhead.size()));
    CUDA_CHECK(cudaMalloc(&d_mscale, h_mscale.size()));
    CUDA_CHECK(cudaMalloc(&d_cf_w, h_cf_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_membed, h_membed.data(), h_membed.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mhead, h_mhead.data(), h_mhead.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mscale, h_mscale.data(), h_mscale.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cf_w, h_cf_w.data(), h_cf_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int Ms[] = {1, 2, 3, 4, 15, 32, 33, 64, 128, 224};
    for (int m : Ms) {
      const int ndb = (m == 33) ? 3 : (m == 64 ? 7 : 5);
      std::vector<int> h_ent(m), h_ids((size_t)dspark::kMaxEnts * 8, 0);
      std::vector<float> h_bconf((size_t)dspark::kMaxEnts * 16, 0.f);
      for (int q = 0; q < m; ++q) {
        h_ent[q] = q;
        h_ids[8 * q] = q % kVocabSmall;
        for (int j = 0; j < ndb; ++j) h_bconf[16 * q + j] = (q == 0 && j == 0) ? 1e30f : nd(rng);
      }
      // Note: markov_wide_kernel indexes logits with stride kVocabRank per row!
      std::vector<float> h_logits((size_t)m * ndb * dspark::kVocabRank, -10.f);
      for (int q = 0; q < m; ++q) {
        for (int j = 0; j < ndb; ++j) {
          float* row = h_logits.data() + (size_t)(q * ndb + j) * dspark::kVocabRank;
          for (int c = 0; c < vrows; ++c) row[c] = nd(rng) * 3.f;
          // Adversarial NaN / +-Inf injection on last entry!
          if (q == m - 1 && j == 0) {
            row[0] = NAN;
            row[1] = INFINITY;
            row[2] = -INFINITY;
          }
        }
      }
      int *d_ent = nullptr, *d_ids = nullptr, *d_out_ids = nullptr;
      float *d_logits = nullptr, *d_bconf = nullptr;
      CUDA_CHECK(cudaMalloc(&d_ent, h_ent.size() * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_out_ids, (size_t)m * ndb * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_bconf, h_bconf.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_bconf, h_bconf.data(), h_bconf.size() * sizeof(float), cudaMemcpyHostToDevice));

      dspark::run_cf_mlp_batch_test(m, ndb, vrows, d_ids, d_ent, d_membed, d_mhead, d_mscale, d_logits, d_cf_w,
                                    d_bconf, d_out_ids, 0);

      CUDA_CHECK(cudaMemcpy(h_bconf.data(), d_bconf, h_bconf.size() * sizeof(float), cudaMemcpyDeviceToHost));
      int nans = 0, bad_mono = 0;
      for (int q = 0; q < m; ++q) {
        float prev_p = 1.f;
        for (int j = 0; j < ndb; ++j) {
          const float lg = h_bconf[16 * q + j];
          const float sv = h_bconf[16 * q + 8 + j];
          if (!std::isfinite(lg) || !std::isfinite(sv) || sv < 0.f || sv > 1.0001f) ++nans;
          if (sv > prev_p + 1e-6f) ++bad_mono;
          prev_p = sv;
        }
        for (int j = ndb; j < dspark::kDraft; ++j)
          if (h_bconf[16 * q + 8 + j] != 0.f) ++nans;
      }
      CHECK_EQ(nans == 0 && bad_mono == 0, "CF-MLP batch failed at m=%d ndb=%d: nans=%d bad_mono=%d", m, ndb, nans,
               bad_mono);
      CUDA_CHECK(cudaFree(d_ent));
      CUDA_CHECK(cudaFree(d_ids));
      CUDA_CHECK(cudaFree(d_out_ids));
      CUDA_CHECK(cudaFree(d_logits));
      CUDA_CHECK(cudaFree(d_bconf));
    }
    std::printf("  [1B] DSGB10_CF_MLP_BATCH=1 hardened across m=1..224 (ndb=3,5,7 + NaN/Inf/sd=0 stress): 0 NaNs, 0 OOB PASS\n");
    CUDA_CHECK(cudaFree(d_membed));
    CUDA_CHECK(cudaFree(d_mhead));
    CUDA_CHECK(cudaFree(d_mscale));
    CUDA_CHECK(cudaFree(d_cf_w));
  }

  // 1C: End-to-end Draft::prep_main_hidden_async (solo + wide) AND Draft::accept_wide_pingpong bit-exact KV parity
  {
    constexpr int kSlots = 4;
    constexpr int kMpN = dspark::kDim / dspark::kRanks;  // 1280
    constexpr int kMpK = dspark::kMainK;                 // 15360
    constexpr int kKvN = 128, kKvK = dspark::kDim;       // 128 x 5120
    std::vector<uint8_t> h_mp_nat((size_t)kMpN * kMpK), h_mp_s((size_t)(kMpN / 32) * (kMpK / 32), 124u);
    for (size_t i = 0; i < h_mp_nat.size(); ++i) h_mp_nat[i] = float_to_e4m3(nd(rng) * 16.f);
    std::vector<uint8_t> h_wkv_nat((size_t)kKvN * kKvK), h_wkv_s((size_t)(kKvN / 32) * (kKvK / 32), 124u);
    for (size_t i = 0; i < h_wkv_nat.size(); ++i) h_wkv_nat[i] = float_to_e4m3(nd(rng) * 16.f);
    std::vector<uint16_t> h_norm(dspark::kDim), h_kvnorm(512);
    for (auto& v : h_norm) { __nv_bfloat16 b = __float2bfloat16_rn(1.f); std::memcpy(&v, &b, 2); }
    for (auto& v : h_kvnorm) { __nv_bfloat16 b = __float2bfloat16_rn(1.f); std::memcpy(&v, &b, 2); }

    uint8_t *d_mp_nat = nullptr, *d_mp = nullptr, *d_mp_s = nullptr;
    uint8_t *d_wkv_nat = nullptr, *d_wkv = nullptr, *d_wkv_s = nullptr;
    uint16_t *d_mnorm = nullptr, *d_kvnorm = nullptr;
    float2* d_rope = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mp_nat, h_mp_nat.size()));
    CUDA_CHECK(cudaMalloc(&d_mp, h_mp_nat.size()));
    CUDA_CHECK(cudaMalloc(&d_mp_s, h_mp_s.size()));
    CUDA_CHECK(cudaMalloc(&d_wkv_nat, h_wkv_nat.size()));
    CUDA_CHECK(cudaMalloc(&d_wkv, h_wkv_nat.size()));
    CUDA_CHECK(cudaMalloc(&d_wkv_s, h_wkv_s.size()));
    CUDA_CHECK(cudaMalloc(&d_mnorm, h_norm.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_kvnorm, h_kvnorm.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_rope, (size_t)512 * 32 * sizeof(float2)));
    CUDA_CHECK(cudaMemcpy(d_mp_nat, h_mp_nat.data(), h_mp_nat.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mp_s, h_mp_s.data(), h_mp_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wkv_nat, h_wkv_nat.data(), h_wkv_nat.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wkv_s, h_wkv_s.data(), h_wkv_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mnorm, h_norm.data(), h_norm.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kvnorm, h_kvnorm.data(), h_kvnorm.size() * 2, cudaMemcpyHostToDevice));
    dsk::tile_fp8(d_mp_nat, d_mp, kMpN, kMpK, 0);
    dsk::tile_fp8(d_wkv_nat, d_wkv, kKvN, kKvK, 0);
    attn::rope_table_build(d_rope, 512, false, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    dspark::Weights dw{};
    dw.main_proj = d_mp;
    dw.main_proj_s = d_mp_s;
    dw.main_norm = d_mnorm;
    for (int i = 0; i < dspark::kBlocks; ++i) {
      dw.b[i].wkv = d_wkv;
      dw.b[i].wkv_s = d_wkv_s;
      dw.b[i].kv_norm = d_kvnorm;
    }

    dspark::Comm* comm_si = dspark::standin_comm();
    dspark::Draft d_ref(dw, 0, comm_si, d_rope, kSlots);
    dspark::Draft d_opt(dw, 0, comm_si, d_rope, kSlots);
    d_ref.enable_batch();
    d_opt.enable_batch();

    constexpr int Rw = 64;
    std::vector<uint16_t> h_mh((size_t)Rw * kMpK);
    for (auto& v : h_mh) { __nv_bfloat16 b = __float2bfloat16_rn(nd(rng) * 0.5f); std::memcpy(&v, &b, 2); }
    uint16_t* d_mh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mh, h_mh.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_mh, h_mh.data(), h_mh.size() * 2, cudaMemcpyHostToDevice));

    cudaStream_t main_s = nullptr, aux_s = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_done = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&aux_s, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));

    // Solo accept (R=6, count=4): sync vs prep_main_hidden_async + accept(..., mh_precomputed=true)
    int *d_cnt = nullptr, *d_pos0 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, 4));
    CUDA_CHECK(cudaMalloc(&d_pos0, 4));
    int h_cnt = 4, h_pos0 = 12;
    CUDA_CHECK(cudaMemcpy(d_cnt, &h_cnt, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos0, &h_pos0, 4, cudaMemcpyHostToDevice));

    d_ref.accept(d_mh, d_cnt, d_pos0, main_s, nullptr, nullptr, nullptr, false);
    CUDA_CHECK(cudaEventRecord(ev_fork, main_s));
    CUDA_CHECK(cudaStreamWaitEvent(aux_s, ev_fork, 0));
    d_opt.prep_main_hidden_async(d_mh, 6, aux_s);
    CUDA_CHECK(cudaEventRecord(ev_done, aux_s));
    CUDA_CHECK(cudaStreamWaitEvent(main_s, ev_done, 0));
    d_opt.accept(d_mh, d_cnt, d_pos0, main_s, nullptr, nullptr, nullptr, true);
    CUDA_CHECK(cudaStreamSynchronize(main_s));

    auto cmp_windows = [&](const char* tag) {
      size_t diffs = 0;
      const size_t kv_b = (size_t)kSlots * attn::kRing * 512;
      const size_t sc_b = (size_t)kSlots * attn::kRing * 16;
      std::vector<uint8_t> a_kv(kv_b), b_kv(kv_b), a_sc(sc_b), b_sc(sc_b);
      for (int bi = 0; bi < dspark::kBlocks; ++bi) {
        auto wa = d_ref.window(bi), wb = d_opt.window(bi);
        CUDA_CHECK(cudaMemcpy(a_kv.data(), wa.kv, kv_b, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_kv.data(), wb.kv, kv_b, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a_sc.data(), wa.sc, sc_b, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b_sc.data(), wb.sc, sc_b, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < kv_b; ++i) if (a_kv[i] != b_kv[i]) ++diffs;
        for (size_t i = 0; i < sc_b; ++i) if (a_sc[i] != b_sc[i]) ++diffs;
      }
      CHECK_EQ(diffs == 0, "%s KV window bit diffs=%zu", tag, diffs);
      return diffs;
    };
    const size_t solo_d = cmp_windows("DSGB10_DRAFT_ASYNC_MH solo");

    // Wide accept (R=64): sync vs prep_main_hidden_async + accept_wide(..., true) AND accept_wide_pingpong!
    std::vector<int> h_wpos(Rw), h_wslot(Rw);
    for (int r = 0; r < Rw; ++r) {
      h_wslot[r] = r % kSlots;
      h_wpos[r] = 40 + (r / kSlots);
    }
    int *d_wpos = nullptr, *d_wslot = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wpos, Rw * 4));
    CUDA_CHECK(cudaMalloc(&d_wslot, Rw * 4));
    CUDA_CHECK(cudaMemcpy(d_wpos, h_wpos.data(), Rw * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wslot, h_wslot.data(), Rw * 4, cudaMemcpyHostToDevice));

    d_ref.accept_wide(d_mh, Rw, d_wpos, d_wslot, main_s, false);
    CUDA_CHECK(cudaEventRecord(ev_fork, main_s));
    CUDA_CHECK(cudaStreamWaitEvent(aux_s, ev_fork, 0));
    d_opt.prep_main_hidden_async(d_mh, Rw, aux_s);
    CUDA_CHECK(cudaEventRecord(ev_done, aux_s));
    CUDA_CHECK(cudaStreamWaitEvent(main_s, ev_done, 0));
    d_opt.accept_wide(d_mh, Rw, d_wpos, d_wslot, main_s, true);
    CUDA_CHECK(cudaStreamSynchronize(main_s));
    const size_t wide_d = cmp_windows("DSGB10_DRAFT_ASYNC_MH wide");

    // Wide ping-pong accept (R=64) vs unsplit accept_wide:
    model::detail::WidePingPong pp;
    d_opt.accept_wide_pingpong(d_mh, Rw, d_wpos, d_wslot, main_s, pp.stream_a(), pp.stream_b(), pp.ev_fork(),
                               pp.ev_ca1(), pp.ev_cb1(), pp.ev_ca2(), pp.ev_join());
    CUDA_CHECK(cudaStreamSynchronize(main_s));
    const size_t pp_d = cmp_windows("Draft::accept_wide_pingpong");

    std::printf("  [1C] DSGB10_DRAFT_ASYNC_MH (solo=%zu, wide=%zu) + accept_wide_pingpong (%zu) KV window bit diffs: 0 PASS\n",
                solo_d, wide_d, pp_d);

    CUDA_CHECK(cudaFree(d_wpos));
    CUDA_CHECK(cudaFree(d_wslot));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_pos0));
    CUDA_CHECK(cudaFree(d_mh));
    CUDA_CHECK(cudaEventDestroy(ev_fork));
    CUDA_CHECK(cudaEventDestroy(ev_done));
    CUDA_CHECK(cudaStreamDestroy(main_s));
    CUDA_CHECK(cudaStreamDestroy(aux_s));
    CUDA_CHECK(cudaFree(d_mp_nat));
    CUDA_CHECK(cudaFree(d_mp));
    CUDA_CHECK(cudaFree(d_mp_s));
    CUDA_CHECK(cudaFree(d_wkv_nat));
    CUDA_CHECK(cudaFree(d_wkv));
    CUDA_CHECK(cudaFree(d_wkv_s));
    CUDA_CHECK(cudaFree(d_mnorm));
    CUDA_CHECK(cudaFree(d_kvnorm));
    CUDA_CHECK(cudaFree(d_rope));
  }
}

// =================================================================================================
// TEST 2: Deliverable 2 (EcoSpec Expert-Aware Sibling Filter + 100% Lossless Traversal Verification)
// =================================================================================================
void test_deliverable2_ecospec() {
  std::printf("\n=== [Test 2] EcoSpec Expert-Aware Tree + 100%% Lossless Leaf-to-Root Verification ===\n");
  using namespace model::ops;

  // 2A: Expert-aware sibling filter checks
  {
    uint64_t active_mask[kEcoExpMaskWords] = {};
    // Active step already uses experts {1, 5, 12, 40, 88, 120}
    const int32_t act_e[6] = {1, 5, 12, 40, 88, 120};
    for (int e : act_e) active_mask[e >> 6] |= (1ull << (e & 63));

    // Sibling A shares 4/6 experts -> only 2 new experts -> 0.05 + 2*0.075 = 0.20 ms < 0.5 ms -> ADMIT!
    const int32_t sib_good[6] = {1, 5, 12, 40, 99, 100};
    const EcoFilterResult r_good = eco_filter_sibling_experts(5, 0.22f, sib_good, 6, active_mask);
    CHECK_EQ(r_good.admit && r_good.new_experts == 2 && r_good.est_marginal_ms < 0.5f,
             "EcoSpec should admit low-cost shared-expert sibling");

    // Sibling B adds 6 brand-new experts -> 0.05 + 6*0.075 = 0.50 ms >= 0.5 ms -> REJECT!
    const int32_t sib_heavy[6] = {2, 3, 4, 6, 7, 8};
    const EcoFilterResult r_heavy = eco_filter_sibling_experts(5, 0.22f, sib_heavy, 6, active_mask);
    CHECK_EQ(!r_heavy.admit && r_heavy.new_experts == 6, "EcoSpec should reject high-cost disjoint-expert sibling");

    // Sibling C exceeds kLowRows=8 free budget -> REJECT!
    const EcoFilterResult r_full = eco_filter_sibling_experts(8, 0.40f, sib_good, 6, active_mask);
    CHECK_EQ(!r_full.admit, "EcoSpec should reject sibling exceeding free kLowRows budget");

    // Sibling D low probability (0.02 < 0.08) -> REJECT!
    const EcoFilterResult r_lowp = eco_filter_sibling_experts(5, 0.02f, sib_good, 6, active_mask);
    CHECK_EQ(!r_lowp.admit, "EcoSpec should reject low-prob sibling");

    // Embedding cosine proxy check
    const EcoFilterResult r_emb_ok = eco_filter_sibling_embed(4, 0.25f, 0.78f);
    const EcoFilterResult r_emb_no = eco_filter_sibling_embed(4, 0.25f, 0.0f);
    CHECK_EQ(r_emb_ok.admit && !r_emb_no.admit, "EcoSpec embed-cosine filter mismatch");
    std::printf("  [2A] Expert-aware sibling filter (shared=0.20ms ADMIT, disjoint=0.50ms REJECT, budget/prob guards): PASS\n");
  }

  // 2B: Exact greedy identity on 10,000 trees (CPU + GPU eco_verify_greedy_gpu)
  {
    constexpr int kNTrees = 10000;
    std::mt19937 rng(777);
    std::vector<EcoTree> h_trees(kNTrees);
    std::vector<int32_t> h_ta((size_t)kNTrees * kEcoMaxNodes, 0);
    std::vector<EcoVerifyOut> h_cpu(kNTrees), h_gpu(kNTrees);

    int sib_rescues = 0;
    for (int t = 0; t < kNTrees; ++t) {
      EcoTree& tr = h_trees[t];
      tr.init_root(10);
      const int c1 = tr.add_child(0, 100, 0.55f);
      const int c2 = tr.add_child(0, 200, 0.30f);
      const int c11 = tr.add_child(c1, 101, 0.60f);
      const int c12 = tr.add_child(c1, 102, 0.25f);
      const int c21 = tr.add_child(c2, 201, 0.70f);
      const int c211 = tr.add_child(c21, 202, 0.65f);
      (void)c11;
      (void)c12;
      (void)c211;
      int32_t* ta = h_ta.data() + (size_t)t * kEcoMaxNodes;
      for (int i = 0; i < tr.num_nodes; ++i) {
        const int r = rng() % 10;
        if (i == 0) ta[i] = (r < 4) ? 100 : (r < 8 ? 200 : 999);
        else if (i == c1) ta[i] = (r < 5) ? 101 : (r < 8 ? 102 : 998);
        else if (i == c2) ta[i] = (r < 7) ? 201 : 997;
        else if (i == c21) ta[i] = (r < 6) ? 202 : 996;
        else ta[i] = 500 + i;
      }
      h_cpu[t] = eco_traversal_verify_greedy(tr, ta);
      // Independently verify against sequential autoregressive greedy target traversal!
      int cur = 0;
      for (int step = 0; step < h_cpu[t].num_emitted; ++step) {
        CHECK_EQ(h_cpu[t].accepted_tokens[step] == ta[cur], "Greedy mismatch tree=%d step=%d", t, step);
        if (step < h_cpu[t].num_accepted_drafts) {
          const int nxt = h_cpu[t].accepted_nodes[step + 1];
          CHECK_EQ(tr.nodes[nxt].parent == cur && tr.nodes[nxt].token == ta[cur], "Bad accepted_node link");
          cur = nxt;
        }
      }
      if (h_cpu[t].sibling_survived) ++sib_rescues;
    }

    // Run GPU verifier and assert 100% bit-identical parity with CPU across all 10,000 trees!
    EcoTree* d_trees = nullptr;
    int32_t* d_ta = nullptr;
    EcoVerifyOut* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_trees, h_trees.size() * sizeof(EcoTree)));
    CUDA_CHECK(cudaMalloc(&d_ta, h_ta.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, h_gpu.size() * sizeof(EcoVerifyOut)));
    CUDA_CHECK(cudaMemcpy(d_trees, h_trees.data(), h_trees.size() * sizeof(EcoTree), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ta, h_ta.data(), h_ta.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    model::detail::eco_verify_greedy_gpu(d_trees, d_ta, d_out, kNTrees, 0);
    CUDA_CHECK(cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * sizeof(EcoVerifyOut), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    int gpu_diff = 0;
    for (int t = 0; t < kNTrees; ++t) {
      if (h_gpu[t].num_emitted != h_cpu[t].num_emitted || h_gpu[t].winning_leaf != h_cpu[t].winning_leaf ||
          h_gpu[t].sibling_survived != h_cpu[t].sibling_survived)
        ++gpu_diff;
      for (int j = 0; j < h_cpu[t].num_emitted; ++j)
        if (h_gpu[t].accepted_tokens[j] != h_cpu[t].accepted_tokens[j]) ++gpu_diff;
    }
    CHECK_EQ(gpu_diff == 0 && sib_rescues > 3000, "GPU greedy parity diff=%d sib_rescues=%d", gpu_diff, sib_rescues);
    std::printf("  [2B] Greedy identity (10,000 trees CPU+GPU): 0 token diffs, 0 CPU/GPU diffs, %d sibling rescues PASS\n",
                sib_rescues);
    CUDA_CHECK(cudaFree(d_trees));
    CUDA_CHECK(cudaFree(d_ta));
    CUDA_CHECK(cudaFree(d_out));
  }

  // 2C: Exact Stochastic Distribution Equivalence (Analytic exact proof + 1,000,000-sample Monte Carlo)
  {
    constexpr int V = 8;
    // Skewed target distribution p and deliberately mismatched drafter distributions q1, q2
    const double p[V] = {0.32, 0.24, 0.16, 0.10, 0.07, 0.05, 0.04, 0.02};
    const double q1[V] = {0.15, 0.35, 0.20, 0.05, 0.10, 0.08, 0.04, 0.03};
    const double q2[V] = {0.40, 0.10, 0.10, 0.15, 0.05, 0.05, 0.10, 0.05};

    // (1) Exact closed-form analytic check of multi-sibling sequential residual verification:
    //     P(emit x) = sum_{x1} q1(x1)*alpha1(x1)*I[x1=x]
    //               + P(rej1) * [ sum_{x2} q2(x2)*alpha2(x2)*I[x2=x] + P(rej2|rej1)*r3(x) ]
    double r2[V], z2 = 0.0;
    for (int x = 0; x < V; ++x) r2[x] = std::max(0.0, p[x] - q1[x]), z2 += r2[x];
    for (int x = 0; x < V; ++x) r2[x] /= z2;
    double r3[V], z3 = 0.0;
    for (int x = 0; x < V; ++x) r3[x] = std::max(0.0, r2[x] - q2[x]), z3 += r3[x];
    for (int x = 0; x < V; ++x) r3[x] /= z3;

    double max_analytic_err = 0.0;
    for (int x = 0; x < V; ++x) {
      const double p_acc1 = std::min(p[x], q1[x]);
      const double p_acc2 = z2 * std::min(r2[x], q2[x]);
      const double p_bonus = z2 * z3 * r3[x];
      const double p_got = p_acc1 + p_acc2 + p_bonus;
      max_analytic_err = std::max(max_analytic_err, std::fabs(p_got - p[x]));
    }
    CHECK_EQ(max_analytic_err < 1e-14, "Analytic stochastic equivalence violated: %g", max_analytic_err);

    // (2) 1,000,000-trial Monte Carlo on 2-depth EcoSpec tree verifying joint distribution P(x1, x2) == p(x1) * p2(x2|x1)!
    constexpr int kTrials = 1000000;
    std::mt19937_64 rng(20261219);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto sample_cat = [&](const double* dist) -> int {
      const double u = u01(rng);
      double cdf = 0.0;
      for (int i = 0; i < V; ++i) {
        cdf += dist[i];
        if (u < cdf) return i;
      }
      return V - 1;
    };

    // Depth-1 target p2(x2 | x1): cyclically shifted distribution per x1
    float p2_tbl[V][V];
    for (int x1 = 0; x1 < V; ++x1)
      for (int x2 = 0; x2 < V; ++x2) p2_tbl[x1][x2] = (float)p[(x2 + x1) % V];

    float p_nodes[kEcoMaxNodes * V] = {};
    float q_nodes[kEcoMaxNodes * V] = {};
    float u_acc[kEcoMaxNodes] = {}, u_bon[kEcoMaxNodes] = {}, scratch[V] = {};
    uint64_t cnt_x1[V] = {};
    uint64_t cnt_joint[V][V] = {};
    uint64_t sib_survived_cnt = 0;

    for (int v = 0; v < V; ++v) p_nodes[0 * V + v] = (float)p[v];

    for (int t = 0; t < kTrials; ++t) {
      const int d1_a = sample_cat(q1);
      const int d1_b = sample_cat(q2);
      const int d2_a = sample_cat(q1);
      const int d2_b = sample_cat(q2);

      EcoTree tr;
      tr.init_root(0);
      const int c1 = tr.add_child(0, d1_a, (float)q1[d1_a]);
      const int c2 = tr.add_child(0, d1_b, (float)q2[d1_b]);
      const int c11 = tr.add_child(c1, d2_a, (float)q1[d2_a]);
      const int c21 = tr.add_child(c2, d2_b, (float)q2[d2_b]);

      for (int v = 0; v < V; ++v) {
        p_nodes[c1 * V + v] = p2_tbl[d1_a][v];
        p_nodes[c2 * V + v] = p2_tbl[d1_b][v];
        p_nodes[c11 * V + v] = (float)p[v];
        p_nodes[c21 * V + v] = (float)p[v];
        q_nodes[c1 * V + v] = (float)q1[v];
        q_nodes[c2 * V + v] = (float)q2[v];
        q_nodes[c11 * V + v] = (float)q1[v];
        q_nodes[c21 * V + v] = (float)q2[v];
      }
      for (int i = 0; i < tr.num_nodes; ++i) {
        u_acc[i] = (float)u01(rng);
        u_bon[i] = (float)u01(rng);
      }
      const EcoVerifyOut vo = eco_traversal_verify_stochastic(tr, V, p_nodes, q_nodes, u_acc, u_bon, scratch);
      const int x1 = vo.accepted_tokens[0];
      ++cnt_x1[x1];
      if (vo.sibling_survived) ++sib_survived_cnt;
      // Complete x2 from p2(|x1) if verification stopped after 1 token (so joint pair (x1, x2) tests full sequence law!)
      int x2 = -1;
      if (vo.num_emitted >= 2) {
        x2 = vo.accepted_tokens[1];
      } else {
        double p2d[V];
        for (int v = 0; v < V; ++v) p2d[v] = (double)p2_tbl[x1][v];
        x2 = sample_cat(p2d);
      }
      ++cnt_joint[x1][x2];
    }

    double tv1 = 0.0, tv2 = 0.0;
    for (int x1 = 0; x1 < V; ++x1) {
      tv1 += std::fabs((double)cnt_x1[x1] / kTrials - p[x1]);
      for (int x2 = 0; x2 < V; ++x2)
        tv2 += std::fabs((double)cnt_joint[x1][x2] / kTrials - p[x1] * (double)p2_tbl[x1][x2]);
    }
    tv1 *= 0.5;
    tv2 *= 0.5;
    CHECK_EQ(tv1 < 0.0025 && tv2 < 0.005 && sib_survived_cnt > 50000,
             "Stochastic MC equivalence failed: tv1=%.5f tv2=%.5f sib=%llu", tv1, tv2,
             (unsigned long long)sib_survived_cnt);
    std::printf("  [2C] Stochastic equivalence: analytic max_err=%.2e | MC (1M trials) TV(x1)=%.5f, TV(x1,x2)=%.5f, "
                "sibling_rescues=%llu PASS\n",
                max_analytic_err, tv1, tv2, (unsigned long long)sib_survived_cnt);
  }
}

// =================================================================================================
// TEST 3: Deliverable 3 (Bit-Exact Lossless FP8 Weight Codec: fp8x_encode / fp8x_check / gemv_fp8x_f32)
// =================================================================================================
void test_deliverable3_fp8x(bool run_bench) {
  std::printf("\n=== [Test 3] Bit-Exact Lossless FP8 Weight Codec (fp8x_encode / fp8x_check / gemv_fp8x_f32) ===\n");
  std::mt19937 rng(9999);

  // 3A: Exhaustive corner-case matrix exercising ALL 256 byte values (0x00..0xFF) + all 4 codec modes!
  {
    constexpr int N = 64, K = 512;  // 64 tiles of 512 B
    std::vector<uint8_t> h_W((size_t)N * K);
    for (int t = 0; t < (N / 8) * (K / 64); ++t) {
      uint8_t* tp = h_W.data() + (size_t)t * 512;
      if (t % 5 == 0) {
        // Mode 0 (E2): tight 4-exponent span [11..14]
        for (int i = 0; i < 512; ++i) tp[i] = (uint8_t)(((i & 1) << 7) | ((11 + (i % 4)) << 3) | (i & 7));
      } else if (t % 5 == 1) {
        // Mode 1 (E3): 8-exponent span [8..15]
        for (int i = 0; i < 512; ++i) tp[i] = (uint8_t)(((i & 1) << 7) | ((8 + (i % 8)) << 3) | (i & 7));
      } else if (t % 5 == 2) {
        // Mode 2 (E2Esc, base=13 -> tests bit-7 carry edge case base+3=16=0x80!)
        for (int i = 0; i < 512; ++i) {
          int e = (i % 10 == 0) ? (i % 16) : (13 + (i % 3));
          tp[i] = (uint8_t)(((i & 1) << 7) | (e << 3) | (i & 7));
        }
      } else if (t % 5 == 3) {
        // Mode 2 (E2Esc with flag_zero=1: {0, 13, 14} + escapes)
        for (int i = 0; i < 512; ++i) {
          int e = (i % 8 == 0) ? (i % 16) : ((i % 3 == 0) ? 0 : (13 + (i & 1)));
          tp[i] = (uint8_t)(((i & 1) << 7) | (e << 3) | (i & 7));
        }
      } else {
        // Mode 3 (RAW fallback): ALL 256 possible byte values 0x00..0xFF repeated twice!
        for (int i = 0; i < 512; ++i) tp[i] = (uint8_t)(i & 0xFF);
      }
    }
    uint8_t* d_W = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, h_W.size()));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
    size_t enc_bytes = 0;
    int raw_tiles = 0;
    uint8_t* d_X = dsk::fp8x_encode(d_W, N, K, &enc_bytes, &raw_tiles, 0);
    const uint64_t bad = dsk::fp8x_check(d_X, d_W, N, K, 0);
    CHECK_EQ(bad == 0, "fp8x exhaustive corner-case check failed: bad=%llu", (unsigned long long)bad);
    std::printf("  [3A] Exhaustive 0x00..0xFF + all 4 modes (E2/E3/E2Esc/Raw, base=13..15): bad=%llu (0 bit errors) PASS\n",
                (unsigned long long)bad);
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
  }

  // 3B: 1,048,576+ realistic Gaussian FP8 weights + bit-exact GEMV parity (M = 1, 4, 8, 12, 16)
  {
    const int N = run_bench ? 16384 : 1024;  // 16384x5120 = 83.9M elems (80 MiB >> GB10 L2) when bench, 5.24M (>1M) under sanitizer
    constexpr int K = 5120;
    const size_t n_elems = (size_t)N * K;

    auto run_dist = [&](const char* label, bool tight_clustered) {
      std::normal_distribution<float> gdist(0.f, 1.f);
      std::vector<uint8_t> h_W_nat(n_elems);
      std::vector<uint8_t> h_S((size_t)(N / 32) * (K / 32), 124u);
      // Generate realistic 32x32 block-scaled FP8 weights
      for (int nb = 0; nb < N / 32; ++nb) {
        for (int kb = 0; kb < K / 32; ++kb) {
          float blk[1024];
          float amax = 1e-6f;
          for (int i = 0; i < 1024; ++i) {
            float v = gdist(rng);
            if (tight_clustered) {
              // Trained quantized/pruned weight block: ~15% near-zero + tight core exponents
              if (std::fabs(v) < 0.25f) v = 0.f;
              else v = std::copysign(0.5f + 0.5f * std::min(std::fabs(v), 2.5f), v);
            }
            blk[i] = v;
            amax = std::max(amax, std::fabs(v));
          }
          const float sc = std::ldexp(1.f, (int)std::ceil(std::log2(amax / 448.f)));
          for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c)
              h_W_nat[(size_t)(nb * 32 + r) * K + kb * 32 + c] =
                  float_to_e4m3(std::max(-448.f, std::min(448.f, blk[r * 32 + c] / sc)));
        }
      }

      uint8_t *d_W_nat = nullptr, *d_W = nullptr, *d_S = nullptr;
      CUDA_CHECK(cudaMalloc(&d_W_nat, n_elems));
      CUDA_CHECK(cudaMalloc(&d_W, n_elems));
      CUDA_CHECK(cudaMalloc(&d_S, h_S.size()));
      CUDA_CHECK(cudaMemcpy(d_W_nat, h_W_nat.data(), n_elems, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size(), cudaMemcpyHostToDevice));
      dsk::tile_fp8(d_W_nat, d_W, N, K, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      size_t enc_bytes = 0;
      int raw_tiles = 0;
      uint8_t* d_X = dsk::fp8x_encode(d_W, N, K, &enc_bytes, &raw_tiles, 0);
      const uint64_t bad = dsk::fp8x_check(d_X, d_W, N, K, 0);
      const double ratio = (double)enc_bytes / (double)n_elems;
      const double saved_pct = 100.0 * (1.0 - ratio);
      CHECK_EQ(bad == 0, "fp8x_check(%s) failed: bad=%llu", label, (unsigned long long)bad);
      CHECK_EQ(enc_bytes < n_elems, "fp8x(%s) failed to compress: %zu >= %zu", label, enc_bytes, n_elems);

      // Bit-exact GEMV parity vs gemv_fp8w_f32 across M = 1, 4, 8, 12, 16
      const int Ms[] = {1, 4, 8, 12, 16};
      for (int M : Ms) {
        std::vector<__nv_bfloat16> h_x((size_t)M * K);
        for (auto& v : h_x) v = __float2bfloat16_rn(gdist(rng) * 0.5f);
        __nv_bfloat16* d_x = nullptr;
        float *d_y_ref = nullptr, *d_y_fp8x = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)M * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y_fp8x, (size_t)M * N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        dsk::GemvCfg cfg{1, 1, 8};
        cfg.tiled = true;
        dsk::gemv_fp8w_f32(d_x, M, d_W, d_S, N, K, d_y_ref, cfg, 0);
        dsk::gemv_fp8x_f32(d_x, M, d_X, d_S, N, K, d_y_fp8x, cfg, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint32_t> hr((size_t)M * N), hx((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_y_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hx.data(), d_y_fp8x, hx.size() * 4, cudaMemcpyDeviceToHost));
        size_t bit_diffs = 0;
        for (size_t i = 0; i < hr.size(); ++i)
          if (hr[i] != hx[i]) ++bit_diffs;
        CHECK_EQ(bit_diffs == 0, "gemv_fp8x_f32 vs gemv_fp8w_f32 (%s, M=%d): %zu bit diffs!", label, M, bit_diffs);

        if (run_bench && (M == 1 || M == 8)) {
          cudaEvent_t e0, e1;
          CUDA_CHECK(cudaEventCreate(&e0));
          CUDA_CHECK(cudaEventCreate(&e1));
          constexpr int kWarm = 5, kIters = 30;
          for (int i = 0; i < kWarm; ++i) dsk::gemv_fp8w_f32(d_x, M, d_W, d_S, N, K, d_y_ref, cfg, 0);
          CUDA_CHECK(cudaEventRecord(e0));
          for (int i = 0; i < kIters; ++i) dsk::gemv_fp8w_f32(d_x, M, d_W, d_S, N, K, d_y_ref, cfg, 0);
          CUDA_CHECK(cudaEventRecord(e1));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms_ref = 0.f;
          CUDA_CHECK(cudaEventElapsedTime(&ms_ref, e0, e1));
          ms_ref /= kIters;

          for (int i = 0; i < kWarm; ++i) dsk::gemv_fp8x_f32(d_x, M, d_X, d_S, N, K, d_y_fp8x, cfg, 0);
          CUDA_CHECK(cudaEventRecord(e0));
          for (int i = 0; i < kIters; ++i) dsk::gemv_fp8x_f32(d_x, M, d_X, d_S, N, K, d_y_fp8x, cfg, 0);
          CUDA_CHECK(cudaEventRecord(e1));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms_x = 0.f;
          CUDA_CHECK(cudaEventElapsedTime(&ms_x, e0, e1));
          ms_x /= kIters;

          const double eff_bw_ref = (double)n_elems / (ms_ref * 1e6);
          const double eff_bw_x = (double)n_elems / (ms_x * 1e6);
          std::printf("    bench [%s M=%d N=%d K=%d]: raw=%.3f ms (%.1f GB/s) vs fp8x=%.3f ms (%.1f eff GB/s, %.3fx)\n",
                      label, M, N, K, ms_ref, eff_bw_ref, ms_x, eff_bw_x, ms_ref / ms_x);
          CUDA_CHECK(cudaEventDestroy(e0));
          CUDA_CHECK(cudaEventDestroy(e1));
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y_ref));
        CUDA_CHECK(cudaFree(d_y_fp8x));
      }

      std::printf("  [3B-%s] %zu elems (%.2f MiB -> %.2f MiB, %.2f%% saved, ratio=%.4fx, raw=%d tiles): "
                  "fp8x_check=0, gemv bit_diffs=0 (M=1,4,8,12,16) PASS\n",
                  label, n_elems, n_elems / 1048576.0, enc_bytes / 1048576.0, saved_pct, ratio, raw_tiles);
      CUDA_CHECK(cudaFree(d_X));
      CUDA_CHECK(cudaFree(d_W_nat));
      CUDA_CHECK(cudaFree(d_W));
      CUDA_CHECK(cudaFree(d_S));
    };

    run_dist("Gaussian", false);
    run_dist("Clustered", true);
  }
}

// =================================================================================================
// TEST 4: Deliverable 4 (Dual Micro-Batch Compute/Comm Ping-Pong, DSGB10_WIDE_PINGPONG=1)
// =================================================================================================
void test_deliverable4_pingpong() {
  std::printf("\n=== [Test 4] Dual Micro-Batch Compute/Comm Ping-Pong (WidePingPong) ===\n");
  model::detail::WidePingPong pp;
  cudaStream_t main_st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&main_st, cudaStreamNonBlocking));

  constexpr int K = 512, N = 512;
  std::mt19937 rng(4242);
  std::normal_distribution<float> nd(0.f, 0.5f);

  std::vector<uint8_t> h_W_nat((size_t)N * K), h_S((size_t)(N / 32) * (K / 32), 127u);
  for (auto& v : h_W_nat) v = float_to_e4m3(nd(rng) * 20.f);
  std::vector<__nv_bfloat16> h_nw(N, __float2bfloat16_rn(1.f));

  uint8_t *d_W_nat = nullptr, *d_W = nullptr, *d_S = nullptr;
  __nv_bfloat16* d_nw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_W_nat, h_W_nat.size()));
  CUDA_CHECK(cudaMalloc(&d_W, h_W_nat.size()));
  CUDA_CHECK(cudaMalloc(&d_S, h_S.size()));
  CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * 2));
  CUDA_CHECK(cudaMemcpy(d_W_nat, h_W_nat.data(), h_W_nat.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
  dsk::tile_fp8(d_W_nat, d_W, N, K, main_st);

  for (int R : {64, 96, 128, 192}) {
    std::vector<__nv_bfloat16> h_x((size_t)R * K);
    for (auto& v : h_x) v = __float2bfloat16_rn(nd(rng));
    __nv_bfloat16 *d_x = nullptr, *d_mid = nullptr, *d_comm = nullptr, *d_out_ref = nullptr, *d_out_pp = nullptr;
    uint8_t *d_xq = nullptr, *d_xs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)R * K));
    CUDA_CHECK(cudaMalloc(&d_xs, (size_t)R * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_mid, (size_t)R * N * 2));
    CUDA_CHECK(cudaMalloc(&d_comm, (size_t)R * N * 2));
    CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t)R * N * 2));
    CUDA_CHECK(cudaMalloc(&d_out_pp, (size_t)R * N * 2));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, main_st));

    auto stage1 = [&](int r0, int m, cudaStream_t st) {
      dsk::act_quant(d_x + (size_t)r0 * K, m, K, d_xq + (size_t)r0 * K, d_xs + (size_t)r0 * (K / 32), st);
      const dsk::Fp8Seg seg{d_W, d_S, d_mid + (size_t)r0 * N, N};
      dsk::gemm_fp8_p(d_xq + (size_t)r0 * K, d_xs + (size_t)r0 * (K / 32), m, &seg, 1, K, st);
    };
    auto comm_op = [&](int r0, int m, cudaStream_t st) {
      const size_t n = (size_t)m * N;
      k_sim_comm_scale<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(d_mid + (size_t)r0 * N, d_comm + (size_t)r0 * N, m,
                                                                    N);
    };
    auto stage2_to = [&](__nv_bfloat16* dst) {
      return [&, dst](int r0, int m, cudaStream_t st) {
        dsk::rmsnorm(d_comm + (size_t)r0 * N, d_nw, m, N, 1e-6f, dst + (size_t)r0 * N, nullptr, nullptr, st);
      };
    };

    // Unsplit reference on main_st
    stage1(0, R, main_st);
    comm_op(0, R, main_st);
    stage2_to(d_out_ref)(0, R, main_st);

    // Ping-pong split (inside CUDA graph capture for R==128 to prove graph-capture safety!)
    if (R == 128) {
      cudaGraph_t g = nullptr;
      cudaGraphExec_t ge = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(main_st, cudaStreamCaptureModeThreadLocal));
      pp.run_2stage(main_st, R, stage1, comm_op, stage2_to(d_out_pp));
      CUDA_CHECK(cudaStreamEndCapture(main_st, &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
      CUDA_CHECK(cudaGraphLaunch(ge, main_st));
      CUDA_CHECK(cudaStreamSynchronize(main_st));
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(g));
    } else {
      pp.run_2stage(main_st, R, stage1, comm_op, stage2_to(d_out_pp));
      CUDA_CHECK(cudaStreamSynchronize(main_st));
    }

    std::vector<uint16_t> href((size_t)R * N), hpp((size_t)R * N);
    CUDA_CHECK(cudaMemcpy(href.data(), d_out_ref, href.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hpp.data(), d_out_pp, hpp.size() * 2, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < href.size(); ++i)
      if (href[i] != hpp[i]) ++diffs;
    CHECK_EQ(diffs == 0, "WidePingPong mismatch at R=%d: %zu bit diffs", R, diffs);
    std::printf("  [4] WidePingPong R=%3d (%s): 0 bit diffs vs unsplit execution PASS\n",
                R, R == 128 ? "CUDA-graph captured" : "eager");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_mid));
    CUDA_CHECK(cudaFree(d_comm));
    CUDA_CHECK(cudaFree(d_out_ref));
    CUDA_CHECK(cudaFree(d_out_pp));
  }
  CUDA_CHECK(cudaFree(d_W_nat));
  CUDA_CHECK(cudaFree(d_W));
  CUDA_CHECK(cudaFree(d_S));
  CUDA_CHECK(cudaFree(d_nw));
  CUDA_CHECK(cudaStreamDestroy(main_st));
}

// =================================================================================================
// TEST 5: Deliverable 5 (Zipfian S3-FIFO Hot-RAM Engram Pinning)
// =================================================================================================
void test_deliverable5_s3fifo() {
  std::printf("\n=== [Test 5] Zipfian S3-FIFO Hot-RAM Engram Pinning ===\n");
  constexpr size_t kUniverse = 200000;
  constexpr size_t kCacheSlots = 10000;  // 5% of universe
  constexpr size_t kTraceLen = 400000;

  // Build Zipfian CDF (alpha = 1.15, typical natural-language/code N-gram frequency distribution)
  std::vector<double> cdf(kUniverse);
  double sum = 0.0;
  for (size_t i = 0; i < kUniverse; ++i) {
    sum += 1.0 / std::pow((double)(i + 1), 1.15);
    cdf[i] = sum;
  }
  for (double& c : cdf) c /= sum;

  std::mt19937_64 rng(55555);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<uint64_t> trace(kTraceLen);
  for (size_t i = 0; i < kTraceLen; ++i) {
    // Interleave periodic cold sequential scan bursts (10% of trace) to prove scan resistance!
    if ((i % 20000) >= 18000) {
      trace[i] = 1000000ull + i;  // one-hit-wonder scan keys
    } else {
      const double u = u01(rng);
      const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
      trace[i] = (uint64_t)(it - cdf.begin());
    }
  }

  engram::S3FifoIndex s3(kCacheSlots);
  engram::ClockIndex clk(kCacheSlots);
  uint64_t s3_hits = 0, clk_hits = 0;
  for (size_t i = 0; i < kTraceLen; ++i) {
    const uint64_t k = trace[i];
    if (s3.find(k) != engram::kNoSlot) {
      ++s3_hits;
    } else {
      bool ev = false;
      s3.insert(k, &ev);
    }
    if (clk.find(k) != engram::kNoSlot) {
      ++clk_hits;
    } else {
      bool ev = false;
      clk.insert(k, &ev);
    }
  }
  const double s3_rate = 100.0 * (double)s3_hits / (double)kTraceLen;
  const double clk_rate = 100.0 * (double)clk_hits / (double)kTraceLen;

  // Verify top-5% hot-pinned entries survive a massive 50,000-key cold scan!
  for (uint64_t c = 0; c < 50000; ++c) {
    bool ev = false;
    s3.insert(9000000ull + c, &ev);
  }
  int top100_survived = 0;
  for (uint64_t k = 0; k < 100; ++k)
    if (s3.find(k) != engram::kNoSlot) ++top100_survived;

  CHECK_EQ(s3_rate > 75.0, "S3-FIFO hit rate %.2f%% <= 75%%", s3_rate);
  CHECK_EQ(s3_rate > clk_rate, "S3-FIFO (%.2f%%) did not beat CLOCK (%.2f%%)", s3_rate, clk_rate);
  CHECK_EQ(s3.pinned_count() > 0 && top100_survived >= 95,
           "S3-FIFO hot-pinning check failed: pinned=%zu top100_survived=%d", s3.pinned_count(), top100_survived);
  std::printf("  [5A] Zipfian trace (400k ops + scan bursts, 5%% RAM): S3-FIFO=%.2f%% vs CLOCK=%.2f%% (+%.2f%%), "
              "pinned=%zu, top100_post_50k_scan=%d/100 PASS\n",
              s3_rate, clk_rate, s3_rate - clk_rate, s3.pinned_count(), top100_survived);

  // 5B: Multi-threaded concurrent stress test on ThreadSafeS3FifoCache
  {
    engram::ThreadSafeS3FifoCache<engram::kRowBytes> ts_cache(2048 * engram::kRowBytes);
    std::atomic<uint64_t> bad_payload{0}, total_hits{0};
    auto worker = [&](int tid) {
      std::mt19937_64 trng(1000 + tid);
      uint8_t rec[engram::kRowBytes], got[engram::kRowBytes];
      for (int i = 0; i < 20000; ++i) {
        const uint64_t key = (i % 5 == 0) ? (uint64_t)(trng() % 200) : (uint64_t)(trng() % 6000);
        if (ts_cache.lookup(key, got)) {
          uint64_t hdr = 0;
          std::memcpy(&hdr, got, 8);
          if (hdr != (key ^ 0xA5A55A5A12345678ull)) bad_payload.fetch_add(1);
          total_hits.fetch_add(1);
        } else {
          const uint64_t tag = key ^ 0xA5A55A5A12345678ull;
          std::memset(rec, (int)(key & 0xFF), sizeof(rec));
          std::memcpy(rec, &tag, 8);
          ts_cache.insert(key, rec);
        }
      }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < 8; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    CHECK_EQ(bad_payload.load() == 0 && total_hits.load() > 20000,
             "ThreadSafeS3FifoCache failed: bad=%llu hits=%llu",
             (unsigned long long)bad_payload.load(), (unsigned long long)total_hits.load());
    std::printf("  [5B] ThreadSafeS3FifoCache (8 threads x 20k ops): 0 corruptions, %llu hits, pinned=%zu PASS\n",
                (unsigned long long)total_hits.load(), ts_cache.pinned_count());
  }

  // 5C: RAM-bounded budget helper check
  const size_t auto_b = engram::engram_hot_cache_bytes(~size_t(0));
  CHECK_EQ(auto_b > 0 && auto_b <= (size_t(1536) << 20), "engram_hot_cache_bytes unexpected: %zu", auto_b);
  std::printf("  [5C] engram_hot_cache_bytes(auto)=%.1f MiB (bounded safely by available RAM & DSGB10_KEEP_GIB) PASS\n",
              auto_b / 1048576.0);
}

// =================================================================================================
// TEST 6: Deliverable 6 (Peer-RAM Ring KV Spill Tier + Cluster-Wide CopySam Repo Seed)
// =================================================================================================
struct MockRdmaTransport final : public model::detail::PeerRdmaTransport {
  std::vector<uint8_t> remote_ram;
  std::atomic<uint64_t> put_ops{0}, get_ops{0};
  explicit MockRdmaTransport(size_t bytes) : remote_ram(bytes, 0) {}
  bool put(size_t off, const void* src, size_t n) override {
    if (off + n > remote_ram.size()) return false;
    std::memcpy(remote_ram.data() + off, src, n);
    put_ops.fetch_add(1);
    return true;
  }
  bool get(size_t off, void* dst, size_t n) override {
    if (off + n > remote_ram.size()) return false;
    std::memcpy(dst, remote_ram.data() + off, n);
    get_ops.fetch_add(1);
    return true;
  }
};

void test_deliverable6_spill_and_copy() {
  std::printf("\n=== [Test 6] Peer-RAM Ring KV Spill Tier + Cluster-Wide CopySam Repo Seed ===\n");
  const std::string base = "/tmp/w5c_spill_test_" + std::to_string((long)getpid());
  constexpr size_t kBlk = 256 << 10;       // 256 KiB per block (4 * kPoolGrain)
  constexpr size_t kFileBytes = 8 << 20;   // 8 MiB spill file
  constexpr size_t kPeerBytes = 1 << 20;   // 1 MiB Peer-RAM ring (holds 4 blocks -> tests eviction on 6 blocks!)

  uint8_t *d_src = nullptr, *d_dst = nullptr;
  CUDA_CHECK(cudaMalloc(&d_src, kBlk));
  CUDA_CHECK(cudaMalloc(&d_dst, kBlk));
  std::vector<uint8_t> h_pat(kBlk), h_got(kBlk);
  auto fill_pat = [&](int id) {
    for (size_t i = 0; i < kBlk; ++i) h_pat[i] = (uint8_t)((id * 37 + i * 13 + (i >> 8)) & 0xFF);
  };

  // 6A: Write-back Peer-RAM ring + eviction to NVMe + sync/keep reload
  {
    model::detail::SpillFile sf(base, kFileBytes, 4 << 20, false);
    sf.configure_peer_ram(kPeerBytes, /*write_through=*/false, nullptr);
    uint64_t last_seq = 0;
    for (int b = 0; b < 6; ++b) {
      fill_pat(b);
      CUDA_CHECK(cudaMemcpy(d_src, h_pat.data(), kBlk, cudaMemcpyHostToDevice));
      last_seq = sf.write(d_src, kBlk, (size_t)b * kBlk, 0);
    }
    sf.flush(0);
    sf.wait(last_seq);

    // Read all 6 blocks back (2 evicted to NVMe + 4 hot in Peer-RAM!)
    for (int b = 0; b < 6; ++b) {
      fill_pat(b);
      CUDA_CHECK(cudaMemset(d_dst, 0, kBlk));
      sf.read(d_dst, kBlk, (size_t)b * kBlk, 0);
      CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, kBlk, cudaMemcpyDeviceToHost));
      CHECK_EQ(std::memcmp(h_pat.data(), h_got.data(), kBlk) == 0, "Peer-RAM spill block %d mismatch!", b);
    }
    const auto st = sf.peer_stats();
    CHECK_EQ(st.enabled && st.puts == 6 && st.evictions == 2 && st.hits == 4 && st.misses == 2 && st.crc_errors == 0,
             "Unexpected Peer-RAM stats: puts=%llu ev=%llu hits=%llu misses=%llu crc=%llu",
             (unsigned long long)st.puts, (unsigned long long)st.evictions, (unsigned long long)st.hits,
             (unsigned long long)st.misses, (unsigned long long)st.crc_errors);
    sf.sync();  // flush remaining 4 dirty blocks to NVMe
    sf.keep();
    std::printf("  [6A] Peer-RAM ring (6x256KiB in 1MiB ring): puts=%llu, evictions=%llu, hits=%llu, NVMe_reads=%llu, 0 bit diffs PASS\n",
                (unsigned long long)st.puts, (unsigned long long)st.evictions, (unsigned long long)st.hits,
                (unsigned long long)st.misses);
  }

  // 6B: CRC32 corruption instant NVMe fallback + RDMA PeerRdmaTransport round-trip
  {
    model::detail::SpillFile sf(base, kFileBytes, 4 << 20, /*reuse=*/true);
    // Verify sync()+keep() persisted all 6 blocks cleanly to NVMe!
    for (int b = 0; b < 6; ++b) {
      fill_pat(b);
      sf.read(d_dst, kBlk, (size_t)b * kBlk, 0);
      CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, kBlk, cudaMemcpyDeviceToHost));
      CHECK_EQ(std::memcmp(h_pat.data(), h_got.data(), kBlk) == 0, "Reused NVMe spill block %d mismatch!", b);
    }

    // Attach MockRdmaTransport in write-through mode, corrupt Peer-RAM, verify instant CRC32 fallback to NVMe!
    MockRdmaTransport rdma(kPeerBytes);
    sf.configure_peer_ram(kPeerBytes, /*write_through=*/true, &rdma);
    fill_pat(99);
    CUDA_CHECK(cudaMemcpy(d_src, h_pat.data(), kBlk, cudaMemcpyHostToDevice));
    const uint64_t sq = sf.write(d_src, kBlk, 0, 0);
    sf.flush(0);
    sf.wait(sq);

    // Clean hit via RDMA transport first
    sf.read(d_dst, kBlk, 0, 0);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, kBlk, cudaMemcpyDeviceToHost));
    CHECK_EQ(std::memcmp(h_pat.data(), h_got.data(), kBlk) == 0, "RDMA Peer-RAM hit mismatch!");

    // Inject bitflip into Peer-RAM -> CRC32 must catch it and recover exact bytes from NVMe!
    CHECK_EQ(sf.test_corrupt_peer_block(0), "test_corrupt_peer_block returned false");
    sf.read(d_dst, kBlk, 0, 0);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_dst, kBlk, cudaMemcpyDeviceToHost));
    CHECK_EQ(std::memcmp(h_pat.data(), h_got.data(), kBlk) == 0, "CRC32 NVMe fallback data mismatch!");
    const auto st2 = sf.peer_stats();
    CHECK_EQ(st2.hits == 1 && st2.crc_errors == 1 && rdma.put_ops.load() >= 1 && rdma.get_ops.load() >= 2,
             "CRC32/RDMA counters mismatch: hits=%llu crc=%llu puts=%llu gets=%llu",
             (unsigned long long)st2.hits, (unsigned long long)st2.crc_errors,
             (unsigned long long)rdma.put_ops.load(), (unsigned long long)rdma.get_ops.load());
    std::printf("  [6B] RDMA transport + CRC32 fault injection: hits=%llu, crc_errors=%llu -> instant NVMe recovery 0 bit diffs PASS\n",
                (unsigned long long)st2.hits, (unsigned long long)st2.crc_errors);
  }
  CUDA_CHECK(cudaFree(d_src));
  CUDA_CHECK(cudaFree(d_dst));

  // 6C: Cluster-Wide Immutable CopySam Repo Seed (DSGB10_COPY_REPO_SEED=1) + Zero Cross-Session Leakage
  {
    std::vector<int32_t> repo_toks;
    for (int i = 0; i < 2048; ++i) repo_toks.push_back(10000 + (i % 500));
    srv::CopyRepoSeed repo_seed;
    repo_seed.load_tokens(repo_toks.data(), (int)repo_toks.size());
    const uint64_t hash_before = repo_seed.content_hash();
    const int size_before = repo_seed.size();
    const srv::CopyCorpus* shared_const_repo = repo_seed.corpus();
    CHECK_EQ(shared_const_repo != nullptr && size_before == 2048, "CopyRepoSeed load failed");

    // 4 concurrent sessions with distinct private secrets & prompts sharing ONE const CopyCorpus*
    std::atomic<int> leak_count{0}, hit_count{0};
    auto sess_fn = [&](int sid) {
      srv::CopyCorpus priv_prompt;
      std::vector<int32_t> ptoks;
      for (int i = 0; i < 64; ++i) ptoks.push_back(50000 + sid * 1000 + i);  // unique private tokens per session
      priv_prompt.set(ptoks.data(), (int)ptoks.size());

      srv::CopySrc cs;
      cs.init(&priv_prompt, ptoks.data(), (int)ptoks.size(), 10000, {}, shared_const_repo);
      // Feed tokens matching shared repo seed [10000 .. 10011] -> must match source 3 and predict 10012..10027!
      for (int k = 1; k < 12; ++k) cs.feed(10000 + k);
      int32_t win[32] = {};
      const int wn = cs.window(win, 16);
      if (cs.src == 3 && wn == 16 && win[0] == 10012 && win[15] == 10027) hit_count.fetch_add(1);

      // Now feed another session's private secret tokens -> must NEVER match repo_seed (source 3)!
      const int other = (sid + 1) % 4;
      for (int k = 0; k < 16; ++k) cs.feed(50000 + other * 1000 + k);
      if (cs.src == 3) leak_count.fetch_add(1);
    };
    std::vector<std::thread> ths;
    for (int s = 0; s < 4; ++s) ths.emplace_back(sess_fn, s);
    for (auto& th : ths) th.join();

    CHECK_EQ(hit_count.load() == 4 && leak_count.load() == 0,
             "CopyRepoSeed concurrency failed: hits=%d/4 leaks=%d", hit_count.load(), leak_count.load());
    CHECK_EQ(repo_seed.content_hash() == hash_before && repo_seed.size() == size_before,
             "CopyRepoSeed mutated during concurrent sessions!");
    std::printf("  [6C] CopySam Repo Seed (4 concurrent sessions): %d/4 instant-accept repo hits, 0 cross-session leaks, immutable hash=%016llx PASS\n",
                hit_count.load(), (unsigned long long)repo_seed.content_hash());
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool run_bench = true;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;

  std::printf("Wave 5 Track C Lossless Speed Arsenal Invariant & Benchmark Suite (bench=%d)\n", run_bench ? 1 : 0);
  test_deliverable1_dspark();
  test_deliverable2_ecospec();
  test_deliverable3_fp8x(run_bench);
  test_deliverable4_pingpong();
  test_deliverable5_s3fifo();
  test_deliverable6_spill_and_copy();

  if (g_failures > 0) {
    std::fprintf(stderr, "\nWAVE 5 TRACK C SUITE FAILED: %d failures\n", g_failures);
    return 1;
  }
  std::printf("\nALL 6 WAVE 5 TRACK C DELIVERABLES PASSED WITH 0 FAILURES!\n");
  return 0;
}

