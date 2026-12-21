// Wave 5 Track L Standalone Verification & GB10 Silicon Micro-Benchmark Suite:
//   1. Wide Fused Bulk AllReduce + mHC + RMSNorm(5120) + optional H_32 + MXFP8 Quant
//      (DSGB10_FUSED_AR_MHC_WIDE=1):
//      - 0-bit diff vs unfused allreduce_bulk_hc + rmsnorm_5120_had_quant across
//        R = {16, 32, 64, 128, 256, 512, 896}, f32/bf16_wire modes, had = {false, true},
//        in-place (stream == res), optional sub/yraw/y_norm outputs, and chunked loopback (cap = 1 MiB).
//      - GB10 microbench latency table (fused vs unfused) for R = {16, 32, 64, 128, 256, 512, 896}.
//   2. Wide Lossless FP8X GEMM (gemm_fp8x_bf16 / gemm_fp8x_multi_bf16):
//      - 0-bit diff vs raw gemm_fp8_p across M = {9, 16, 17, 32, 64, 128} on realistic shapes
//        (wqa+wkv 320+128x5120, sh_w1 576x5120, wob 5120x2048, wqb 8192x1280).
//      - GB10 microbench latency + effective raw-weight GB/s table for M = {16, 32, 64, 128}.
//   3. L2 Persistence Budget Math (ops::l2_pin_budget_bytes):
//      - Edge cases: 0 MiB, > persist_max, < persist_max, tight free VRAM, 0 Caps.
//   4. Engram S3-FIFO Safe RAM Clamping (engram::clamp_engram_hot_cache_bytes):
//      - Low RAM, tight RAM, exact boundary, abundant RAM (4096 / 5120 MiB requests),
//        and live /proc/meminfo MemAvailable check.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "comm/ring.h"
#include "common/check.h"
#include "engram/engram.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w5g_fused_ring.cuh"
#include "model/config.h"
#include "model/ops.h"

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* msg) {
  if (ok) {
    ++g_pass;
    std::printf("  [PASS] %s\n", msg);
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", msg);
  }
  std::fflush(stdout);
}

uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_f(uint32_t& s, float lo = -1.5f, float hi = 1.5f) {
  const float u = (float)(xorshift32(s) & 0xFFFFFFu) * (1.0f / 16777216.0f);
  return lo + (hi - lo) * u;
}

float rand_norm(uint32_t& s) {
  const float u1 = std::max(1e-6f, (float)(xorshift32(s) & 0xFFFFFFu) * (1.0f / 16777216.0f));
  const float u2 = (float)(xorshift32(s) & 0xFFFFFFu) * (1.0f / 16777216.0f);
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
}

uint16_t f2bf_u16(float f) {
  const __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u = 0;
  std::memcpy(&u, &b, 2);
  return u;
}

uint16_t bf2u(const __nv_bfloat16 b) {
  uint16_t u = 0;
  std::memcpy(&u, &b, 2);
  return u;
}

float median_us(std::vector<float>& ms) {
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2] * 1000.0f;
}

void make_fp8_l1_weights(const std::vector<float>& h_W, int N, int K, uint8_t** d_W8, uint8_t** d_S8,
                         cudaStream_t st) {
  const int NB = N / 32, KB = K / 32;
  std::vector<uint8_t> h_raw((size_t)N * K), h_sc((size_t)NB * KB);
  for (int nb = 0; nb < NB; ++nb) {
    for (int kb = 0; kb < KB; ++kb) {
      float amax = 0.f;
      for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 32; ++c)
          amax = std::max(amax, std::fabs(h_W[(size_t)(nb * 32 + r) * K + kb * 32 + c]));
      const float raw_sc = amax > 0.f ? (amax / 448.0f) : 1.0f;
      int exp_v = 0;
      std::frexp(raw_sc, &exp_v);
      // Match power-of-2 ue8m0 exponent ceiling
      float p2 = std::ldexp(1.0f, exp_v - 1);
      if (p2 < raw_sc) p2 *= 2.0f;
      int ue = exp_v - 1 + 127;
      if (std::ldexp(1.0f, ue - 127) < raw_sc) ++ue;
      ue = std::max(1, std::min(254, ue));
      const float sc = std::ldexp(1.0f, ue - 127);
      const float inv = 1.0f / sc;
      h_sc[(size_t)nb * KB + kb] = (uint8_t)ue;
      for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 32; ++c) {
          const float v = std::max(-448.0f, std::min(448.0f, h_W[(size_t)(nb * 32 + r) * K + kb * 32 + c] * inv));
          h_raw[(size_t)(nb * 32 + r) * K + kb * 32 + c] =
              (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        }
      }
    }
  }
  uint8_t* d_raw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size()));
  CUDA_CHECK(cudaMalloc(d_W8, h_raw.size()));
  CUDA_CHECK(cudaMalloc(d_S8, h_sc.size()));
  CUDA_CHECK(cudaMemcpyAsync(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(*d_S8, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice, st));
  dsk::tile_fp8(d_raw, *d_W8, N, K, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d_raw));
}

// Lightweight 64 MiB buffer-free L2 flush? Keep <= 48 MiB total GPU allocations!
__global__ void __launch_bounds__(256) k_l2_flush(uint4* __restrict__ buf, size_t n_vec, uint32_t salt) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_vec;
       i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = buf[i];
    v.x ^= salt;
    buf[i] = v;
  }
}

void test_wide_fused_ar_mhc(cudaStream_t st) {
  std::printf("[1/4] Wide Fused Bulk AR + mHC + RMSNorm(5120) + H_32 + MXFP8 Parity & Microbench...\n");

  comm::Options opt;
  opt.rank = 0;
  opt.cap = 1u << 20;  // 1 MiB cap forces multi-chunk pipelining for R >= 100 (BF16) & R >= 50 (FP32)!
  opt.mode = comm::Options::kLoopNone;
  opt.proxy_cpu = 7;
  opt.idle_backoff_ms = 0;
  comm::Ring ring(opt);
  const comm::DevChannel ch = ring.dev();

  // Real 4-rank mock proxy: simulates distinct ranks 1..3 for BOTH ReduceScatter and AllGather!
  std::atomic<bool> mock_stop{false};
  std::atomic<bool> mock_f32w{false};
  std::atomic<bool> mock_copy{true};
  std::atomic<uint64_t> mock_next{1};
  std::thread mock_proxy([&] {
    while (!mock_stop.load(std::memory_order_relaxed)) {
      const uint64_t s = mock_next.load(std::memory_order_relaxed);
      const int sl = (int)(s % comm::kSlots);
      volatile comm::Flag* pf = ch.post[sl];
      if (__atomic_load_n(&pf->seq, __ATOMIC_ACQUIRE) == s) {
        if (mock_copy.load(std::memory_order_relaxed)) {
          const uint32_t nb = pf->nbytes;
          const uint32_t op = pf->op;
          uint8_t* s0 = ch.src[sl][0];
          if (op == comm::kOpReduceScatter) {
            // Fill peer ranks 1..3 with deterministic non-zero distinct payloads derived from rank 0
            for (int k = 1; k < 4; ++k) {
              uint8_t* sk = ch.src[sl][k];
              if (mock_f32w.load(std::memory_order_relaxed)) {
                const float* p0 = reinterpret_cast<const float*>(s0);
                float* pk = reinterpret_cast<float*>(sk);
                const size_t n = nb / 4;
                for (size_t i = 0; i < n; ++i) pk[i] = p0[i] * (0.25f * (float)k) + (float)(k - 2) * 0.125f;
              } else {
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(s0);
                uint16_t* pk = reinterpret_cast<uint16_t*>(sk);
                const size_t n = nb / 2;
                for (size_t i = 0; i < n; ++i) {
                  float f = 0.f;
                  const uint32_t w = (uint32_t)p0[i] << 16;
                  std::memcpy(&f, &w, 4);
                  pk[i] = f2bf_u16(f * (0.25f * (float)k) + (float)(k - 2) * 0.125f);
                }
              }
            }
          } else {
            // AllGather of reduced quarters: fill ranks 1..3 with distinct deterministic non-zero BF16 data
            for (int k = 1; k < 4; ++k) {
              uint16_t* pk = reinterpret_cast<uint16_t*>(ch.src[sl][k]);
              const uint16_t* p0 = reinterpret_cast<const uint16_t*>(s0);
              const size_t n = nb / 2;
              for (size_t i = 0; i < n; ++i) {
                const uint16_t tag = (uint16_t)(((k * 131u + (uint32_t)i) & 0x007Fu));
                pk[i] = (uint16_t)((p0[i] ^ tag) & 0x7F7Fu);
                if ((pk[i] & 0x7F80u) == 0x7F80u) pk[i] = 0x3F00u;  // avoid NaN/Inf
              }
            }
          }
        }
        for (int w = 0; w < comm::kNumWait; ++w)
          __atomic_store_n(&ch.wait[sl][w]->seq, s, __ATOMIC_RELEASE);
        mock_next.store(s + 1, std::memory_order_relaxed);
      }
    }
  });

  constexpr int kMaxR = 896;
  constexpr int kD = model::kDim;
  constexpr int kHc = model::kHc;
  constexpr int kHcD = model::kHcDim;
  constexpr float kEps = 1e-6f;

  // Keep total allocations well under 256 MiB!
  uint8_t* d_part = nullptr;
  __nv_bfloat16 *d_res = nullptr, *d_res_ip = nullptr, *d_nw = nullptr;
  __nv_bfloat16 *d_stream_ref = nullptr, *d_stream_fus = nullptr;
  __nv_bfloat16 *d_yraw_ref = nullptr, *d_yraw_fus = nullptr;
  __nv_bfloat16 *d_ynorm_ref = nullptr, *d_ynorm_fus = nullptr;
  __nv_bfloat16 *d_sub_ref = nullptr, *d_sub_fus = nullptr;
  uint8_t *d_xq_ref = nullptr, *d_xs_ref = nullptr, *d_xq_fus = nullptr, *d_xs_fus = nullptr;
  float *d_pre = nullptr, *d_post = nullptr, *d_comb = nullptr;

  CUDA_CHECK(cudaMalloc(&d_part, (size_t)kMaxR * kD * 4));        // 17.5 MiB
  CUDA_CHECK(cudaMalloc(&d_res, (size_t)kMaxR * kHcD * 2));       // 35.0 MiB
  CUDA_CHECK(cudaMalloc(&d_res_ip, (size_t)kMaxR * kHcD * 2));    // 35.0 MiB
  CUDA_CHECK(cudaMalloc(&d_nw, (size_t)kD * 2));
  CUDA_CHECK(cudaMalloc(&d_stream_ref, (size_t)kMaxR * kHcD * 2)); // 35.0 MiB
  CUDA_CHECK(cudaMalloc(&d_stream_fus, (size_t)kMaxR * kHcD * 2)); // 35.0 MiB
  CUDA_CHECK(cudaMalloc(&d_yraw_ref, (size_t)kMaxR * kD * 2));    //  8.8 MiB
  CUDA_CHECK(cudaMalloc(&d_yraw_fus, (size_t)kMaxR * kD * 2));    //  8.8 MiB
  CUDA_CHECK(cudaMalloc(&d_ynorm_ref, (size_t)kMaxR * kD * 2));   //  8.8 MiB
  CUDA_CHECK(cudaMalloc(&d_ynorm_fus, (size_t)kMaxR * kD * 2));   //  8.8 MiB
  CUDA_CHECK(cudaMalloc(&d_sub_ref, (size_t)kMaxR * kD * 2));     //  8.8 MiB
  CUDA_CHECK(cudaMalloc(&d_sub_fus, (size_t)kMaxR * kD * 2));     //  8.8 MiB
  CUDA_CHECK(cudaMalloc(&d_xq_ref, (size_t)kMaxR * kD));          //  4.4 MiB
  CUDA_CHECK(cudaMalloc(&d_xs_ref, (size_t)kMaxR * (kD / 32)));
  CUDA_CHECK(cudaMalloc(&d_xq_fus, (size_t)kMaxR * kD));          //  4.4 MiB
  CUDA_CHECK(cudaMalloc(&d_xs_fus, (size_t)kMaxR * (kD / 32)));
  CUDA_CHECK(cudaMalloc(&d_pre, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_post, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_comb, (size_t)kMaxR * kHc * kHc * 4));

  uint32_t rng = 0xC0DEC0DEu;
  std::vector<uint16_t> h_nw(kD);
  for (int i = 0; i < kD; ++i) h_nw[i] = f2bf_u16(rand_f(rng, 0.25f, 2.5f));
  CUDA_CHECK(cudaMemcpyAsync(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice, st));

  // Verify bit-exact parity across R = {16, 32, 64, 128, 256, 512, 896} and all 3 wire modes + had=0/1
  const int Rs[] = {16, 32, 64, 128, 256, 512, 896};
  struct WireMode {
    const char* name;
    bool f32;
    bool bf16_wire;
  };
  const WireMode modes[] = {
      {"bf16", false, true},
      {"f32_bf16w", true, true},
      {"f32_f32w", true, false},
  };

  long long bad_stream = 0, bad_sub = 0, bad_yraw = 0, bad_ynorm = 0, bad_xq = 0, bad_xs = 0, bad_ip = 0;
  int total_cases = 0;

  for (int R : Rs) {
    std::vector<uint16_t> h_res((size_t)R * kHcD);
    for (auto& v : h_res) v = f2bf_u16(rand_f(rng, -1.5f, 1.5f));
    std::vector<float> h_pre(R * kHc), h_post(R * kHc), h_comb(R * kHc * kHc);
    for (auto& v : h_pre) v = rand_f(rng, 0.05f, 0.6f);
    for (auto& v : h_post) v = rand_f(rng, 0.1f, 1.9f);
    for (auto& v : h_comb) v = rand_f(rng, 0.05f, 0.5f);
    CUDA_CHECK(cudaMemcpyAsync(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pre, h_pre.data(), h_pre.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_post, h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_comb, h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice, st));

    for (const auto& wm : modes) {
      const size_t elems = (size_t)R * kD;
      const size_t pbytes = elems * (wm.f32 ? 4 : 2);
      std::vector<uint8_t> h_p(pbytes);
      for (size_t i = 0; i < elems; ++i) {
        float v = rand_f(rng, -2.0f, 2.0f);
        if ((i % 97) == 0) v *= 16.0f;
        if ((i % 131) == 0) v *= 1e-4f;
        if (wm.f32) std::memcpy(h_p.data() + i * 4, &v, 4);
        else {
          const uint16_t b = f2bf_u16(v);
          std::memcpy(h_p.data() + i * 2, &b, 2);
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(d_part, h_p.data(), pbytes, cudaMemcpyHostToDevice, st));

      mock_f32w.store(wm.f32 && !wm.bf16_wire, std::memory_order_relaxed);
      for (int had_i = 0; had_i < 2; ++had_i) {
        const bool had = had_i != 0;
        ++total_cases;

        // Unfused reference
        model::ops::set_fused_ar_mhc_override(1);
        model::ops::set_fused_ar_mhc_wide_override(0);
        model::ops::allreduce_bulk_hc(ch, d_part, wm.f32, wm.bf16_wire, R, d_res, d_post, d_comb, d_pre, d_stream_ref,
                                      d_yraw_ref, d_sub_ref, st);
        model::ops::rmsnorm_5120_had_quant(d_yraw_ref, d_nw, R, kEps, had, d_ynorm_ref, d_xq_ref, d_xs_ref, st);

        // Fused wide kernel (with optional outputs populated)
        model::ops::set_fused_ar_mhc_wide_override(1);
        model::ops::allreduce_bulk_hc_rmsnorm_quant(ch, d_part, wm.f32, wm.bf16_wire, R, d_res, d_post, d_comb, d_pre,
                                                    d_nw, kEps, had, d_stream_fus, d_xq_fus, d_xs_fus, d_ynorm_fus,
                                                    d_yraw_fus, d_sub_fus, st);

        // In-place stream == res with yraw_opt = nullptr, sub_opt = nullptr
        CUDA_CHECK(cudaMemcpyAsync(d_res_ip, d_res, (size_t)R * kHcD * 2, cudaMemcpyDeviceToDevice, st));
        model::ops::allreduce_bulk_hc_rmsnorm_quant(ch, d_part, wm.f32, wm.bf16_wire, R, d_res_ip, d_post, d_comb,
                                                    d_pre, d_nw, kEps, had, d_res_ip, d_xq_fus, d_xs_fus, d_ynorm_fus,
                                                    nullptr, nullptr, st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        auto cmp_u16 = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n, long long& ctr) {
          std::vector<uint16_t> ha(n), hb(n);
          CUDA_CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < n; ++i)
            if (ha[i] != hb[i]) ++ctr;
        };
        auto cmp_u8 = [&](const uint8_t* a, const uint8_t* b, size_t n, long long& ctr) {
          std::vector<uint8_t> ha(n), hb(n);
          CUDA_CHECK(cudaMemcpy(ha.data(), a, n, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(hb.data(), b, n, cudaMemcpyDeviceToHost));
          for (size_t i = 0; i < n; ++i)
            if (ha[i] != hb[i]) ++ctr;
        };
        {
          long long bs0 = bad_sub;
          cmp_u16(d_sub_ref, d_sub_fus, (size_t)R * kD, bad_sub);
          if (bad_sub != bs0) {
            std::vector<uint16_t> ha((size_t)R * kD), hb((size_t)R * kD);
            CUDA_CHECK(cudaMemcpy(ha.data(), d_sub_ref, ha.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), d_sub_fus, hb.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ha.size(); ++i) {
              if (ha[i] != hb[i]) {
                std::printf("  DIAG R=%d mode=%s had=%d first_sub_diff i=%zu (r=%zu,d=%zu) ref=%04x fus=%04x delta=%lld\n",
                            R, wm.name, had_i, i, i / kD, i % kD, ha[i], hb[i], bad_sub - bs0);
                break;
              }
            }
          }
        }
        cmp_u16(d_stream_ref, d_stream_fus, (size_t)R * kHcD, bad_stream);
        cmp_u16(d_stream_ref, d_res_ip, (size_t)R * kHcD, bad_ip);
        cmp_u16(d_yraw_ref, d_yraw_fus, (size_t)R * kD, bad_yraw);
        cmp_u16(d_ynorm_ref, d_ynorm_fus, (size_t)R * kD, bad_ynorm);
        cmp_u8(d_xq_ref, d_xq_fus, (size_t)R * kD, bad_xq);
        cmp_u8(d_xs_ref, d_xs_fus, (size_t)R * (kD / 32), bad_xs);
      }
    }
  }
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "1A Wide fused AR+mHC+RMSNorm+H32+quant (%d cases, R=16..896, multi-chunk): "
                "stream=%lld ip=%lld sub=%lld yraw=%lld ynorm=%lld xq=%lld xs=%lld",
                total_cases, bad_stream, bad_ip, bad_sub, bad_yraw, bad_ynorm, bad_xq, bad_xs);
  expect(bad_stream == 0 && bad_ip == 0 && bad_sub == 0 && bad_yraw == 0 && bad_ynorm == 0 && bad_xq == 0 &&
             bad_xs == 0,
         msg);

  // GB10 Microbench table (8-iter median, single-rank kLoopProxy)
  std::printf("  --- Wide FUSED_AR_MHC GB10 Microbench (kLoopProxy cap=1MiB, bf16 attn wire + f32_bf16w FFN wire) ---\n");
  std::printf("  %5s | %10s | %12s | %10s | %8s | %12s | %10s | %8s\n",
              "R", "Mode", "Unfused(us)", "Fused(us)", "Speedup", "Unfused(f32)", "Fused(f32)", "Speedup");
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  constexpr int kWarm = 4, kIters = 12;

  for (int R : Rs) {
    auto bench_pair = [&](bool f32, bool bf16w, float& unf_us, float& fus_us) {
      mock_copy.store(false, std::memory_order_relaxed);
      mock_f32w.store(f32 && !bf16w, std::memory_order_relaxed);
      std::vector<float> tu, tf;
      model::ops::set_fused_ar_mhc_wide_override(0);
      for (int i = 0; i < kWarm + kIters; ++i) {
        CUDA_CHECK(cudaEventRecord(e0, st));
        model::ops::allreduce_bulk_hc(ch, d_part, f32, bf16w, R, d_res, d_post, d_comb, d_pre, d_stream_ref,
                                      d_yraw_ref, nullptr, st);
        model::ops::rmsnorm_5120_had_quant(d_yraw_ref, d_nw, R, kEps, false, d_ynorm_ref, d_xq_ref, d_xs_ref, st);
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= kWarm) tu.push_back(ms);
      }
      model::ops::set_fused_ar_mhc_wide_override(1);
      for (int i = 0; i < kWarm + kIters; ++i) {
        CUDA_CHECK(cudaEventRecord(e0, st));
        model::ops::allreduce_bulk_hc_rmsnorm_quant(ch, d_part, f32, bf16w, R, d_res, d_post, d_comb, d_pre, d_nw,
                                                    kEps, false, d_stream_fus, d_xq_fus, d_xs_fus, d_ynorm_fus,
                                                    nullptr, nullptr, st);
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= kWarm) tf.push_back(ms);
      }
      unf_us = median_us(tu);
      fus_us = median_us(tf);
    };
    float u_bf = 0.f, f_bf = 0.f, u_f32 = 0.f, f_f32 = 0.f;
    bench_pair(false, true, u_bf, f_bf);
    bench_pair(true, true, u_f32, f_f32);
    std::printf("  %5d | %10s | %12.1f | %10.1f | %7.2fx | %12.1f | %10.1f | %7.2fx\n",
                R, "bf16/f32w", u_bf, f_bf, u_bf / std::max(f_bf, 0.01f),
                u_f32, f_f32, u_f32 / std::max(f_f32, 0.01f));
  }
  model::ops::set_fused_ar_mhc_override(-1);
  model::ops::set_fused_ar_mhc_wide_override(-1);

  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaFree(d_part));
  CUDA_CHECK(cudaFree(d_res));
  CUDA_CHECK(cudaFree(d_res_ip));
  CUDA_CHECK(cudaFree(d_nw));
  CUDA_CHECK(cudaFree(d_stream_ref));
  CUDA_CHECK(cudaFree(d_stream_fus));
  CUDA_CHECK(cudaFree(d_yraw_ref));
  CUDA_CHECK(cudaFree(d_yraw_fus));
  CUDA_CHECK(cudaFree(d_ynorm_ref));
  CUDA_CHECK(cudaFree(d_ynorm_fus));
  CUDA_CHECK(cudaFree(d_sub_ref));
  CUDA_CHECK(cudaFree(d_sub_fus));
  CUDA_CHECK(cudaFree(d_xq_ref));
  CUDA_CHECK(cudaFree(d_xs_ref));
  CUDA_CHECK(cudaFree(d_xq_fus));
  CUDA_CHECK(cudaFree(d_xs_fus));
  CUDA_CHECK(cudaFree(d_pre));
  CUDA_CHECK(cudaFree(d_post));
  CUDA_CHECK(cudaFree(d_comb));
  mock_stop.store(true, std::memory_order_relaxed);
  mock_proxy.join();
}

void test_wide_fp8x(cudaStream_t st) {
  std::printf("[2/4] Wide Lossless FP8X GEMM Parity & GB10 Microbench (M=16,32,64,128)...\n");

  // 48 MiB L2 flush buffer so cold-DRAM streaming bandwidth is measured honestly.
  constexpr size_t kFlushBytes = 48ull << 20;
  uint4* d_flush = nullptr;
  CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
  CUDA_CHECK(cudaMemsetAsync(d_flush, 0x55, kFlushBytes, st));

  struct Shape {
    const char* name;
    int N, K;
  };
  const Shape shapes[] = {
      {"wqa (320x5120)", model::kQaPart, model::kDim},
      {"sh_w1 (576x5120)", model::kInterPart, model::kDim},
      {"wob (5120x2048)", model::kDim, model::kOPart},
      {"wqb (8192x1280)", model::kQ, model::kQLora},
  };
  const int Ms[] = {9, 16, 17, 32, 64, 128};
  const int BenchMs[] = {16, 32, 64, 128};
  uint32_t rng = 0x13579BDFu;

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));

  long long total_diffs = 0;
  long long total_bad_seg = 0;

  std::printf("  %18s | %4s | %6s | %10s | %10s | %8s | %10s | %10s\n",
              "Shape", "M", "Saved%", "Raw(us)", "FP8X(us)", "Speedup", "Raw(GB/s)", "FP8X(eqGB)");

  for (const auto& sh : shapes) {
    std::vector<float> h_W((size_t)sh.N * sh.K);
    for (float& v : h_W) v = 0.08f * rand_norm(rng);
    uint8_t *d_W8 = nullptr, *d_S8 = nullptr;
    make_fp8_l1_weights(h_W, sh.N, sh.K, &d_W8, &d_S8, st);

    size_t coded_bytes = 0;
    int raw_tiles = 0;
    uint8_t* d_X = dsk::fp8x_encode(d_W8, sh.N, sh.K, &coded_bytes, &raw_tiles, st);
    const uint64_t bad = dsk::fp8x_check(d_X, d_W8, sh.N, sh.K, st);
    total_bad_seg += (long long)bad;
    const size_t raw_bytes = (size_t)sh.N * sh.K;
    const double saved = 100.0 * (double)(raw_bytes - coded_bytes) / (double)raw_bytes;

    constexpr int kMaxM = 128;
    std::vector<__nv_bfloat16> h_x((size_t)kMaxM * sh.K);
    for (auto& v : h_x) v = __float2bfloat16_rn(0.5f * rand_norm(rng));
    __nv_bfloat16 *d_x = nullptr, *d_yref = nullptr, *d_yfx = nullptr;
    uint8_t *d_xq = nullptr, *d_xs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)kMaxM * sh.K));
    CUDA_CHECK(cudaMalloc(&d_xs, (size_t)kMaxM * (sh.K / 32)));
    CUDA_CHECK(cudaMalloc(&d_yref, (size_t)kMaxM * sh.N * 2));
    CUDA_CHECK(cudaMalloc(&d_yfx, (size_t)kMaxM * sh.N * 2));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st));
    dsk::act_quant(d_x, kMaxM, sh.K, d_xq, d_xs, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    for (int M : Ms) {
      dsk::Fp8Seg seg{d_W8, d_S8, d_yref, sh.N};
      dsk::gemm_fp8_p(d_xq, d_xs, M, &seg, 1, sh.K, st);
      dsk::gemm_fp8x_bf16(d_xq, d_xs, M, d_X, d_S8, d_yfx, sh.N, sh.K, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<__nv_bfloat16> hr((size_t)M * sh.N), hx((size_t)M * sh.N);
      CUDA_CHECK(cudaMemcpy(hr.data(), d_yref, hr.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hx.data(), d_yfx, hx.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < hr.size(); ++i)
        if (bf2u(hr[i]) != bf2u(hx[i])) ++total_diffs;
    }

    for (int M : BenchMs) {
      std::vector<float> tr, tx;
      dsk::Fp8Seg seg{d_W8, d_S8, d_yref, sh.N};
      for (int i = 0; i < 4 + 10; ++i) {
        k_l2_flush<<<96, 256, 0, st>>>(d_flush, kFlushBytes / 16, (uint32_t)i);
        CUDA_CHECK(cudaEventRecord(e0, st));
        dsk::gemm_fp8_p(d_xq, d_xs, M, &seg, 1, sh.K, st);
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 4) tr.push_back(ms);
      }
      for (int i = 0; i < 4 + 10; ++i) {
        k_l2_flush<<<96, 256, 0, st>>>(d_flush, kFlushBytes / 16, (uint32_t)(i + 100));
        CUDA_CHECK(cudaEventRecord(e0, st));
        dsk::gemm_fp8x_bf16(d_xq, d_xs, M, d_X, d_S8, d_yfx, sh.N, sh.K, st);
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 4) tx.push_back(ms);
      }
      const float r_us = median_us(tr), x_us = median_us(tx);
      const double raw_gbps = (double)raw_bytes / ((double)r_us * 1e3);
      const double eq_gbps = (double)raw_bytes / ((double)x_us * 1e3);
      std::printf("  %18s | %4d | %5.1f%% | %10.1f | %10.1f | %7.2fx | %10.1f | %10.1f\n",
                  sh.name, M, saved, r_us, x_us, r_us / std::max(x_us, 0.01f), raw_gbps, eq_gbps);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_yref));
    CUDA_CHECK(cudaFree(d_yfx));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W8));
    CUDA_CHECK(cudaFree(d_S8));
  }

  char msg[192];
  std::snprintf(msg, sizeof(msg), "2A Wide FP8X gemm_fp8x_bf16 vs gemm_fp8_p: bad_seg=%lld bit_diffs=%lld",
                total_bad_seg, total_diffs);
  expect(total_bad_seg == 0 && total_diffs == 0, msg);

  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaFree(d_flush));
}

void test_l2_pin_budget() {
  std::printf("[3/4] GB10 L2 Persistence Budget Math...\n");
  constexpr size_t MiB = 1ull << 20;
  bool ok = true;
  ok &= model::ops::l2_pin_budget_bytes(0, 24 * MiB, 128 * MiB, 10240 * MiB) == 0;
  ok &= model::ops::l2_pin_budget_bytes(12 * MiB, 0, 128 * MiB, 10240 * MiB) == 0;
  ok &= model::ops::l2_pin_budget_bytes(12 * MiB, 24 * MiB, 128 * MiB, 10240 * MiB) == 12 * MiB;
  ok &= model::ops::l2_pin_budget_bytes(32 * MiB, 24 * MiB, 128 * MiB, 10240 * MiB) == 23 * MiB;
  ok &= model::ops::l2_pin_budget_bytes(16 * MiB, 24 * MiB, 10 * MiB, 10240 * MiB) == 9 * MiB;
  ok &= model::ops::l2_pin_budget_bytes(12 * MiB, 24 * MiB, 128 * MiB, 260 * MiB) == 4 * MiB;
  ok &= model::ops::l2_pin_budget_bytes(12 * MiB, 24 * MiB, 128 * MiB, 128 * MiB) == 0;
  expect(ok, "3A l2_pin_budget_bytes clamps 0, persist_max-margin, max_win-margin, and free_vram headroom");

  int dev = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int max_win = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev));
  std::printf("  GB10 caps: l2=%.2f MiB, persist_max=%.2f MiB, max_win=%.2f MiB, default_12MiB_budget=%.2f MiB\n",
              prop.l2CacheSize / 1048576.0, prop.persistingL2CacheMaxSize / 1048576.0, max_win / 1048576.0,
              model::ops::l2_pin_budget_bytes(12 * MiB, prop.persistingL2CacheMaxSize, max_win, 10240 * MiB) /
                  1048576.0);
}

void test_engram_ram_clamp() {
  std::printf("[4/4] Engram S3-FIFO Safe Hot-RAM Budget Clamping...\n");
  constexpr size_t MiB = 1ull << 20;
  constexpr size_t kFloor = 6656 * MiB;  // 6.5 GiB

  // Low RAM (5.0 GiB available < 6.5 GiB floor): clamped strictly to 0
  const auto low = engram::clamp_engram_hot_cache_bytes(4096 * MiB, 5120 * MiB, kFloor);
  // Exact boundary (6.5 GiB available == floor): clamped strictly to 0
  const auto exact = engram::clamp_engram_hot_cache_bytes(4096 * MiB, kFloor, kFloor);
  // Tight RAM (10.2 GiB available, requesting 5.0 GiB): leaves >= 6.5 GiB after worst-case 324/264 S3-FIFO overhead
  const auto tight = engram::clamp_engram_hot_cache_bytes(5120 * MiB, 10445 * MiB, kFloor);
  const size_t tight_worst_total = (tight.clamped_bytes * 324ull) / 264ull;
  // Abundant RAM (24 GiB available, requesting 4096 MiB and 5120 MiB): grants full request
  const auto abund4 = engram::clamp_engram_hot_cache_bytes(4096 * MiB, 24576 * MiB, kFloor);
  const auto abund5 = engram::clamp_engram_hot_cache_bytes(5120 * MiB, 24576 * MiB, kFloor);
  // Zero request: stays 0
  const auto zero = engram::clamp_engram_hot_cache_bytes(0, 24576 * MiB, kFloor);

  bool ok = (low.clamped_bytes == 0) && (exact.clamped_bytes == 0) &&
            (tight.clamped_bytes > 0 && tight.clamped_bytes < 5120 * MiB &&
             (tight.avail_bytes - tight_worst_total) >= kFloor) &&
            (abund4.clamped_bytes == 4096 * MiB) && (abund5.clamped_bytes == 5120 * MiB) &&
            (zero.clamped_bytes == 0);
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "4A clamp_engram_hot_cache_bytes: low=%.1f exact=%.1f tight=%.1f(rem=%.1f) abund4=%.1f abund5=%.1f MiB",
                low.clamped_bytes / 1048576.0, exact.clamped_bytes / 1048576.0, tight.clamped_bytes / 1048576.0,
                (tight.avail_bytes - tight_worst_total) / 1048576.0, abund4.clamped_bytes / 1048576.0,
                abund5.clamped_bytes / 1048576.0);
  expect(ok, msg);

  const size_t live_5g = engram::engram_hot_cache_bytes(5120 * MiB);
  std::printf("  live engram_hot_cache_bytes(5120 MiB) = %.1f MiB\n", live_5g / 1048576.0);
}

}  // namespace

int main() {
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  test_wide_fused_ar_mhc(st);
  test_wide_fp8x(st);
  test_l2_pin_budget();
  test_engram_ram_clamp();
  CUDA_CHECK(cudaStreamDestroy(st));
  std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
