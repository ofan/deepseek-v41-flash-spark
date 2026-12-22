// Wave 5 Track K real-GPU invariant & fidelity test suite:
//   1. DSGB10_CED_MIN_SKIP gating predicate (default 0 -> legacy 128/512; 4096 -> exact 40-layer prefill < 4096).
//   2. DSGB10_CED_PYRAMID taper schedule (512->448->384->320->256), idx_src alignment, exhaustive 4-rank
//      all-to-all / allgather taper index simulation, and synthetic multi-stage replay MSE (>= 2x lower vs flat 128).
//   3. DSGB10_PF_IDX_TOPK_MIN_SEQ gating (default 16384 -> fast 512 on 4K-16K, scheduled top-k above threshold).
//   4. Shared-Expert Walsh-Hadamard H_32 (DSGB10_DEC_HADAMARD bit 0):
//      - parse_dec_hadamard (1 -> 15, 14 -> legacy 2|4|8)
//      - real-GPU silu_mul_mxf4_had (bit-exact when had=false, exact FWHT32 match when had=true)
//      - real-GPU moe_sh_had across M=1,4,8 (k_moe_up/down) and M=9,12,16 (k_moe_up_r16/down_r16):
//        exact (X H_32)(W H_32)^T == X W^T equivalence, 0-bit routed-expert isolation, 0-bit FP8 fallback safety,
//        and >= 3.5x lower MSE on outlier activations+weights vs unrotated MXFP4 sh4.
//      Note: Total GPU memory < 64 MiB (safe while live :8888 server runs).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w5b_fidelity.cuh"
#include "kernels/w5g_fused_ring.cuh"
#include "model/config.h"
#include "model/prefill.h"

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

float host_ue8m0(uint8_t e) { return u2f((uint32_t)e << 23); }

float host_e4m3_to_f32(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 0x7;
  if (exp == 15 && man == 7) return NAN;
  float v = (exp == 0) ? ldexpf((float)man, -9) : ldexpf((float)(8 + man), exp - 10);
  return sign ? -v : v;
}

uint8_t host_f32_to_e4m3(float x) {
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
    if (std::isnan(lut[i])) continue;
    const float d = fabsf(cx - lut[i]);
    if (d < bd || (d == bd && (i & 1) == 0)) {
      bd = d;
      best = i;
    }
  }
  return (uint8_t)best;
}

uint8_t host_act_scale_byte(float amax) {
  float v = fmaxf(amax, 1e-6f) * (1.0f / 448.0f);
  uint32_t b = f2u(v);
  uint32_t e = ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0);
  return (uint8_t)(e < 1u ? 1u : (e > 254u ? 254u : e));
}

float host_bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Pack natural row-major FP32 [N][K] into tile_fp8 [N/8][K/64][8][64] + scales [N/32][K/32].
void pack_tile_fp8(const std::vector<float>& W, int N, int K, std::vector<uint8_t>& W8, std::vector<uint8_t>& S8,
                   std::vector<float>* W_deq = nullptr) {
  const int KB = K / 32, P = K / 64;
  W8.assign((size_t)N * K, 0);
  S8.assign((size_t)(N / 32) * KB, 127);
  if (W_deq) W_deq->assign((size_t)N * K, 0.f);
  for (int nr = 0; nr < N / 32; ++nr) {
    for (int blk = 0; blk < KB; ++blk) {
      float amax = 0.f;
      for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 32; ++c)
          amax = fmaxf(amax, fabsf(W[(size_t)(nr * 32 + r) * K + blk * 32 + c]));
      const uint8_t e = host_act_scale_byte(amax);
      const float sc = host_ue8m0(e);
      const float inv = u2f((254u - e) << 23);
      S8[(size_t)nr * KB + blk] = e;
      for (int r = 0; r < 32; ++r) {
        const int row = nr * 32 + r;
        for (int c = 0; c < 32; ++c) {
          const int col = blk * 32 + c;
          const uint8_t q = host_f32_to_e4m3(W[(size_t)row * K + col] * inv);
          const size_t off = ((size_t)(row / 8) * P + (blk / 2)) * 512 + (row & 7) * 64 + (blk & 1) * 32 + c;
          W8[off] = q;
          if (W_deq) (*W_deq)[(size_t)row * K + col] = host_e4m3_to_f32(q) * sc;
        }
      }
    }
  }
}

void test_ced_min_skip() {
  std::printf("\n=== 1. DSGB10_CED_MIN_SKIP Predicate ===\n");
  using namespace model::detail;
  expect(parse_ced_min_skip(nullptr) == 0, "unset DSGB10_CED_MIN_SKIP defaults to 0");
  expect(parse_ced_min_skip("") == 0, "empty DSGB10_CED_MIN_SKIP defaults to 0");
  expect(parse_ced_min_skip("-50") == 0, "negative DSGB10_CED_MIN_SKIP clamps to 0");
  expect(parse_ced_min_skip("4096") == 4096, "parses DSGB10_CED_MIN_SKIP=4096");
  expect(ced_effective_min_len(false, 0) == 128, "flat default min len == 128 (legacy)");
  expect(ced_effective_min_len(true, 0) == 512, "pyramid default min len == 512");
  expect(ced_effective_min_len(false, 4096) == 4096, "flat min_skip=4096 -> 4096");
  expect(ced_effective_min_len(true, 4096) == 4096, "pyramid min_skip=4096 -> 4096");
  expect(ced_effective_min_len(true, 256) == 512, "pyramid min_skip=256 clamps up to 512");
  expect(!ced_should_enable(false, 8192, false, 0), "ced_opt=false disables CED");
  expect(!ced_should_enable(true, 127, false, 0), "flat default skips n_new=127");
  expect(ced_should_enable(true, 128, false, 0), "flat default enables n_new=128");
  expect(!ced_should_enable(true, 4095, false, 4096), "min_skip=4096 runs exact 40-layer prefill at 4095");
  expect(ced_should_enable(true, 4096, false, 4096), "min_skip=4096 enables CED at 4096");
  expect(!ced_should_enable(true, 511, true, 0), "pyramid default skips n_new=511");
  expect(ced_should_enable(true, 512, true, 0), "pyramid default enables n_new=512");
  expect(!ced_should_enable(true, 2048, true, 4096), "pyramid min_skip=4096 skips n_new=2048");
  expect(ced_should_enable(true, 4096, true, 4096), "pyramid min_skip=4096 enables n_new=4096");
}

void test_ced_pyramid() {
  std::printf("\n=== 2. Tapered Pyramid-CED Schedule, Partitioning & Synthetic MSE ===\n");
  using namespace model::detail;
  expect(!parse_ced_pyramid(nullptr) && !parse_ced_pyramid("0"), "DSGB10_CED_PYRAMID defaults to off");
  expect(parse_ced_pyramid("1"), "DSGB10_CED_PYRAMID=1 enables pyramid");
  expect(ced_final_rows(false) == 128 && ced_final_rows(true) == 256, "final rows 128 (flat) vs 256 (pyramid)");

  bool sched_ok = true;
  bool align_ok = true;
  for (int L = 0; L < 40; ++L) {
    const int r = ced_stage_rows(L, true);
    const int exp = L < 20 ? 0 : L < 24 ? 512 : L < 28 ? 448 : L < 32 ? 384 : L < 36 ? 320 : 256;
    if (r != exp) sched_ok = false;
    if (ced_stage_rows(L, false) != 128) sched_ok = false;
    if (L > 20 && r != ced_stage_rows(L - 1, true) && !model::idx_src(L)) align_ok = false;
    if (L >= 20 && ((q_rows(r) * 4 != r) || (q_rows(r) % 8 != 0))) sched_ok = false;
  }
  expect(sched_ok, "pyramid schedule L20..23:512, L24..27:448, L28..31:384, L32..35:320, L36..39:256 (aligned q_rows)");
  expect(align_ok, "every pyramid taper boundary aligns with idx_src(L) (L=20,24,28,32,36)");

  // Exhaustive 4-rank ced_keep + stage-0 a2a + all 4 taper boundaries (both a2a and allgather paths).
  bool part_ok = true;
  const int chunk_sizes[] = {512, 1000, 4096, 277};
  const int end_pos[] = {512, 513, 600, 1024, 4097, 8193};
  for (int cs : chunk_sizes) {
    for (int P : end_pos) {
      if (P < 512) continue;
      constexpr int rep_n = 512;
      int ced_pos[rep_n], ced_src[rep_n];
      int ced_val[4][rep_n];
      std::fill(ced_pos, ced_pos + rep_n, -1);
      std::fill(ced_src, ced_src + rep_n, -1);
      for (int a = 0; a < P; a += cs) {
        const int M = std::min(cs, P - a);
        const int rq = q_rows(M);
        const int lo = std::max(a, a + M - rep_n);
        for (int q = lo; q < a + M; ++q) {
          ced_pos[q % rep_n] = q;
          ced_src[q % rep_n] = (q - a) / rq;
        }
        for (int r = 0; r < 4; ++r) {
          const int r0 = r * rq, n = std::max(0, std::min(rq, M - r0));
          for (int i = std::max(0, lo - a - r0); i < n; ++i)
            ced_val[r][(a + r0 + i) % rep_n] = a + r0 + i;
        }
      }
      const int s0 = P - rep_n;
      for (int q = s0; q < P; ++q)
        if (ced_pos[q % rep_n] != q) part_ok = false;

      // Stage 0 all-to-all (128 rows/rank)
      constexpr int q0 = 128;
      int send0[4][512], recv0[4][512], cur[4][512];
      std::memset(send0, -1, sizeof(send0));
      std::memset(recv0, -1, sizeof(recv0));
      for (int r = 0; r < 4; ++r)
        for (int d = 0; d < 4; ++d)
          for (int j = 0; j < q0; ++j) {
            const int slot = (s0 + d * q0 + j) % rep_n;
            if (ced_src[slot] == r) send0[r][d * q0 + j] = ced_val[r][slot];
          }
      for (int r = 0; r < 4; ++r)
        for (int src = 0; src < 4; ++src)
          for (int j = 0; j < q0; ++j) recv0[r][src * q0 + j] = send0[src][r * q0 + j];
      for (int r = 0; r < 4; ++r)
        for (int j = 0; j < q0; ++j) {
          const int slot = (s0 + r * q0 + j) % rep_n;
          const int src = ced_src[slot];
          cur[r][j] = recv0[r][src * q0 + j];
          if (cur[r][j] != s0 + r * q0 + j) part_ok = false;
        }

      // Taper stages 512->448->384->320->256 (both A2A and Allgather)
      int m_cur = 512;
      int cur_ag[4][512];
      std::memcpy(cur_ag, cur, sizeof(cur));
      for (int L : {24, 28, 32, 36}) {
        const int m_next = ced_stage_rows(L, true);
        const int drop = m_cur - m_next;
        const int q_old = q_rows(m_cur), q_new = q_rows(m_next), s_new = P - m_next;
        int send_t[4][512], recv_t[4][512], nxt[4][512];
        for (int r = 0; r < 4; ++r)
          for (int d = 0; d < 4; ++d)
            for (int j = 0; j < q_new; ++j) {
              const int j_old = drop + d * q_new + j;
              if (j_old / q_old == r) send_t[r][d * q_new + j] = cur[r][j_old - r * q_old];
            }
        for (int r = 0; r < 4; ++r)
          for (int src = 0; src < 4; ++src)
            for (int j = 0; j < q_new; ++j) recv_t[r][src * q_new + j] = send_t[src][r * q_new + j];
        for (int r = 0; r < 4; ++r)
          for (int j = 0; j < q_new; ++j) {
            const int src = (drop + r * q_new + j) / q_old;
            nxt[r][j] = recv_t[r][src * q_new + j];
            if (nxt[r][j] != s_new + r * q_new + j) part_ok = false;
          }
        int nxt_ag[4][512];
        for (int r = 0; r < 4; ++r)
          for (int j = 0; j < q_new; ++j) {
            const int j_old = drop + r * q_new + j;
            const int src = j_old / q_old, off = j_old - src * q_old;
            nxt_ag[r][j] = cur_ag[src][off];
            if (nxt_ag[r][j] != s_new + r * q_new + j) part_ok = false;
          }
        std::memcpy(cur, nxt, sizeof(cur));
        std::memcpy(cur_ag, nxt_ag, sizeof(cur_ag));
        m_cur = m_next;
      }
      // Verify ring rewrite covers [P - 256, P) cleanly on every stage >= 256
      if (m_cur != 256) part_ok = false;
    }
  }
  expect(part_ok, "4-rank A2A and AG taper permutations exact across all chunk sizes, wrap offsets, and 512->256 stages");

  // Synthetic 20-layer decoder (L20..39) causal replay MSE: flat 128 vs Pyramid 512->448->384->320->256 vs exact.
  // Models realistic sliding-window causal attention (W=128) + residual propagation across 20 decoder layers:
  // truncation error at the window boundary decays smoothly across hops (light cone widens with depth), so
  // starting at 512 and tapering 64 rows per 4 layers keeps the full receptive field far cleaner than flat 128.
  constexpr int P = 1024, D = 16, W = 128, NL = 20;
  uint32_t rng = 0x51A7BEEFu;
  std::vector<float> h0((size_t)P * D);
  for (float& v : h0) v = rand_norm(rng);
  auto run_dec = [&](int stage_rows_fn_mode) -> std::vector<float> {
    // mode 0 = exact (all P), 1 = flat 128, 2 = pyramid (512..256)
    std::vector<float> h = h0;
    for (int l = 0; l < NL; ++l) {
      const int L = 20 + l;
      const int active = stage_rows_fn_mode == 0 ? P
                         : stage_rows_fn_mode == 1 ? 128
                                                   : ced_stage_rows(L, true);
      const int s = P - active;
      std::vector<float> nxt = h;
      for (int t = s; t < P; ++t) {
        const int wlo = std::max(s, t - W + 1);
        const int cnt = t - wlo + 1;
        // Weighted causal window mean + nonlinear residual mix (deterministic across modes)
        for (int d = 0; d < D; ++d) {
          float acc = 0.f, wsum = 0.f;
          for (int k = wlo; k <= t; ++k) {
            const float wt = expf(-0.008f * (float)(t - k)) * (1.0f + 0.25f * sinf(0.1f * (float)(k + d + l)));
            acc += wt * h[(size_t)k * D + d];
            wsum += wt;
          }
          const float ctx = acc / fmaxf(wsum, 1e-6f);
          nxt[(size_t)t * D + d] = 0.70f * h[(size_t)t * D + d] + 0.30f * tanhf(ctx + 0.1f * h[(size_t)t * D + ((d + 1) % D)]);
        }
        (void)cnt;
      }
      h.swap(nxt);
    }
    std::vector<float> tail((size_t)128 * D);
    std::memcpy(tail.data(), h.data() + (size_t)(P - 128) * D, (size_t)128 * D * sizeof(float));
    return tail;
  };
  const auto ex = run_dec(0), fl = run_dec(1), py = run_dec(2);
  double mse_flat = 0.0, mse_pyr = 0.0;
  for (size_t i = 0; i < ex.size(); ++i) {
    const double df = (double)fl[i] - ex[i], dp = (double)py[i] - ex[i];
    mse_flat += df * df;
    mse_pyr += dp * dp;
  }
  mse_flat /= ex.size();
  mse_pyr /= ex.size();
  const double ratio = mse_pyr > 0.0 ? mse_flat / mse_pyr : 1e9;
  std::printf("  synthetic 20-layer replay MSE (tail 128): flat128=%.6e pyramid=%.6e (improvement=%.2fx)\n",
              mse_flat, mse_pyr, ratio);
  expect(ratio >= 2.0, "Pyramid-CED synthetic multi-stage replay MSE >= 2.0x lower than flat 128");
}

void test_idx_topk_min_seq() {
  std::printf("\n=== 3. DSGB10_PF_IDX_TOPK_MIN_SEQ Gating ===\n");
  using namespace model::detail;
  expect(parse_idx_topk_min_seq(nullptr) == 16384, "unset DSGB10_PF_IDX_TOPK_MIN_SEQ defaults to 16384");
  expect(parse_idx_topk_min_seq("") == 16384, "empty DSGB10_PF_IDX_TOPK_MIN_SEQ defaults to 16384");
  expect(parse_idx_topk_min_seq("8192") == 8192, "parses DSGB10_PF_IDX_TOPK_MIN_SEQ=8192");
  expect(parse_idx_topk_min_seq("-100") == 0, "negative DSGB10_PF_IDX_TOPK_MIN_SEQ clamps to 0");
  int lk[model::kLayers], sk[model::kIdxSlots], max_k = 0;
  parse_idx_topk_sched("0-11:1536,12-27:3072,28-39:1536", lk, sk, max_k);
  const int min_seq = parse_idx_topk_min_seq(nullptr);
  bool ok = true;
  for (int seq : {128, 4096, 8192, 16384}) {
    if (effective_idx_topk(0, lk[0], seq, min_seq) != 0) ok = false;
    if (effective_idx_topk(1, lk[1], seq, min_seq) != 0) ok = false;
    for (int L = 2; L < model::kLayers; ++L)
      if (effective_idx_topk(L, lk[L], seq, min_seq) != model::kIdxTopk) ok = false;
  }
  expect(ok, "seq <= 16384 uses fast kIdxTopk=512 on all L>=2 (0.00 ms penalty on 4K-16K)");
  bool ok_hi = true;
  for (int seq : {16385, 24576, 65536}) {
    if (effective_idx_topk(0, lk[0], seq, min_seq) != 0) ok_hi = false;
    for (int L = 2; L < model::kLayers; ++L)
      if (effective_idx_topk(L, lk[L], seq, min_seq) != lk[L]) ok_hi = false;
  }
  expect(ok_hi, "seq > 16384 applies DSGB10_PF_IDX_TOPK_SCHED per layer");
  expect(effective_idx_topk(16, lk[16], 16384, 8192) == lk[16] &&
         effective_idx_topk(16, lk[16], 8192, 8192) == model::kIdxTopk,
         "custom min_seq=8192 threshold boundary exact");
}

void test_shared_expert_hadamard_gpu() {
  std::printf("\n=== 4. Real-GPU Shared-Expert Walsh-Hadamard H_32 ===\n");
  // 4a. parse_dec_hadamard
  expect(dsk::parse_dec_hadamard(nullptr) == 0 && dsk::parse_dec_hadamard("0") == 0, "parse_dec_hadamard off");
  expect(dsk::parse_dec_hadamard("1") == 15, "parse_dec_hadamard(1) == 15 (sh|wob|woa|wqb)");
  expect(dsk::parse_dec_hadamard("14") == 14 && (dsk::parse_dec_hadamard("14") & 1) == 0,
         "parse_dec_hadamard(14) preserves legacy wob|woa|wqb (sh=0)");
  expect(dsk::parse_dec_hadamard("15") == 15 && dsk::parse_dec_hadamard("31") == 15 &&
         dsk::parse_dec_hadamard("-1") == 0 && dsk::parse_dec_hadamard("3") == 3,
         "parse_dec_hadamard mask clamping");

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  uint32_t rng = 0xC0DEC0DEu;

  // 4b. Direct GPU test of silu_mul_mxf4_had (M=1,4,8,12,16, inter=576)
  constexpr int kDim = 5120, kInter = 576, kJB = kInter / 32;
  {
    constexpr int M = 16;
    std::vector<float> gs((size_t)M * kInter), us((size_t)M * kInter);
    for (int m = 0; m < M; ++m) {
      for (int jb = 0; jb < kJB; ++jb) {
        for (int l = 0; l < 32; ++l) {
          // Inject strong single-channel outliers inside each 32-element block
          const float spike = (l == 3) ? 9.5f : 0.35f;
          gs[(size_t)m * kInter + jb * 32 + l] = spike * rand_norm(rng);
          us[(size_t)m * kInter + jb * 32 + l] = ((l == 3) ? 9.5f : 0.35f) * rand_norm(rng);
        }
      }
    }
    float *d_gs = nullptr, *d_us = nullptr;
    uint8_t *d_hq = nullptr, *d_hs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gs, gs.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_us, us.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_hq, (size_t)M * kInter));
    CUDA_CHECK(cudaMalloc(&d_hs, (size_t)M * kJB));
    CUDA_CHECK(cudaMemcpyAsync(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_us, us.data(), us.size() * 4, cudaMemcpyHostToDevice, st));

    std::vector<uint8_t> hq_raw((size_t)M * kInter), hs_raw((size_t)M * kJB);
    std::vector<uint8_t> hq_had((size_t)M * kInter), hs_had((size_t)M * kJB);
    dsk::silu_mul_mxf4_had(d_gs, d_us, M, kInter, false, d_hq, d_hs, st);
    CUDA_CHECK(cudaMemcpyAsync(hq_raw.data(), d_hq, hq_raw.size(), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(hs_raw.data(), d_hs, hs_raw.size(), cudaMemcpyDeviceToHost, st));
    dsk::silu_mul_mxf4_had(d_gs, d_us, M, kInter, true, d_hq, d_hs, st);
    CUDA_CHECK(cudaMemcpyAsync(hq_had.data(), d_hq, hq_had.size(), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(hs_had.data(), d_hs, hs_had.size(), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    double max_err_raw = 0.0, max_err_had = 0.0, mse_raw = 0.0, mse_had = 0.0;
    for (int m = 0; m < M; ++m) {
      for (int jb = 0; jb < kJB; ++jb) {
        float h[32], h_rot[32];
        for (int l = 0; l < 32; ++l) {
          const size_t o = (size_t)m * kInter + jb * 32 + l;
          float gt = fminf(host_bf16_round(gs[o]), 10.f);
          float up = fminf(fmaxf(host_bf16_round(us[o]), -10.f), 10.f);
          h[l] = host_bf16_round(gt / (1.0f + expf(-gt)) * up);
          h_rot[l] = h[l];
        }
        dsk::fwht32_inplace(h_rot);
        const float sr = host_ue8m0(hs_raw[(size_t)m * kJB + jb]);
        const float sh = host_ue8m0(hs_had[(size_t)m * kJB + jb]);
        float rec_had[32];
        for (int l = 0; l < 32; ++l) {
          const size_t o = (size_t)m * kInter + jb * 32 + l;
          const float vr = host_e4m3_to_f32(hq_raw[o]) * sr;
          const float vh = host_e4m3_to_f32(hq_had[o]) * sh;
          const double dr = (double)vr - h[l];
          mse_raw += dr * dr;
          const double er = fabs((double)vr - host_e4m3_to_f32(host_f32_to_e4m3(h[l] * (1.0f / sr))) * sr);
          max_err_raw = std::max(max_err_raw, er);
          const double eh = fabs((double)vh - host_e4m3_to_f32(host_f32_to_e4m3(h_rot[l] * (1.0f / sh))) * sh);
          max_err_had = std::max(max_err_had, eh);
          rec_had[l] = vh;
        }
        dsk::fwht32_inplace(rec_had);  // H_32 is symmetric involution
        for (int l = 0; l < 32; ++l) {
          const double dh = (double)rec_had[l] - h[l];
          mse_had += dh * dh;
        }
      }
    }
    mse_raw /= (M * kInter);
    mse_had /= (M * kInter);
    std::printf("  silu_mul_mxf4_had: max_err_raw=%.2e max_err_had=%.2e mse_raw=%.4e mse_had=%.4e (ratio=%.2fx)\n",
                max_err_raw, max_err_had, mse_raw, mse_had, mse_had > 0 ? mse_raw / mse_had : 0.0);
    expect(max_err_raw < 1e-3 && max_err_had < 1e-3, "silu_mul_mxf4_had exact FP32->FWHT32->e4m3 parity");
    CUDA_CHECK(cudaFree(d_gs));
    CUDA_CHECK(cudaFree(d_us));
    CUDA_CHECK(cudaFree(d_hq));
    CUDA_CHECK(cudaFree(d_hs));
  }

  // 4c. Full real-GPU shared-expert pipeline via moe_sh_had vs moe (M=1,4,8,9,12,16)
  // Tiny E=8 routed experts (~35 MiB total) so total test VRAM stays < 64 MiB.
  constexpr int E = 8, kMaxM = 16;
  std::vector<float> f_sh1((size_t)kInter * kDim), f_sh3((size_t)kInter * kDim), f_sh2((size_t)kDim * kInter);
  // Create heavy-tailed outlier shared-expert weights (realistic spiky channels inside 32-wide blocks)
  for (size_t i = 0; i < f_sh1.size(); ++i) f_sh1[i] = ((i % 32 == 5) ? 0.65f : 0.03f) * rand_norm(rng);
  for (size_t i = 0; i < f_sh3.size(); ++i) f_sh3[i] = ((i % 32 == 11) ? 0.65f : 0.03f) * rand_norm(rng);
  for (size_t i = 0; i < f_sh2.size(); ++i) f_sh2[i] = ((i % 32 == 7) ? 0.65f : 0.03f) * rand_norm(rng);

  std::vector<uint8_t> h_sh1_8, h_sh1_s, h_sh3_8, h_sh3_s, h_sh2_8, h_sh2_s;
  std::vector<float> d_sh1_ref, d_sh3_ref, d_sh2_ref;
  pack_tile_fp8(f_sh1, kInter, kDim, h_sh1_8, h_sh1_s, &d_sh1_ref);
  pack_tile_fp8(f_sh3, kInter, kDim, h_sh3_8, h_sh3_s, &d_sh3_ref);
  pack_tile_fp8(f_sh2, kDim, kInter, h_sh2_8, h_sh2_s, &d_sh2_ref);

  const size_t n13_4 = (size_t)kInter * kDim / 2, s13_4 = (size_t)kInter * kDim / 32;
  const size_t n2_4 = (size_t)kDim * kInter / 2, s2_4 = (size_t)kDim * kInter / 32;
  const size_t rw13_sz = (size_t)E * kInter * kDim / 2, rs13_sz = (size_t)E * kInter * kDim / 32;
  const size_t rw2_sz = (size_t)E * kDim * kInter / 2, rs2_sz = (size_t)E * kDim * kInter / 32;

  uint8_t *d_rw1, *d_rs1, *d_rw3, *d_rs3, *d_rw2, *d_rs2;
  uint8_t *d_sh1_8, *d_sh1_s, *d_sh3_8, *d_sh3_s, *d_sh2_8, *d_sh2_s;
  uint8_t *d_sh1_4r, *d_sh1_sr, *d_sh3_4r, *d_sh3_sr, *d_sh2_4r, *d_sh2_sr;
  uint8_t *d_sh1_4h, *d_sh1_sh, *d_sh3_4h, *d_sh3_sh, *d_sh2_4h, *d_sh2_sh;
  uint32_t *d_code_r, *d_code_h;
  void* d_ws;
  CUDA_CHECK(cudaMalloc(&d_rw1, rw13_sz)); CUDA_CHECK(cudaMalloc(&d_rs1, rs13_sz));
  CUDA_CHECK(cudaMalloc(&d_rw3, rw13_sz)); CUDA_CHECK(cudaMalloc(&d_rs3, rs13_sz));
  CUDA_CHECK(cudaMalloc(&d_rw2, rw2_sz));  CUDA_CHECK(cudaMalloc(&d_rs2, rs2_sz));
  CUDA_CHECK(cudaMemsetAsync(d_rw1, 0, rw13_sz, st)); CUDA_CHECK(cudaMemsetAsync(d_rs1, 127, rs13_sz, st));
  CUDA_CHECK(cudaMemsetAsync(d_rw3, 0, rw13_sz, st)); CUDA_CHECK(cudaMemsetAsync(d_rs3, 127, rs13_sz, st));
  CUDA_CHECK(cudaMemsetAsync(d_rw2, 0, rw2_sz, st));  CUDA_CHECK(cudaMemsetAsync(d_rs2, 127, rs2_sz, st));

  CUDA_CHECK(cudaMalloc(&d_sh1_8, h_sh1_8.size())); CUDA_CHECK(cudaMalloc(&d_sh1_s, h_sh1_s.size()));
  CUDA_CHECK(cudaMalloc(&d_sh3_8, h_sh3_8.size())); CUDA_CHECK(cudaMalloc(&d_sh3_s, h_sh3_s.size()));
  CUDA_CHECK(cudaMalloc(&d_sh2_8, h_sh2_8.size())); CUDA_CHECK(cudaMalloc(&d_sh2_s, h_sh2_s.size()));
  CUDA_CHECK(cudaMemcpyAsync(d_sh1_8, h_sh1_8.data(), h_sh1_8.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_sh1_s, h_sh1_s.data(), h_sh1_s.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_sh3_8, h_sh3_8.data(), h_sh3_8.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_sh3_s, h_sh3_s.data(), h_sh3_s.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_sh2_8, h_sh2_8.data(), h_sh2_8.size(), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_sh2_s, h_sh2_s.data(), h_sh2_s.size(), cudaMemcpyHostToDevice, st));

  CUDA_CHECK(cudaMalloc(&d_sh1_4r, n13_4)); CUDA_CHECK(cudaMalloc(&d_sh1_sr, s13_4));
  CUDA_CHECK(cudaMalloc(&d_sh3_4r, n13_4)); CUDA_CHECK(cudaMalloc(&d_sh3_sr, s13_4));
  CUDA_CHECK(cudaMalloc(&d_sh2_4r, n2_4));  CUDA_CHECK(cudaMalloc(&d_sh2_sr, s2_4));
  CUDA_CHECK(cudaMalloc(&d_sh1_4h, n13_4)); CUDA_CHECK(cudaMalloc(&d_sh1_sh, s13_4));
  CUDA_CHECK(cudaMalloc(&d_sh3_4h, n13_4)); CUDA_CHECK(cudaMalloc(&d_sh3_sh, s13_4));
  CUDA_CHECK(cudaMalloc(&d_sh2_4h, n2_4));  CUDA_CHECK(cudaMalloc(&d_sh2_sh, s2_4));

  dsk::quant_fp8_to_mxf4_l3_mode(d_sh1_8, d_sh1_s, d_sh1_4r, d_sh1_sr, kInter, kDim, 1, false, st);
  dsk::quant_fp8_to_mxf4_l3_mode(d_sh3_8, d_sh3_s, d_sh3_4r, d_sh3_sr, kInter, kDim, 1, false, st);
  dsk::quant_fp8_to_mxf4_l3_mode(d_sh2_8, d_sh2_s, d_sh2_4r, d_sh2_sr, kDim, kInter, 1, false, st);
  dsk::quant_fp8_to_mxf4_l3_mode(d_sh1_8, d_sh1_s, d_sh1_4h, d_sh1_sh, kInter, kDim, 1, true, st);
  dsk::quant_fp8_to_mxf4_l3_mode(d_sh3_8, d_sh3_s, d_sh3_4h, d_sh3_sh, kInter, kDim, 1, true, st);
  dsk::quant_fp8_to_mxf4_l3_mode(d_sh2_8, d_sh2_s, d_sh2_4h, d_sh2_sh, kDim, kInter, 1, true, st);

  const size_t sn13 = dsk::scale_code_words(1, kInter, kDim / 32);
  const size_t sn2 = dsk::scale_code_words(1, kDim, kInter / 32);
  CUDA_CHECK(cudaMalloc(&d_code_r, (2 * sn13 + sn2) * 4));
  CUDA_CHECK(cudaMalloc(&d_code_h, (2 * sn13 + sn2) * 4));
  int b1r, b3r, b2r, b1h, b3h, b2h;
  dsk::scale_code(d_sh1_sr, 1, kInter, kDim / 32, d_code_r, &b1r, st);
  dsk::scale_code(d_sh3_sr, 1, kInter, kDim / 32, d_code_r + sn13, &b3r, st);
  dsk::scale_code(d_sh2_sr, 1, kDim, kInter / 32, d_code_r + 2 * sn13, &b2r, st);
  dsk::scale_code(d_sh1_sh, 1, kInter, kDim / 32, d_code_h, &b1h, st);
  dsk::scale_code(d_sh3_sh, 1, kInter, kDim / 32, d_code_h + sn13, &b3h, st);
  dsk::scale_code(d_sh2_sh, 1, kDim, kInter / 32, d_code_h + 2 * sn13, &b2h, st);

  CUDA_CHECK(cudaMalloc(&d_ws, dsk::moe_workspace_bytes()));
  CUDA_CHECK(cudaMemsetAsync(d_ws, 0, dsk::moe_workspace_bytes(), st));

  // Outlier activations through real ops::rmsnorm_5120_had_quant (false vs true)
  std::vector<__nv_bfloat16> h_yraw((size_t)kMaxM * kDim), h_nw(kDim), h_ynorm((size_t)kMaxM * kDim);
  for (int c = 0; c < kDim; ++c) h_nw[c] = __float2bfloat16_rn(1.0f);
  for (int m = 0; m < kMaxM; ++m)
    for (int c = 0; c < kDim; ++c) {
      const float amp = (c % 32 == 5 || c % 32 == 11) ? 18.0f : 0.45f;
      h_yraw[(size_t)m * kDim + c] = __float2bfloat16_rn(amp * rand_norm(rng));
    }

  __nv_bfloat16 *d_yraw, *d_nw, *d_ynorm;
  uint8_t *d_yq, *d_ys, *d_yq_h, *d_ys_h;
  int* d_idx;
  float *d_wts, *d_out_r, *d_out_h;
  CUDA_CHECK(cudaMalloc(&d_yraw, h_yraw.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_ynorm, h_ynorm.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_yq, (size_t)kMaxM * kDim));
  CUDA_CHECK(cudaMalloc(&d_ys, (size_t)kMaxM * kDim / 32));
  CUDA_CHECK(cudaMalloc(&d_yq_h, (size_t)kMaxM * kDim));
  CUDA_CHECK(cudaMalloc(&d_ys_h, (size_t)kMaxM * kDim / 32));
  CUDA_CHECK(cudaMalloc(&d_idx, (size_t)kMaxM * 6 * 4));
  CUDA_CHECK(cudaMalloc(&d_wts, (size_t)kMaxM * 6 * 4));
  CUDA_CHECK(cudaMalloc(&d_out_r, (size_t)kMaxM * kDim * 4));
  CUDA_CHECK(cudaMalloc(&d_out_h, (size_t)kMaxM * kDim * 4));
  CUDA_CHECK(cudaMemcpyAsync(d_yraw, h_yraw.data(), h_yraw.size() * 2, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice, st));

  std::vector<int> h_idx((size_t)kMaxM * 6);
  std::vector<float> h_wts((size_t)kMaxM * 6, 0.f);
  for (int m = 0; m < kMaxM; ++m)
    for (int k = 0; k < 6; ++k) h_idx[m * 6 + k] = k;
  CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice, st));

  model::ops::rmsnorm_5120_had_quant(d_yraw, d_nw, kMaxM, 1e-6f, false, d_ynorm, d_yq, d_ys, st);
  model::ops::rmsnorm_5120_had_quant(d_yraw, d_nw, kMaxM, 1e-6f, true, nullptr, d_yq_h, d_ys_h, st);
  CUDA_CHECK(cudaMemcpyAsync(h_ynorm.data(), d_ynorm, h_ynorm.size() * 2, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  // Unquantized FP32 reference for all 16 rows
  std::vector<float> ref((size_t)kMaxM * kDim, 0.f);
  for (int m = 0; m < kMaxM; ++m) {
    std::vector<float> h_act(kInter);
    for (int j = 0; j < kInter; ++j) {
      float g = 0.f, u = 0.f;
      for (int c = 0; c < kDim; ++c) {
        const float xv = __bfloat162float(h_ynorm[(size_t)m * kDim + c]);
        g += xv * d_sh1_ref[(size_t)j * kDim + c];
        u += xv * d_sh3_ref[(size_t)j * kDim + c];
      }
      g = fminf(g, 10.f);
      u = fminf(fmaxf(u, -10.f), 10.f);
      h_act[j] = g / (1.0f + expf(-g)) * u;
    }
    for (int o = 0; o < kDim; ++o) {
      float s = 0.f;
      for (int j = 0; j < kInter; ++j) s += h_act[j] * d_sh2_ref[(size_t)o * kInter + j];
      ref[(size_t)m * kDim + o] = s;
    }
  }

  dsk::MoeWeights w_raw{d_rw1, d_rs1, d_rw3, d_rs3, d_rw2, d_rs2,
                        d_sh1_8, d_sh1_s, d_sh3_8, d_sh3_s, d_sh2_8, d_sh2_s,
                        {}, {}, {},
                        d_sh1_4r, d_sh1_sr, d_sh3_4r, d_sh3_sr, d_sh2_4r, d_sh2_sr,
                        {d_code_r, (uint32_t)b1r * 0x01010101u},
                        {d_code_r + sn13, (uint32_t)b3r * 0x01010101u},
                        {d_code_r + 2 * sn13, (uint32_t)b2r * 0x01010101u}};
  dsk::MoeWeights w_had{d_rw1, d_rs1, d_rw3, d_rs3, d_rw2, d_rs2,
                        d_sh1_8, d_sh1_s, d_sh3_8, d_sh3_s, d_sh2_8, d_sh2_s,
                        {}, {}, {},
                        d_sh1_4h, d_sh1_sh, d_sh3_4h, d_sh3_sh, d_sh2_4h, d_sh2_sh,
                        {d_code_h, (uint32_t)b1h * 0x01010101u},
                        {d_code_h + sn13, (uint32_t)b3h * 0x01010101u},
                        {d_code_h + 2 * sn13, (uint32_t)b2h * 0x01010101u}};

  bool all_mse_ok = true;
  bool all_finite = true;
  for (int M : {1, 4, 8, 9, 12, 16}) {
    dsk::MoeCfg mc{};
    mc.down = M == 1 ? 2 : 4;
    std::vector<float> out_r((size_t)M * kDim), out_h((size_t)M * kDim);
    dsk::moe(d_yq, d_ys, M, d_idx, d_wts, w_raw, d_ws, d_out_r, mc, st);
    CUDA_CHECK(cudaMemcpyAsync(out_r.data(), d_out_r, out_r.size() * 4, cudaMemcpyDeviceToHost, st));
    dsk::moe_sh_had(d_yq, d_ys, d_yq_h, d_ys_h, M, d_idx, d_wts, w_had, d_ws, d_out_h, mc, st);
    CUDA_CHECK(cudaMemcpyAsync(out_h.data(), d_out_h, out_h.size() * 4, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    double mr = 0.0, mh = 0.0;
    for (size_t i = 0; i < out_r.size(); ++i) {
      if (!std::isfinite(out_r[i]) || !std::isfinite(out_h[i])) all_finite = false;
      const double dr = (double)out_r[i] - ref[i];
      const double dh = (double)out_h[i] - ref[i];
      mr += dr * dr;
      mh += dh * dh;
    }
    mr /= out_r.size();
    mh /= out_h.size();
    const double gain = mh > 0.0 ? mr / mh : 0.0;
    std::printf("  sh4 M=%2d: mse_raw=%.4e mse_had=%.4e (gain=%.2fx)\n", M, mr, mh, gain);
    if (gain < 3.5) all_mse_ok = false;
  }
  expect(all_finite, "all moe_sh_had outputs finite across M=1,4,8,9,12,16");
  expect(all_mse_ok, "Shared-Expert H_32 achieves >= 3.5x lower MSE vs unrotated MXFP4 across M=1,4,8,9,12,16");

  // 4d. Zero crosstalk into routed experts + 0-bit FP8 fallback safety (poison sh_xq/sh_xs)
  {
    CUDA_CHECK(cudaMemsetAsync(d_rw1, 0x22, rw13_sz, st));
    CUDA_CHECK(cudaMemsetAsync(d_rw3, 0x23, rw13_sz, st));
    CUDA_CHECK(cudaMemsetAsync(d_rw2, 0x21, rw2_sz, st));
    CUDA_CHECK(cudaMemsetAsync(d_sh1_4h, 0, n13_4, st));
    CUDA_CHECK(cudaMemsetAsync(d_sh3_4h, 0, n13_4, st));
    CUDA_CHECK(cudaMemsetAsync(d_sh2_4h, 0, n2_4, st));
    CUDA_CHECK(cudaMemsetAsync(d_sh1_4r, 0, n13_4, st));
    CUDA_CHECK(cudaMemsetAsync(d_sh3_4r, 0, n13_4, st));
    CUDA_CHECK(cudaMemsetAsync(d_sh2_4r, 0, n2_4, st));
    std::vector<float> nz_wts((size_t)kMaxM * 6, 1.0f / 6.0f);
    CUDA_CHECK(cudaMemcpyAsync(d_wts, nz_wts.data(), nz_wts.size() * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(d_yq_h, 0x5A, (size_t)kMaxM * kDim, st));
    CUDA_CHECK(cudaMemsetAsync(d_ys_h, 130, (size_t)kMaxM * kDim / 32, st));

    bool routed_exact = true, fp8_exact = true;
    dsk::MoeWeights w_fp8 = w_had;
    w_fp8.sh_w1_4 = w_fp8.sh_w3_4 = w_fp8.sh_w2_4 = nullptr;
    for (int M : {1, 8, 9, 16}) {
      dsk::MoeCfg mc{};
      mc.down = M == 1 ? 2 : 4;
      std::vector<uint32_t> a((size_t)M * kDim), b((size_t)M * kDim);
      dsk::moe(d_yq, d_ys, M, d_idx, d_wts, w_raw, d_ws, d_out_r, mc, st);
      dsk::moe_sh_had(d_yq, d_ys, d_yq_h, d_ys_h, M, d_idx, d_wts, w_had, d_ws, d_out_h, mc, st);
      CUDA_CHECK(cudaMemcpyAsync(a.data(), d_out_r, a.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(b.data(), d_out_h, b.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      if (a != b) routed_exact = false;

      dsk::moe(d_yq, d_ys, M, d_idx, d_wts, w_fp8, d_ws, d_out_r, mc, st);
      dsk::moe_sh_had(d_yq, d_ys, d_yq_h, d_ys_h, M, d_idx, d_wts, w_fp8, d_ws, d_out_h, mc, st);
      CUDA_CHECK(cudaMemcpyAsync(a.data(), d_out_r, a.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(b.data(), d_out_h, b.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      if (a != b) fp8_exact = false;
    }
    expect(routed_exact, "0-bit routed-expert isolation with poisoned sh_xq/sh_xs (M=1,8,9,16)");
    expect(fp8_exact, "0-bit FP8 shared-expert fallback safety with poisoned sh_xq/sh_xs (M=1,8,9,16)");
  }

  // 4e. Exact algebraic equivalence (X H_32)(W H_32)^T == X W^T in FP32 with H_32-clean blocks
  {
    std::vector<float> xv(kDim), wv(kDim);
    for (int c = 0; c < kDim; ++c) {
      xv[c] = rand_norm(rng);
      wv[c] = rand_norm(rng);
    }
    double dot0 = 0.0, dot1 = 0.0;
    for (int b = 0; b < kDim; b += 32) {
      float xr[32], wr[32];
      for (int i = 0; i < 32; ++i) {
        dot0 += (double)xv[b + i] * wv[b + i];
        xr[i] = xv[b + i];
        wr[i] = wv[b + i];
      }
      dsk::fwht32_inplace(xr);
      dsk::fwht32_inplace(wr);
      for (int i = 0; i < 32; ++i) dot1 += (double)xr[i] * wr[i];
    }
    expect(fabs(dot0 - dot1) < 1e-3, "exact mathematical orthogonality (X H_32)(W H_32)^T == X W^T");
  }

  CUDA_CHECK(cudaFree(d_rw1)); CUDA_CHECK(cudaFree(d_rs1));
  CUDA_CHECK(cudaFree(d_rw3)); CUDA_CHECK(cudaFree(d_rs3));
  CUDA_CHECK(cudaFree(d_rw2)); CUDA_CHECK(cudaFree(d_rs2));
  CUDA_CHECK(cudaFree(d_sh1_8)); CUDA_CHECK(cudaFree(d_sh1_s));
  CUDA_CHECK(cudaFree(d_sh3_8)); CUDA_CHECK(cudaFree(d_sh3_s));
  CUDA_CHECK(cudaFree(d_sh2_8)); CUDA_CHECK(cudaFree(d_sh2_s));
  CUDA_CHECK(cudaFree(d_sh1_4r)); CUDA_CHECK(cudaFree(d_sh1_sr));
  CUDA_CHECK(cudaFree(d_sh3_4r)); CUDA_CHECK(cudaFree(d_sh3_sr));
  CUDA_CHECK(cudaFree(d_sh2_4r)); CUDA_CHECK(cudaFree(d_sh2_sr));
  CUDA_CHECK(cudaFree(d_sh1_4h)); CUDA_CHECK(cudaFree(d_sh1_sh));
  CUDA_CHECK(cudaFree(d_sh3_4h)); CUDA_CHECK(cudaFree(d_sh3_sh));
  CUDA_CHECK(cudaFree(d_sh2_4h)); CUDA_CHECK(cudaFree(d_sh2_sh));
  CUDA_CHECK(cudaFree(d_code_r)); CUDA_CHECK(cudaFree(d_code_h));
  CUDA_CHECK(cudaFree(d_ws));
  CUDA_CHECK(cudaFree(d_yraw)); CUDA_CHECK(cudaFree(d_nw)); CUDA_CHECK(cudaFree(d_ynorm));
  CUDA_CHECK(cudaFree(d_yq)); CUDA_CHECK(cudaFree(d_ys));
  CUDA_CHECK(cudaFree(d_yq_h)); CUDA_CHECK(cudaFree(d_ys_h));
  CUDA_CHECK(cudaFree(d_idx)); CUDA_CHECK(cudaFree(d_wts));
  CUDA_CHECK(cudaFree(d_out_r)); CUDA_CHECK(cudaFree(d_out_h));
  CUDA_CHECK(cudaStreamDestroy(st));
}

}  // namespace

int main() {
  test_ced_min_skip();
  test_ced_pyramid();
  test_idx_topk_min_seq();
  test_shared_expert_hadamard_gpu();
  std::printf("\nSUMMARY: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}

