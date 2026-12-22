// Wave 5 Phase H: Live End-to-End EcoSpec Tree Execution + Mid-Stream Speculative Jump-Forward FSM Injection
// Standalone GPU + CPU verification suite (compiled directly with stock CUDA 13.0 nvcc without touching CMakeLists.txt).
//
// Coverage:
//   [Suite 1] Live EcoSpec GPU depth-0 top-2 extraction (eco_extract_top2_local_gpu + eco_merge_top2_gpu, 0 extra GEMMs)
//   [Suite 2] Live EcoSpec embed-cosine filter + sibling packing + GPU k_eco_resolve + zero-KV-pollution rollback
//             + greedy & stochastic (seeded + residual rejection) 100% mathematical losslessness
//   [Suite 3] fe::kJumpForward=0x05 exact wire contract + adversarial validation (size/bounds/OOB-vocab/stale req_id)
//             + JumpForwardQueue / CopySrc high-priority draft injection + spec_batch_layout mode=2 + lossless flush
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "common/frontend_protocol.h"
#include "dspark/dspark.h"
#include "engram/engram.h"
#include "model/spec.h"
#include "model/spec_batch.h"
#include "server/copy.h"

#define CHECK_EQ(cond, ...)                                                           \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                     \
      std::fprintf(stderr, __VA_ARGS__);                                              \
      std::fprintf(stderr, "\n");                                                     \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)

namespace {

// =================================================================================================
// SUITE 1: Live EcoSpec GPU Depth-0 Top-2 Extraction (4 TP ranks x 32320 = 129280 vocab, 0 extra GEMMs)
// =================================================================================================
void test_suite1_dspark_eco_top2() {
  std::printf("\n=== [Suite 1] Live EcoSpec GPU Depth-0 Top-2 Extraction (dspark.cu) ===\n");
  constexpr int kR = dspark::kRanks;
  constexpr int kVR = dspark::kVocabRank;
  constexpr int kV = dspark::kVocab;

  float* d_dl = nullptr;
  dspark::EcoRankTop2* d_cta = nullptr;
  unsigned* d_ctr = nullptr;
  dspark::EcoRankTop2* d_grec = nullptr;
  int* d_prim = nullptr;
  dspark::EcoSibPair* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_dl, (size_t)kVR * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cta, (size_t)dspark::kEcoTop2Ctas * sizeof(dspark::EcoRankTop2)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(unsigned)));
  CUDA_CHECK(cudaMalloc(&d_grec, (size_t)kR * sizeof(dspark::EcoRankTop2)));
  CUDA_CHECK(cudaMalloc(&d_prim, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(dspark::EcoSibPair)));
  CUDA_CHECK(cudaMemset(d_ctr, 0, sizeof(unsigned)));

  std::mt19937 rng(20261220);
  std::normal_distribution<float> nd(0.0f, 1.8f);
  std::vector<float> h_logits(kV);

  struct Case {
    const char* name;
    int t1, t2;
    float v1, v2;
    int coupled_prim;  // < 0: standard greedy primary; >= 0: simulate Gumbel-coupled primary != argmax
  };
  const Case cases[] = {
      {"distinct_ranks_peaked", 1024, 98765, 11.5f, 10.2f, -1},
      {"same_rank_close", 65000, 65001, 9.4f, 9.1f, -1},
      {"exact_tie_lowest_id_wins", 70000, 3000, 10.0f, 10.0f, -1},  // 3000 < 70000 must be tok1!
      {"last_rank_tail", kV - 1, kV - 2, 12.0f, 11.3f, -1},
      {"coupled_primary_override", 40000, 80000, 10.8f, 9.9f, 12345},
  };

  for (const Case& tc : cases) {
    for (int i = 0; i < kV; ++i) h_logits[i] = nd(rng) - 3.0f;
    // Sprinkle -INFINITY / NaN sentinels to verify robustness
    h_logits[17] = -INFINITY;
    h_logits[kVR + 33] = NAN;
    h_logits[tc.t1] = tc.v1;
    h_logits[tc.t2] = tc.v2;

    // FP64 CPU reference across all 129,280 logits
    double ref_v1 = -1e300, ref_v2 = -1e300;
    int ref_id1 = 1 << 30, ref_id2 = 1 << 30;
    auto better_ref = [](double va, int ia, double vb, int ib) { return va > vb || (va == vb && ia < ib); };
    for (int i = 0; i < kV; ++i) {
      if (!std::isfinite(h_logits[i])) continue;
      const double v = (double)h_logits[i];
      if (better_ref(v, i, ref_v1, ref_id1)) {
        ref_v2 = ref_v1, ref_id2 = ref_id1;
        ref_v1 = v, ref_id1 = i;
      } else if (better_ref(v, i, ref_v2, ref_id2)) {
        ref_v2 = v, ref_id2 = i;
      }
    }
    double ref_z = 0.0;
    for (int i = 0; i < kV; ++i) {
      if (std::isfinite(h_logits[i])) ref_z += std::exp((double)h_logits[i] - ref_v1);
    }
    const double ref_p1 = 1.0 / ref_z;
    const double ref_p2 = std::exp(ref_v2 - ref_v1) / ref_z;

    // Simulate 4 TP ranks extracting local top-2 independently into d_grec[0..3]
    for (int r = 0; r < kR; ++r) {
      CUDA_CHECK(cudaMemcpy(d_dl, h_logits.data() + (size_t)r * kVR, (size_t)kVR * sizeof(float),
                            cudaMemcpyHostToDevice));
      dspark::eco_extract_top2_local_gpu(d_dl, kVR, r * kVR, d_cta, d_ctr, d_grec + r, 0);
    }
    if (tc.coupled_prim >= 0) {
      CUDA_CHECK(cudaMemcpy(d_prim, &tc.coupled_prim, sizeof(int), cudaMemcpyHostToDevice));
      dspark::eco_merge_top2_gpu(d_grec, kR, d_prim, d_out, 0);
    } else {
      dspark::eco_merge_top2_gpu(d_grec, kR, nullptr, d_out, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    dspark::EcoSibPair got{};
    CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost));

    if (tc.coupled_prim >= 0) {
      CHECK_EQ(got.tok1 == tc.coupled_prim && got.tok2 == ref_id1,
               "[%s] coupled override mismatch: got=(%d,%d) exp=(%d,%d)", tc.name, got.tok1, got.tok2, tc.coupled_prim,
               ref_id1);
      CHECK_EQ(std::fabs((double)got.prob2 - ref_p1) < 2e-5,
               "[%s] coupled prob2 mismatch: got=%.6f ref=%.6f", tc.name, got.prob2, ref_p1);
    } else {
      CHECK_EQ(got.tok1 == ref_id1 && got.tok2 == ref_id2 && got.tok1 != got.tok2,
               "[%s] top-2 id mismatch: got=(%d,%d) ref=(%d,%d)", tc.name, got.tok1, got.tok2, ref_id1, ref_id2);
      CHECK_EQ(std::fabs((double)got.logit1 - ref_v1) < 1e-5 && std::fabs((double)got.logit2 - ref_v2) < 1e-5,
               "[%s] logit mismatch", tc.name);
      CHECK_EQ(std::fabs((double)got.prob1 - ref_p1) < 2e-5 && std::fabs((double)got.prob2 - ref_p2) < 2e-5,
               "[%s] prob mismatch: got=(%.6f,%.6f) ref=(%.6f,%.6f)", tc.name, got.prob1, got.prob2, ref_p1, ref_p2);
    }
    std::printf("  [1:%s] tok1=%d (p=%.4f), tok2=%d (p=%.4f) -> PASS\n", tc.name, got.tok1, got.prob1, got.tok2,
                got.prob2);
  }

  CUDA_CHECK(cudaFree(d_dl));
  CUDA_CHECK(cudaFree(d_cta));
  CUDA_CHECK(cudaFree(d_ctr));
  CUDA_CHECK(cudaFree(d_grec));
  CUDA_CHECK(cudaFree(d_prim));
  CUDA_CHECK(cudaFree(d_out));
}

// =================================================================================================
// SUITE 2: Live EcoSpec Embed Filter, GPU Resolution, Zero-KV-Pollution Rollback, Greedy + Stochastic Exactness
// =================================================================================================
void test_suite2_ecospec_live_resolve_and_kv() {
  std::printf("\n=== [Suite 2] Live EcoSpec Embed Filter, Sibling Packing/Rescue & Zero-KV-Pollution Rollback ===\n");
  using namespace model;
  using namespace model::ops;

  // ---- 2A: Real GPU BF16 embedding cosine similarity + eco_filter_sibling_embed ----
  {
    constexpr int kNToks = 4;
    std::vector<uint16_t> h_emb((size_t)kNToks * kDim);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> base(kDim), orth(kDim);
    for (int i = 0; i < kDim; ++i) base[i] = nd(rng);
    // Construct vector orthogonal to base
    double dot_bo = 0.0, n_b = 0.0;
    for (int i = 0; i < kDim; ++i) {
      orth[i] = nd(rng);
      dot_bo += (double)base[i] * orth[i];
      n_b += (double)base[i] * base[i];
    }
    double n_o = 0.0;
    for (int i = 0; i < kDim; ++i) {
      orth[i] -= (float)(dot_bo / n_b) * base[i];
      n_o += (double)orth[i] * orth[i];
    }
    const float inv_nb = (float)(1.0 / std::sqrt(n_b)), inv_no = (float)(1.0 / std::sqrt(n_o));
    for (int i = 0; i < kDim; ++i) base[i] *= inv_nb, orth[i] *= inv_no;
    auto set_row = [&](int tok, float a, float b) {
      for (int i = 0; i < kDim; ++i) {
        const float v = a * base[i] + b * orth[i];
        h_emb[(size_t)tok * kDim + i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
      }
    };
    set_row(0, 1.0f, 0.0f);    // primary token
    set_row(1, 1.0f, 0.0f);    // identical -> cos = 1.0
    set_row(2, 0.8f, 0.6f);    // correlated -> cos ~ 0.8
    set_row(3, 0.0f, 1.0f);    // orthogonal -> cos ~ 0.0

    uint16_t* d_emb = nullptr;
    float* d_cos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_cos, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    auto run_cos = [&](int t1, int t2) -> float {
      model::detail::eco_embed_cos_gpu(d_emb, t1, t2, d_cos, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      float out = 0.f;
      CUDA_CHECK(cudaMemcpy(&out, d_cos, sizeof(float), cudaMemcpyDeviceToHost));
      return out;
    };
    const float c01 = run_cos(0, 1);
    const float c02 = run_cos(0, 2);
    const float c03 = run_cos(0, 3);
    CHECK_EQ(std::fabs(c01 - 1.0f) < 1e-3f, "cos(0,1)=%.5f", c01);
    CHECK_EQ(std::fabs(c02 - 0.8f) < 5e-3f, "cos(0,2)=%.5f", c02);
    CHECK_EQ(std::fabs(c03) < 5e-3f, "cos(0,3)=%.5f", c03);

    const EcoFilterResult f_admit = eco_filter_sibling_embed(1 + 5 + 1, 0.25f, c02, 6, 0.5f, 0.08f);
    const EcoFilterResult f_orth_rej = eco_filter_sibling_embed(1 + 5 + 1, 0.25f, c03, 6, 0.5f, 0.08f);
    const EcoFilterResult f_full_rej = eco_filter_sibling_embed(1 + 6 + 1, 0.45f, c01, 6, 0.5f, 0.08f);
    const EcoFilterResult f_lowp_rej = eco_filter_sibling_embed(1 + 4 + 1, 0.05f, c01, 6, 0.5f, 0.08f);
    CHECK_EQ(f_admit.admit && f_admit.est_marginal_ms < 0.5f, "correlated sibling should admit");
    CHECK_EQ(!f_orth_rej.admit, "orthogonal high-cost sibling must reject");
    CHECK_EQ(!f_full_rej.admit, "sibling exceeding kLowRows=8 must reject");
    CHECK_EQ(!f_lowp_rej.admit, "low-prob sibling must reject");
    std::printf("  [2A] GPU BF16 embed cosine (1.0=%.4f, 0.8=%.4f, 0.0=%.4f) + filter guards: PASS\n", c01, c02, c03);
    CUDA_CHECK(cudaFree(d_emb));
    CUDA_CHECK(cudaFree(d_cos));
  }

  // ---- 2B: Real GPU k_eco_resolve + zero-KV-pollution bidirectional ring sync across all 3 outcomes ----
  {
    StepIn* d_in = nullptr;
    SpecState* d_ss = nullptr;
    EcoStepPlan* d_plan = nullptr;
    EcoStepPlan* d_res_out = nullptr;
    int32_t* d_fb = nullptr;
    SampleOut* d_outs = nullptr;
    uint16_t* d_mh = nullptr;
    uint64_t* d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, sizeof(StepIn)));
    CUDA_CHECK(cudaMalloc(&d_ss, sizeof(SpecState)));
    CUDA_CHECK(cudaMalloc(&d_plan, sizeof(EcoStepPlan)));
    CUDA_CHECK(cudaMalloc(&d_res_out, (size_t)kOutSlots * sizeof(EcoStepPlan)));
    CUDA_CHECK(cudaMalloc(&d_fb, (size_t)kMaxSessRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outs, (size_t)kOutSlots * sizeof(SampleOut)));
    CUDA_CHECK(cudaMalloc(&d_mh, (size_t)kMaxSessRows * dspark::kMainK * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_stats, 4 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_stats, 0, 4 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_ss, 0, sizeof(SpecState)));
    CUDA_CHECK(cudaMemset(d_res_out, 0, (size_t)kOutSlots * sizeof(EcoStepPlan)));
    CUDA_CHECK(cudaMemset(d_outs, 0, (size_t)kOutSlots * sizeof(SampleOut)));

    // 4 layers x 2 physical units KV rings to prove ZERO sibling/primary KV pollution on every outcome
    constexpr int kTestLayers = 4;
    constexpr int kUnits = 2;
    const size_t lay_kv_stride = (size_t)kUnits * detail::kRingKvBytes;
    const size_t lay_sc_stride = (size_t)kUnits * detail::kRingScBytes;
    uint8_t *d_rkv = nullptr, *d_rsc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rkv, (size_t)kTestLayers * lay_kv_stride));
    CUDA_CHECK(cudaMalloc(&d_rsc, (size_t)kTestLayers * lay_sc_stride));

    std::vector<uint8_t> h_rkv((size_t)kTestLayers * lay_kv_stride, 0);
    std::vector<uint8_t> h_rsc((size_t)kTestLayers * lay_sc_stride, 0);
    auto fill_pos = [&](int u, int p, uint8_t tag) {
      const int rs = p & (attn::kRing - 1);
      for (int L = 0; L < kTestLayers; ++L) {
        std::memset(h_rkv.data() + (size_t)L * lay_kv_stride + (size_t)u * detail::kRingKvBytes + (size_t)rs * kHead,
                    tag, kHead);
        std::memset(h_rsc.data() + (size_t)L * lay_sc_stride + (size_t)u * detail::kRingScBytes + (size_t)rs * 16,
                    tag, 16);
      }
    };
    auto check_pos = [&](const std::vector<uint8_t>& rkv, const std::vector<uint8_t>& rsc, int u, int p, uint8_t exp,
                         const char* what) {
      const int rs = p & (attn::kRing - 1);
      for (int L = 0; L < kTestLayers; ++L) {
        const uint8_t* kp = rkv.data() + (size_t)L * lay_kv_stride + (size_t)u * detail::kRingKvBytes + (size_t)rs * kHead;
        const uint8_t* sp = rsc.data() + (size_t)L * lay_sc_stride + (size_t)u * detail::kRingScBytes + (size_t)rs * 16;
        for (int c = 0; c < kHead; ++c) CHECK_EQ(kp[c] == exp, "%s KV byte mismatch L=%d u=%d p=%d: got=%02x exp=%02x", what, L, u, p, kp[c], exp);
        for (int c = 0; c < 16; ++c) CHECK_EQ(sp[c] == exp, "%s SC byte mismatch L=%d u=%d p=%d: got=%02x exp=%02x", what, L, u, p, sp[c], exp);
      }
    };

    // Common step layout: P = 30, primary_rows = 4 ([root=10, d1=100, d2=101, d3=102] in u=0),
    // shadow branch rows [4: root=10@30, 5: sib=200@31] in u=1.
    constexpr int P = 30;
    auto run_case = [&](int step_id, const int32_t fb_vals[6], int exp_rows, int exp_bonus, bool exp_rescued,
                        const char* cname) {
      std::fill(h_rkv.begin(), h_rkv.end(), 0xEE);
      std::fill(h_rsc.begin(), h_rsc.end(), 0xEE);
      for (int p = 0; p < P; ++p) {
        fill_pos(0, p, 0x11);
        fill_pos(1, p, 0x11);
      }
      // Simulated forward_rows outputs into isolated units u=0 (primary) and u=1 (shadow):
      fill_pos(0, P, 0xA0);      // bonus@P
      fill_pos(0, P + 1, 0xB1);  // d1@P+1
      fill_pos(0, P + 2, 0xB2);  // d2@P+2
      fill_pos(0, P + 3, 0xB3);  // d3@P+3
      fill_pos(1, P, 0xA0);      // shadow bonus@P
      fill_pos(1, P + 1, 0xC2);  // shadow sibling tok2@P+1
      CUDA_CHECK(cudaMemcpy(d_rkv, h_rkv.data(), h_rkv.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_rsc, h_rsc.data(), h_rsc.size(), cudaMemcpyHostToDevice));

      auto hin_p = std::make_unique<StepIn>();
      StepIn& hin = *hin_p;
      hin.step = (uint32_t)step_id;
      hin.spec = kSpecVerify;
      hin.force = -1;
      hin.rows = 6;
      const int32_t toks[6] = {10, 100, 101, 102, 10, 200};
      const int32_t poss[6] = {P, P + 1, P + 2, P + 3, P, P + 1};
      const int32_t slots[6] = {0, 0, 0, 0, 1, 1};
      for (int r = 0; r < 6; ++r) hin.tokens[r] = toks[r], hin.pos[r] = poss[r], hin.slot[r] = slots[r];
      CUDA_CHECK(cudaMemcpy(d_in, &hin, sizeof(StepIn), cudaMemcpyHostToDevice));

      EcoStepPlan pl{};
      pl.active = 1;
      pl.primary_rows = 4;
      pl.total_rows = 6;
      pl.sib_root_row = 4;
      pl.sib_row = 5;
      pl.pos0 = P;
      pl.primary_u = 0;
      pl.shadow_u = 1;
      pl.root_tok = 10;
      pl.prim_tok = 100;
      pl.sib_tok = 200;
      pl.prim_prob = 0.55f;
      pl.sib_prob = 0.30f;
      CUDA_CHECK(cudaMemcpy(d_plan, &pl, sizeof(EcoStepPlan), cudaMemcpyHostToDevice));

      // Verify CPU reference eco_resolve_solo_step agrees with expected!
      const EcoVerifyOut cpu_vo = eco_resolve_solo_step(pl, toks, fb_vals);
      CHECK_EQ(cpu_vo.num_emitted == exp_rows && cpu_vo.sibling_survived == exp_rescued &&
                   cpu_vo.accepted_tokens[cpu_vo.num_emitted - 1] == exp_bonus,
               "[%s] CPU eco_resolve_solo_step mismatch", cname);

      auto hout_p = std::make_unique<SampleOut>();
      SampleOut& hout = *hout_p;
      hout.n_top = 2;
      for (int r = 0; r < 6; ++r) {
        hout.row[r] = SampleRow{fb_vals[r], -0.1f * (r + 1), 10.f + r, 0};
        hout.top_id[r][0] = fb_vals[r];
        hout.top_id[r][1] = fb_vals[r] + 7;
        hout.top_lp[r][0] = -0.1f * (r + 1);
        hout.top_lp[r][1] = -2.0f - r;
      }
      CUDA_CHECK(cudaMemcpy(d_outs + (step_id % kOutSlots), &hout, sizeof(SampleOut), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_fb, fb_vals, 6 * sizeof(int32_t), cudaMemcpyHostToDevice));

      // Distinct per-row main_hidden patterns so we verify mh[sib_row] -> mh[1] copy on rescue!
      std::vector<uint16_t> h_mh((size_t)kMaxSessRows * dspark::kMainK);
      for (int r = 0; r < 6; ++r)
        std::fill(h_mh.begin() + (size_t)r * dspark::kMainK, h_mh.begin() + (size_t)(r + 1) * dspark::kMainK,
                  (uint16_t)(0x3000u + r));
      CUDA_CHECK(cudaMemcpy(d_mh, h_mh.data(), h_mh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

      // Run real GPU k_eco_resolve!
      model::detail::eco_resolve_solo_gpu(d_in, d_ss, d_plan, d_fb, d_outs, d_mh, d_res_out, d_stats, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      auto in_after_p = std::make_unique<StepIn>();
      StepIn& in_after = *in_after_p;
      auto ss_after_p = std::make_unique<SpecState>();
      SpecState& ss_after = *ss_after_p;
      auto out_after_p = std::make_unique<SampleOut>();
      SampleOut& out_after = *out_after_p;
      EcoStepPlan res_after{};
      int32_t fb_after[6]{};
      CUDA_CHECK(cudaMemcpy(&in_after, d_in, sizeof(StepIn), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&ss_after, d_ss, sizeof(SpecState), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&out_after, d_outs + (step_id % kOutSlots), sizeof(SampleOut), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&res_after, d_res_out + (step_id % kOutSlots), sizeof(EcoStepPlan), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(fb_after, d_fb, 6 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_mh.data(), d_mh, h_mh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

      for (int r = 0; r < kMaxSessRows; ++r)
        CHECK_EQ(in_after.slot[r] == 0, "[%s] in->slot[%d] not restored to primary_u=0!", cname, r);
      CHECK_EQ(out_after.rows == exp_rows && ss_after.count == exp_rows && ss_after.pos0 == P &&
                   ss_after.bonus == exp_bonus && (res_after.rescued != 0) == exp_rescued,
               "[%s] GPU resolve mismatch: rows=%d(exp %d) bonus=%d(exp %d) rescued=%d(exp %d)", cname, out_after.rows,
               exp_rows, ss_after.bonus, exp_bonus, res_after.rescued, (int)exp_rescued);

      // Run directional KV sync matching k_eco_kv_sync!
      if (exp_rescued) {
        CHECK_EQ(out_after.row[1].token == fb_vals[5] && fb_after[1] == fb_vals[5] &&
                     out_after.top_id[1][0] == fb_vals[5] && out_after.top_id[1][1] == fb_vals[5] + 7,
                 "[%s] rescued row[1]/top_id mismatch", cname);
        // Verify mh[1] == old mh[5] (0x3005), mh[0] untouched (0x3000)
        CHECK_EQ(h_mh[0] == 0x3000u && h_mh[dspark::kMainK] == 0x3005u && h_mh[2 * dspark::kMainK - 1] == 0x3005u,
                 "[%s] rescued main_hidden copy mismatch", cname);
        model::detail::eco_kv_sync_ring_gpu(d_rkv, d_rsc, kTestLayers, lay_kv_stride, lay_sc_stride, 1, 0, P + 1, 1, 0);
      } else {
        CHECK_EQ(h_mh[dspark::kMainK] == 0x3001u, "[%s] non-rescue corrupted mh[1]", cname);
        model::detail::eco_kv_sync_ring_gpu(d_rkv, d_rsc, kTestLayers, lay_kv_stride, lay_sc_stride, 0, 1, P, exp_rows, 0);
      }
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint8_t> rkv_after(h_rkv.size()), rsc_after(h_rsc.size());
      CUDA_CHECK(cudaMemcpy(rkv_after.data(), d_rkv, rkv_after.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rsc_after.data(), d_rsc, rsc_after.size(), cudaMemcpyDeviceToHost));

      // Verify ZERO KV pollution on BOTH units!
      for (int p = 0; p < P; ++p) {
        check_pos(rkv_after, rsc_after, 0, p, 0x11, cname);
        check_pos(rkv_after, rsc_after, 1, p, 0x11, cname);
      }
      check_pos(rkv_after, rsc_after, 0, P, 0xA0, cname);
      check_pos(rkv_after, rsc_after, 1, P, 0xA0, cname);
      if (exp_rescued) {
        // Primary u=0 at P+1 MUST hold sibling KV (0xC2), ZERO primary d1 (0xB1) residue!
        check_pos(rkv_after, rsc_after, 0, P + 1, 0xC2, cname);
        check_pos(rkv_after, rsc_after, 1, P + 1, 0xC2, cname);
      } else if (exp_rows >= 2) {
        // Primary won: u=0 and synced u=1 hold primary KV (0xB1..), ZERO sibling (0xC2) residue!
        const uint8_t ptags[3] = {0xB1, 0xB2, 0xB3};
        for (int j = 1; j < exp_rows; ++j) {
          check_pos(rkv_after, rsc_after, 0, P + j, ptags[j - 1], cname);
          check_pos(rkv_after, rsc_after, 1, P + j, ptags[j - 1], cname);
        }
      }
      std::printf("  [2B:%s] rows=%d bonus=%d rescued=%d zero-KV-pollution=PASS\n", cname, out_after.rows,
                  ss_after.bonus, res_after.rescued);
    };

    // Case 1: Primary depth 0..1 accept (d1=100, d2=101), d3 rejects (fb[2]=777)
    const int32_t fb_prim_partial[6] = {100, 101, 777, 888, 999, 555};
    run_case(1, fb_prim_partial, 3, 777, false, "primary_partial_accept");

    // Case 2: Adversarial full primary accept where fb[3] == 10 (COINCIDES with shadow root token at row 4!):
    // MUST clamp at primary_rows=4 and NEVER bleed into shadow row 4!
    const int32_t fb_prim_full_adv[6] = {100, 101, 102, 10, 200, 555};
    run_case(2, fb_prim_full_adv, 4, 10, false, "primary_full_adversarial_clamp");

    // Case 3: Primary depth 0 REJECTS (fb[0]=200 != 100), matches sibling tok2=200 -> SIBLING RESCUE (+1 free token 555!)
    const int32_t fb_sib_rescue[6] = {200, 901, 902, 903, 200, 555};
    run_case(3, fb_sib_rescue, 2, 555, true, "sibling_rescue_on_primary_reject");

    // Case 4: Both primary and sibling REJECT (fb[0]=404)
    const int32_t fb_both_reject[6] = {404, 901, 902, 903, 404, 555};
    run_case(4, fb_both_reject, 1, 404, false, "both_reject_clean_rollback");

    uint64_t h_stats[4]{};
    CUDA_CHECK(cudaMemcpy(h_stats, d_stats, 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CHECK_EQ(h_stats[0] == 4 && h_stats[1] == 1 && h_stats[2] == 2 && h_stats[3] == 1,
             "EcoSpec counters mismatch: total=%llu resc=%llu prim=%llu rej=%llu", (unsigned long long)h_stats[0],
             (unsigned long long)h_stats[1], (unsigned long long)h_stats[2], (unsigned long long)h_stats[3]);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_ss));
    CUDA_CHECK(cudaFree(d_plan));
    CUDA_CHECK(cudaFree(d_res_out));
    CUDA_CHECK(cudaFree(d_fb));
    CUDA_CHECK(cudaFree(d_outs));
    CUDA_CHECK(cudaFree(d_mh));
    CUDA_CHECK(cudaFree(d_stats));
    CUDA_CHECK(cudaFree(d_rkv));
    CUDA_CHECK(cudaFree(d_rsc));
  }

  // ---- 2C: Greedy + Stochastic Exactness (Seeded Gumbel Coupling + Exact Residual Rejection MC) ----
  {
    constexpr int V = 8;
    const double p0[V] = {0.30, 0.25, 0.16, 0.10, 0.08, 0.05, 0.04, 0.02};
    const double q1[V] = {0.50, 0.14, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03};
    const double q2[V] = {0.10, 0.45, 0.15, 0.10, 0.08, 0.05, 0.04, 0.03};
    float p2[V][V];
    for (int x1 = 0; x1 < V; ++x1)
      for (int x2 = 0; x2 < V; ++x2) p2[x1][x2] = (float)p0[(x2 + x1 * 3 + 1) % V];

    // (1) Seeded deterministic-RNG stochastic equivalence (exact law of sample.cu + k_eco_resolve)
    std::mt19937_64 rng(991122);
    auto seeded_sample = [](const double* probs, uint64_t seed, int pos) -> int {
      const uint64_t h = ops::mix64(ops::mix64(seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos);
      const double u = (double)ops::unit_f32(h);
      double cdf = 0.0;
      for (int v = 0; v < V; ++v) {
        cdf += probs[v];
        if (u < cdf) return v;
      }
      return V - 1;
    };
    int seeded_rescues = 0;
    for (int t = 0; t < 20000; ++t) {
      const uint64_t seed = rng();
      const int pos = 10 + (t % 500);
      const int d1 = (int)(rng() % V);
      const int d2 = (d1 + 1 + (int)(rng() % (V - 1))) % V;
      // Non-speculative reference:
      const int ref_x1 = seeded_sample(p0, seed, pos);
      double p2_ref[V];
      for (int v = 0; v < V; ++v) p2_ref[v] = p2[ref_x1][v];
      const int ref_x2 = seeded_sample(p2_ref, seed, pos + 1);

      // EcoSpec step with primary=[root, d1] and sibling=d2:
      EcoStepPlan pl{};
      pl.active = 1, pl.primary_rows = 2, pl.total_rows = 4, pl.sib_root_row = 2, pl.sib_row = 3;
      pl.pos0 = pos, pl.root_tok = 0, pl.prim_tok = d1, pl.sib_tok = d2;
      const int32_t step_toks[4] = {0, d1, 0, d2};
      double p2_d1[V], p2_d2[V];
      for (int v = 0; v < V; ++v) p2_d1[v] = p2[d1][v], p2_d2[v] = p2[d2][v];
      const int32_t fb[4] = {ref_x1, seeded_sample(p2_d1, seed, pos + 1), ref_x1,
                             seeded_sample(p2_d2, seed, pos + 1)};
      const EcoVerifyOut vo = eco_resolve_solo_step(pl, step_toks, fb);
      CHECK_EQ(vo.accepted_tokens[0] == ref_x1, "seeded stochastic x1 mismatch");
      if (vo.num_emitted >= 2) CHECK_EQ(vo.accepted_tokens[1] == ref_x2, "seeded stochastic x2 mismatch");
      if (vo.sibling_survived) ++seeded_rescues;
    }
    CHECK_EQ(seeded_rescues > 2000, "expected seeded rescues > 2000, got %d", seeded_rescues);

    // (2) Multi-branch sequential residual rejection MC (500,000 trials on solo depth-0 sibling tree)
    constexpr int kTrials = 500000;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto cat = [&](const double* dist) -> int {
      const double u = u01(rng);
      double c = 0.0;
      for (int v = 0; v < V; ++v) {
        c += dist[v];
        if (u < c) return v;
      }
      return V - 1;
    };
    uint64_t cnt_x1[V]{}, cnt_j[V][V]{}, mc_rescues = 0;
    float p_nodes[kEcoMaxNodes * V]{}, q_nodes[kEcoMaxNodes * V]{};
    float u_acc[kEcoMaxNodes]{}, u_bon[kEcoMaxNodes]{}, scratch[V]{};
    for (int v = 0; v < V; ++v) p_nodes[v] = (float)p0[v];
    for (int t = 0; t < kTrials; ++t) {
      const int d1 = cat(q1);
      const int d2 = cat(q2);
      EcoTree tr;
      tr.init_root(0);
      const int c1 = tr.add_child(0, d1, (float)q1[d1]);
      const int c2 = tr.add_child(0, d2, (float)q2[d2]);
      for (int v = 0; v < V; ++v) {
        p_nodes[c1 * V + v] = p2[d1][v];
        p_nodes[c2 * V + v] = p2[d2][v];
        q_nodes[c1 * V + v] = (float)q1[v];
        q_nodes[c2 * V + v] = (float)q2[v];
      }
      for (int i = 0; i < tr.num_nodes; ++i) u_acc[i] = (float)u01(rng), u_bon[i] = (float)u01(rng);
      const EcoVerifyOut vo = eco_traversal_verify_stochastic(tr, V, p_nodes, q_nodes, u_acc, u_bon, scratch);
      const int x1 = vo.accepted_tokens[0];
      ++cnt_x1[x1];
      if (vo.sibling_survived) ++mc_rescues;
      int x2 = -1;
      if (vo.num_emitted >= 2) {
        x2 = vo.accepted_tokens[1];
      } else {
        double p2d[V];
        for (int v = 0; v < V; ++v) p2d[v] = (double)p2[x1][v];
        x2 = cat(p2d);
      }
      ++cnt_j[x1][x2];
    }
    double tv1 = 0.0, tv2 = 0.0;
    for (int x1 = 0; x1 < V; ++x1) {
      tv1 += std::fabs((double)cnt_x1[x1] / kTrials - p0[x1]);
      for (int x2 = 0; x2 < V; ++x2) tv2 += std::fabs((double)cnt_j[x1][x2] / kTrials - p0[x1] * (double)p2[x1][x2]);
    }
    tv1 *= 0.5, tv2 *= 0.5;
    CHECK_EQ(tv1 < 0.003 && tv2 < 0.005 && mc_rescues > 25000,
             "Stochastic MC failed: tv1=%.5f tv2=%.5f rescues=%llu", tv1, tv2, (unsigned long long)mc_rescues);
    std::printf("  [2C] Seeded stochastic (20k trials, 0 diffs, %d rescues) + Residual MC (500k trials, TV1=%.5f, TV2=%.5f, %llu rescues): PASS\n",
                seeded_rescues, tv1, tv2, (unsigned long long)mc_rescues);
  }

  // ---- 2D: Real GPU production k_eco_kv_sync & k_eco_kv_clone_prefix across compressor boundaries & wraparound ----
  {
    constexpr int kUnits = 2;
    constexpr int kMaxCap = 256;
    constexpr int kRatio[kKvSlots] = {2, 2, 2, 1};
    const size_t ckv_stride = (size_t)kMaxCap * 256;
    const size_t csc_stride = (size_t)kMaxCap * 32;
    const size_t ik_stride = (size_t)kMaxCap * 64;
    const size_t iksc_stride = (size_t)kMaxCap * 4;

    detail::Spec::EcoKvPtrs hkv{};
    std::vector<uint8_t*> allocs;
    auto dm = [&](size_t bytes) -> uint8_t* {
      uint8_t* p = nullptr;
      CUDA_CHECK(cudaMalloc(&p, bytes));
      allocs.push_back(p);
      return p;
    };
    for (int L = 0; L < kLayers; ++L) {
      hkv.ring_kv[L] = dm((size_t)kUnits * detail::kRingKvBytes);
      hkv.ring_sc[L] = dm((size_t)kUnits * detail::kRingScBytes);
    }
    for (int k = 0; k < kKvSlots; ++k) {
      hkv.ckv[k] = dm((size_t)kUnits * ckv_stride);
      hkv.csc[k] = dm((size_t)kUnits * csc_stride);
      hkv.ik[k] = dm((size_t)kUnits * ik_stride);
      hkv.iksc[k] = dm((size_t)kUnits * iksc_stride);
      hkv.carry_kv[k] = reinterpret_cast<float*>(dm((size_t)kUnits * detail::KvSrc::kCarryStride * sizeof(float)));
      hkv.carry_sc[k] = reinterpret_cast<float*>(dm((size_t)kUnits * detail::KvSrc::kCarryStride * sizeof(float)));
      hkv.ckv_stride[k] = ckv_stride;
      hkv.csc_stride[k] = csc_stride;
      hkv.ik_stride[k] = ik_stride;
      hkv.iksc_stride[k] = iksc_stride;
      hkv.ratio[k] = kRatio[k];
      hkv.max_cap[k] = kMaxCap;
    }
    detail::Spec::EcoKvPtrs* d_kv = reinterpret_cast<detail::Spec::EcoKvPtrs*>(dm(sizeof(detail::Spec::EcoKvPtrs)));
    EcoStepPlan* d_plan = reinterpret_cast<EcoStepPlan*>(dm(sizeof(EcoStepPlan)));
    SpecState* d_ss = reinterpret_cast<SpecState*>(dm(sizeof(SpecState)));
    CUDA_CHECK(cudaMemcpy(d_kv, &hkv, sizeof(hkv), cudaMemcpyHostToDevice));

    // Helper lambdas (kept tiny: ~12 MiB total GPU footprint)
    auto fill_kv_byte = [&](int u, uint8_t tag) {
      for (int L = 0; L < kLayers; ++L) {
        CUDA_CHECK(cudaMemset(hkv.ring_kv[L] + (size_t)u * detail::kRingKvBytes, tag, detail::kRingKvBytes));
        CUDA_CHECK(cudaMemset(hkv.ring_sc[L] + (size_t)u * detail::kRingScBytes, tag, detail::kRingScBytes));
      }
      for (int k = 0; k < kKvSlots; ++k) {
        CUDA_CHECK(cudaMemset(hkv.ckv[k] + (size_t)u * ckv_stride, tag, ckv_stride));
        CUDA_CHECK(cudaMemset(hkv.csc[k] + (size_t)u * csc_stride, tag, csc_stride));
        CUDA_CHECK(cudaMemset(hkv.ik[k] + (size_t)u * ik_stride, tag, ik_stride));
        CUDA_CHECK(cudaMemset(hkv.iksc[k] + (size_t)u * iksc_stride, tag, iksc_stride));
        CUDA_CHECK(cudaMemset(hkv.carry_kv[k] + (size_t)u * detail::KvSrc::kCarryStride, tag,
                              detail::KvSrc::kCarryStride * sizeof(float)));
        CUDA_CHECK(cudaMemset(hkv.carry_sc[k] + (size_t)u * detail::KvSrc::kCarryStride, tag,
                              detail::KvSrc::kCarryStride * sizeof(float)));
      }
    };
    auto check_ring = [&](int u, int p, uint8_t exp, const char* what) {
      const int rs = p & (attn::kRing - 1);
      std::vector<uint8_t> buf(kHead);
      std::vector<uint8_t> sbuf(16);
      for (int L : {0, 1, 14, 20, kLayers - 1}) {
        CUDA_CHECK(cudaMemcpy(buf.data(), hkv.ring_kv[L] + (size_t)u * detail::kRingKvBytes + (size_t)rs * kHead, kHead,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sbuf.data(), hkv.ring_sc[L] + (size_t)u * detail::kRingScBytes + (size_t)rs * 16, 16,
                              cudaMemcpyDeviceToHost));
        for (uint8_t b : buf) CHECK_EQ(b == exp, "%s ring_kv L=%d u=%d p=%d got=%02x exp=%02x", what, L, u, p, b, exp);
        for (uint8_t b : sbuf) CHECK_EQ(b == exp, "%s ring_sc L=%d u=%d p=%d got=%02x exp=%02x", what, L, u, p, b, exp);
      }
    };
    auto check_carry = [&](int u, int cslot, uint8_t exp, const char* what) {
      std::vector<uint8_t> buf((size_t)kHead * sizeof(float));
      for (int k = 0; k < kKvSlots; ++k) {
        CUDA_CHECK(cudaMemcpy(buf.data(),
                              hkv.carry_kv[k] + (size_t)u * detail::KvSrc::kCarryStride + (size_t)cslot * kHead,
                              buf.size(), cudaMemcpyDeviceToHost));
        for (uint8_t b : buf) CHECK_EQ(b == exp, "%s carry_kv k=%d u=%d slot=%d got=%02x exp=%02x", what, k, u, cslot, b, exp);
        CUDA_CHECK(cudaMemcpy(buf.data(),
                              hkv.carry_sc[k] + (size_t)u * detail::KvSrc::kCarryStride + (size_t)cslot * kHead,
                              buf.size(), cudaMemcpyDeviceToHost));
        for (uint8_t b : buf) CHECK_EQ(b == exp, "%s carry_sc k=%d u=%d slot=%d got=%02x exp=%02x", what, k, u, cslot, b, exp);
      }
    };
    auto check_comp = [&](int u, int k, int cj, uint8_t exp, const char* what) {
      uint8_t b_ckv[256], b_csc[32], b_ik[64], b_iksc[4];
      CUDA_CHECK(cudaMemcpy(b_ckv, hkv.ckv[k] + (size_t)u * ckv_stride + (size_t)cj * 256, 256, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b_csc, hkv.csc[k] + (size_t)u * csc_stride + (size_t)cj * 32, 32, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b_ik, hkv.ik[k] + (size_t)u * ik_stride + (size_t)cj * 64, 64, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b_iksc, hkv.iksc[k] + (size_t)u * iksc_stride + (size_t)cj * 4, 4, cudaMemcpyDeviceToHost));
      for (uint8_t b : b_ckv) CHECK_EQ(b == exp, "%s ckv k=%d u=%d cj=%d got=%02x exp=%02x", what, k, u, cj, b, exp);
      for (uint8_t b : b_csc) CHECK_EQ(b == exp, "%s csc k=%d u=%d cj=%d got=%02x exp=%02x", what, k, u, cj, b, exp);
      for (uint8_t b : b_ik) CHECK_EQ(b == exp, "%s ik k=%d u=%d cj=%d got=%02x exp=%02x", what, k, u, cj, b, exp);
      for (uint8_t b : b_iksc) CHECK_EQ(b == exp, "%s iksc k=%d u=%d cj=%d got=%02x exp=%02x", what, k, u, cj, b, exp);
    };

    // 1. k_eco_kv_clone_prefix at pos0 = 300 (> attn::kRing=256)
    fill_kv_byte(0, 0x33);
    fill_kv_byte(1, 0xDD);
    model::detail::eco_kv_clone_prefix_gpu(d_kv, 0, 1, 300, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int p = 44; p < 300; ++p) check_ring(1, p, 0x33, "clone300");
    for (int c = 0; c < 16; ++c) check_carry(1, c, 0x33, "clone300");
    for (int k = 0; k < kKvSlots; ++k) {
      const int n_comp = std::min(300 / kRatio[k], kMaxCap);
      for (int cj = 0; cj < n_comp; ++cj) check_comp(1, k, cj, 0x33, "clone300");
      if (n_comp < kMaxCap) check_comp(1, k, n_comp, 0xDD, "clone300_untouched");
    }

    auto run_sync = [&](int pos0, int count, int rescued) {
      EcoStepPlan pl{};
      pl.active = 1;
      pl.primary_u = 0;
      pl.shadow_u = 1;
      pl.pos0 = pos0;
      pl.rescued = rescued;
      SpecState ss{};
      ss.pos0 = pos0;
      ss.count = count;
      CUDA_CHECK(cudaMemcpy(d_plan, &pl, sizeof(pl), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ss, &ss, sizeof(ss), cudaMemcpyHostToDevice));
      model::detail::eco_kv_sync_full_gpu(d_kv, d_plan, d_ss, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
    };

    // 2. Rescued at EVEN pos0=30 -> pos0+1=31 crosses ratio=2 boundary (cj=15) & ratio=1 (cj=31)!
    fill_kv_byte(0, 0x11);
    fill_kv_byte(1, 0xC2);
    run_sync(30, 2, 1);
    check_ring(0, 30, 0x11, "resc_even_p0_kept");
    check_ring(0, 31, 0xC2, "resc_even_p1_synced");
    check_carry(0, 30 & 15, 0x11, "resc_even_carry_p0");
    check_carry(0, 31 & 15, 0xC2, "resc_even_carry_p1");
    for (int k = 0; k < 3; ++k) {
      check_comp(0, k, 15, 0xC2, "resc_even_r2_boundary");
      check_comp(0, k, 14, 0x11, "resc_even_r2_prev");
      check_comp(0, k, 16, 0x11, "resc_even_r2_next");
    }
    check_comp(0, 3, 31, 0xC2, "resc_even_r1_boundary");
    check_comp(0, 3, 30, 0x11, "resc_even_r1_prev");

    // 3. Rescued at ODD pos0=31 -> pos0+1=32 does NOT cross ratio=2 boundary (only carry[0] + ratio=1 cj=32)!
    fill_kv_byte(0, 0x22);
    fill_kv_byte(1, 0xD3);
    run_sync(31, 2, 1);
    check_ring(0, 32, 0xD3, "resc_odd_p1_synced");
    check_carry(0, 32 & 15, 0xD3, "resc_odd_carry_wrap0");
    check_carry(0, 31 & 15, 0x22, "resc_odd_carry_p0");
    for (int k = 0; k < 3; ++k) {
      check_comp(0, k, 15, 0x22, "resc_odd_r2_untouched");
      check_comp(0, k, 16, 0x22, "resc_odd_r2_untouched_hi");
    }
    check_comp(0, 3, 32, 0xD3, "resc_odd_r1_synced");

    // 4. Rescued crossing attn::kRing wraparound (pos0=255 -> pos0+1=256 -> rslot=0, cslot=0)
    fill_kv_byte(0, 0x44);
    fill_kv_byte(1, 0x9A);
    run_sync(255, 2, 1);
    check_ring(0, 256, 0x9A, "resc_ring_wrap");
    check_ring(0, 255, 0x44, "resc_ring_wrap_prev");
    check_carry(0, 0, 0x9A, "resc_carry_wrap");
    for (int k = 0; k < 3; ++k) check_comp(0, k, 127, 0x44, "resc_wrap_r2_untouched");

    // 5. Non-rescued primary win (pos0=30, count=5) crossing multiple ratio=2 boundaries (31->15, 33->16) & carry wrap
    fill_kv_byte(0, 0x55);
    fill_kv_byte(1, 0xEE);
    run_sync(30, 5, 0);
    for (int p = 30; p < 35; ++p) {
      check_ring(1, p, 0x55, "prim_win_ring");
      check_carry(1, p & 15, 0x55, "prim_win_carry");
    }
    check_ring(1, 29, 0xEE, "prim_win_ring_prev");
    check_ring(1, 35, 0xEE, "prim_win_ring_next");
    for (int k = 0; k < 3; ++k) {
      check_comp(1, k, 14, 0xEE, "prim_win_r2_14");
      check_comp(1, k, 15, 0x55, "prim_win_r2_15");
      check_comp(1, k, 16, 0x55, "prim_win_r2_16");
      check_comp(1, k, 17, 0xEE, "prim_win_r2_17");
    }
    for (int p = 30; p < 35; ++p) check_comp(1, 3, p, 0x55, "prim_win_r1");
    check_comp(1, 3, 29, 0xEE, "prim_win_r1_29");
    check_comp(1, 3, 35, 0xEE, "prim_win_r1_35");

    for (uint8_t* p : allocs) CUDA_CHECK(cudaFree(p));
    std::printf("  [2D] Full production k_eco_kv_sync + k_eco_kv_clone_prefix (ring/carry/ckv/csc/ik/iksc, ratio=1&2, wrap): PASS\n");
  }

  // ---- 2E: Multi-step forced sibling rescues + Engram hash_positions parity + adversarial dsml_state clamp ----
  {
    // Construct a deterministic valid engram::HashMap (no disk I/O required)
    engram::HashMap em;
    em.n_tokens = 2048;
    em.vocab = 1024;
    em.pad = 0;
    em.layer_ids[0] = 1;
    em.layer_ids[1] = 14;
    const int64_t mults[2][4] = {{131, 257, 521, 1031}, {137, 263, 523, 1033}};
    int64_t p_cur = 1009;
    auto is_prime_i = [](int64_t x) {
      if (x < 2) return false;
      for (int64_t d = 2; d * d <= x; ++d)
        if (x % d == 0) return false;
      return true;
    };
    for (int l = 0; l < engram::kLayers; ++l) {
      for (int s = 0; s < engram::kMaxNgram; ++s) em.mult[l][s] = mults[l][s];
      int64_t sum = 0;
      for (int o = 0; o < engram::kOrders; ++o) {
        for (int hd = 0; hd < engram::kHeads; ++hd) {
          do ++p_cur;
          while (!is_prime_i(p_cur));
          em.prime[l][o][hd] = p_cur;
          em.offset[l][o * engram::kHeads + hd] = sum;
          sum += p_cur;
        }
      }
      em.num_embeddings[l] = sum;
    }
    em.token_map.resize((size_t)em.n_tokens);
    for (int i = 0; i < em.n_tokens; ++i) em.token_map[(size_t)i] = (i * 37 + 13) % (int)em.vocab;

    // Reference autoregressive sequence (12 decode steps after a 4-token prompt)
    std::vector<int32_t> ref_hist = {11, 22, 33, 44};
    std::vector<int32_t> buggy_pu = ref_hist, buggy_su = ref_hist;
    std::vector<int32_t> fixed_pu = ref_hist, fixed_su = ref_hist;

    struct SimStep {
      int pr;
      int32_t d[4];     // primary drafts
      int32_t sib;      // sibling tok2
      int32_t bonus;    // committed next anchor token
      int outcome;      // 0 = primary reject (0 acc), 1 = sibling rescue (sib + bonus), 2 = primary accept 2 + bonus
    };
    const SimStep script[] = {
        {4, {101, 102, 103, 0}, 201, 301, 2},  // primary accepts 101,102, bonus 301
        {4, {111, 112, 113, 0}, 211, 311, 1},  // RESCUE #1: 211 replaces rejected 111!
        {4, {121, 122, 123, 0}, 221, 321, 1},  // RESCUE #2 (back-to-back!): 221 replaces 121!
        {3, {131, 132, 0, 0}, 231, 331, 0},    // both reject -> emit 331
        {4, {141, 142, 143, 0}, 241, 341, 1},  // RESCUE #3: 241 replaces 141!
        {4, {151, 152, 153, 0}, 251, 351, 2},  // primary accept after rescue
        {4, {161, 162, 163, 0}, 261, 361, 0},  // both reject
    };
    ref_hist.push_back(55);
    buggy_pu.push_back(55);
    fixed_pu.push_back(55);
    int pos0 = 4;
    int buggy_mismatches = 0;
    int fixed_checks = 0;
    std::vector<uint32_t> h_ref(4 * engram::kLayers * engram::kCols);
    std::vector<uint32_t> h_bug(4 * engram::kLayers * engram::kCols);
    std::vector<uint32_t> h_fix_p(4 * engram::kLayers * engram::kCols);
    std::vector<uint32_t> h_fix_s(2 * engram::kLayers * engram::kCols);
    std::vector<uint32_t> h_ref_s(2 * engram::kLayers * engram::kCols);

    for (size_t si = 0; si < sizeof(script) / sizeof(script[0]); ++si) {
      const SimStep& stp = script[si];
      const int32_t anchor = ref_hist[(size_t)pos0];
      // Sync shadow history from primary history (exactly like cmd.cpp eco_sync_shadow_hist)
      buggy_su.assign(buggy_pu.begin(), buggy_pu.begin() + pos0);
      fixed_su.assign(fixed_pu.begin(), fixed_pu.begin() + pos0);

      // Simulate engram_rows writing primary rows [0..pr-1] and shadow rows [pr, pr+1]
      auto push_rows = [](std::vector<int32_t>& h, int p0, const int32_t* toks, int n) {
        h.resize((size_t)p0);
        for (int j = 0; j < n; ++j) h.push_back(toks[j]);
      };
      int32_t prim_toks[4] = {anchor, stp.d[0], stp.d[1], stp.d[2]};
      int32_t sib_toks[2] = {anchor, stp.sib};
      push_rows(buggy_pu, pos0, prim_toks, stp.pr);
      push_rows(buggy_su, pos0, sib_toks, 2);
      push_rows(fixed_pu, pos0, prim_toks, stp.pr);
      push_rows(fixed_su, pos0, sib_toks, 2);

      // Check primary row 0..pr-1 (actually committed prefix) & shadow row pr..pr+1 hash parity
      std::vector<int32_t> ref_prim = ref_hist;
      push_rows(ref_prim, pos0, prim_toks, stp.pr);
      std::vector<int32_t> ref_sib = ref_hist;
      push_rows(ref_sib, pos0, sib_toks, 2);

      engram::hash_positions(em, ref_prim.data(), nullptr, pos0, stp.pr, h_ref.data());
      engram::hash_positions(em, buggy_pu.data(), nullptr, pos0, stp.pr, h_bug.data());
      engram::hash_positions(em, fixed_pu.data(), nullptr, pos0, stp.pr, h_fix_p.data());
      engram::hash_positions(em, ref_sib.data(), nullptr, pos0, 2, h_ref_s.data());
      engram::hash_positions(em, fixed_su.data(), nullptr, pos0, 2, h_fix_s.data());

      const size_t n_prim = (size_t)stp.pr * engram::kLayers * engram::kCols;
      for (size_t q = 0; q < n_prim; ++q) {
        if (h_bug[q] != h_ref[q]) ++buggy_mismatches;
        CHECK_EQ(h_fix_p[q] == h_ref[q],
                 "Fixed EcoSpec Engram primary hash mismatch step=%zu pos0=%d idx=%zu got=%u exp=%u",
                 si, pos0, q, h_fix_p[q], h_ref[q]);
        ++fixed_checks;
      }
      const size_t n_sib = (size_t)2 * engram::kLayers * engram::kCols;
      for (size_t q = 0; q < n_sib; ++q) {
        CHECK_EQ(h_fix_s[q] == h_ref_s[q],
                 "Fixed EcoSpec Engram shadow hash mismatch step=%zu pos0=%d idx=%zu got=%u exp=%u",
                 si, pos0, q, h_fix_s[q], h_ref_s[q]);
        ++fixed_checks;
      }

      // Advance committed state & apply our exact eco_repair_rescue_hist_vec on rescue!
      if (stp.outcome == 2) {
        ref_hist.push_back(stp.d[0]);
        ref_hist.push_back(stp.d[1]);
        ref_hist.push_back(stp.bonus);
        pos0 += 3;
      } else if (stp.outcome == 1) {
        EcoStepPlan res{};
        res.rescued = 1;
        res.pos0 = pos0;
        res.sib_tok = stp.sib;
        model::detail::eco_repair_rescue_hist_vec(fixed_pu, fixed_su, res);
        ref_hist.push_back(stp.sib);
        ref_hist.push_back(stp.bonus);
        pos0 += 2;
      } else {
        ref_hist.push_back(stp.bonus);
        pos0 += 1;
      }
      buggy_pu.resize((size_t)pos0);
      buggy_pu.push_back(stp.bonus);
      fixed_pu.resize((size_t)pos0);
      fixed_pu.push_back(stp.bonus);
    }
    CHECK_EQ(buggy_mismatches > 0, "Expected unfixed stale-history simulation to reproduce Engram hash corruption!");

    // Adversarial k_eco_resolve dsml_state clamp test (when vfb[pr-1] == bonus == in->tokens[pr])
    StepIn* d_in = nullptr;
    SpecState* d_ss = nullptr;
    EcoStepPlan* d_plan = nullptr;
    int32_t* d_fb = nullptr;
    SampleOut* d_outs = nullptr;
    int32_t* d_dsml = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof(StepIn)));
    CUDA_CHECK(cudaMalloc(&d_ss, sizeof(SpecState)));
    CUDA_CHECK(cudaMalloc(&d_plan, sizeof(EcoStepPlan)));
    CUDA_CHECK(cudaMalloc(&d_fb, (size_t)kMaxSessRows * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_outs, (size_t)kOutSlots * sizeof(SampleOut)));
    CUDA_CHECK(cudaMalloc(&d_dsml, (size_t)4 * model::kMaxUnits * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_outs, 0, (size_t)kOutSlots * sizeof(SampleOut)));

    auto hin_p = std::make_unique<StepIn>();
    hin_p->step = 7;
    hin_p->spec = kSpecVerify;
    hin_p->rows = 6;
    hin_p->force = -1;
    hin_p->tokens[0] = 10;
    hin_p->tokens[1] = 100;
    hin_p->tokens[2] = 101;
    hin_p->tokens[3] = 102;
    hin_p->tokens[4] = 10;   // shadow root coincides with vfb[3]
    hin_p->tokens[5] = 200;
    EcoStepPlan pl{};
    pl.active = 1;
    pl.primary_rows = 4;
    pl.total_rows = 6;
    pl.sib_root_row = 4;
    pl.sib_row = 5;
    pl.pos0 = 30;
    pl.primary_u = 0;
    pl.shadow_u = 1;
    pl.sib_tok = 200;
    // Simulate k_sample having walked past pr-1 into shadow row 4 (o.rows = 5, dsml_state pos = 35)
    SampleOut so{};
    so.rows = 5;
    so.step_rows = 6;
    so.pos0 = 30;
    const int32_t fb_adv[6] = {100, 101, 102, 10, 999, 555};
    std::vector<int32_t> h_dsml((size_t)4 * model::kMaxUnits, -1);
    h_dsml[0] = 35;
    h_dsml[model::kMaxUnits] = 999;
    h_dsml[2 * model::kMaxUnits] = 35;
    h_dsml[3 * model::kMaxUnits] = 999;
    CUDA_CHECK(cudaMemcpy(d_in, hin_p.get(), sizeof(StepIn), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_plan, &pl, sizeof(pl), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fb, fb_adv, sizeof(fb_adv), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_outs + (7 % kOutSlots), &so, sizeof(so), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsml, h_dsml.data(), h_dsml.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    model::detail::eco_resolve_solo_dsml_gpu(d_in, d_ss, d_plan, d_fb, d_outs, nullptr, d_dsml, nullptr, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_dsml.data(), d_dsml, h_dsml.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    SampleOut out_after{};
    CUDA_CHECK(cudaMemcpy(&out_after, d_outs + (7 % kOutSlots), sizeof(out_after), cudaMemcpyDeviceToHost));
    CHECK_EQ(out_after.rows == 4, "dsml clamp test: out.rows=%d expected 4", out_after.rows);
    CHECK_EQ(h_dsml[0] == 34 && h_dsml[model::kMaxUnits] == 10,
             "dsml_state not clamped: pos=%d tok=%d", h_dsml[0], h_dsml[model::kMaxUnits]);
    CHECK_EQ(h_dsml[2 * model::kMaxUnits] == 34 && h_dsml[3 * model::kMaxUnits] == 10,
             "think dsml_state not clamped: pos=%d tok=%d", h_dsml[2 * model::kMaxUnits], h_dsml[3 * model::kMaxUnits]);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_ss));
    CUDA_CHECK(cudaFree(d_plan));
    CUDA_CHECK(cudaFree(d_fb));
    CUDA_CHECK(cudaFree(d_outs));
    CUDA_CHECK(cudaFree(d_dsml));
    std::printf("  [2E] Multi-step forced rescues Engram hash parity (repro_mismatches=%d, fixed_checks=%d, 0 err) + dsml clamp: PASS\n",
                buggy_mismatches, fixed_checks);
  }

  // ---- 2F: Real GPU k_spec_in shadow-row packing & stale/mismatched EcoStepPlan rejection ----
  {
    StepIn* d_ring = nullptr;
    StepIn* d_out = nullptr;
    SpecState* d_ss = nullptr;
    EcoStepPlan* d_next = nullptr;
    EcoStepPlan* d_cur = nullptr;
    uint32_t* d_ctr = nullptr;
    int* d_su = nullptr;
    unsigned* d_cond = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ring, (size_t)kInSlots * sizeof(StepIn)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(StepIn)));
    CUDA_CHECK(cudaMalloc(&d_ss, sizeof(SpecState)));
    CUDA_CHECK(cudaMalloc(&d_next, sizeof(EcoStepPlan)));
    CUDA_CHECK(cudaMalloc(&d_cur, sizeof(EcoStepPlan)));
    CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_su, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cond, sizeof(unsigned)));

    auto run_spec_in = [&](const EcoStepPlan& pl, int exp_rows, int exp_active) {
      auto hin_p = std::make_unique<StepIn>();
      hin_p->spec = kSpecVerify;
      hin_p->pos_end = 1024;
      hin_p->slot[0] = 0;
      hin_p->samp[0] = StepSamp{0, 0.f, 1.f, 0, 0};
      SpecState ss{};
      ss.next_rows = 4;
      ss.next_pos0 = 42;
      ss.next_tok[0] = 500;
      ss.next_tok[1] = 501;
      ss.next_tok[2] = 502;
      ss.next_tok[3] = 503;
      const uint32_t ctr0 = 0;
      const int su = 1;
      CUDA_CHECK(cudaMemset(d_ring, 0, (size_t)kInSlots * sizeof(StepIn)));
      CUDA_CHECK(cudaMemset(d_out, 0, sizeof(StepIn)));
      CUDA_CHECK(cudaMemcpy(d_ring, hin_p.get(), sizeof(StepIn), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ss, &ss, sizeof(ss), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_next, &pl, sizeof(pl), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ctr, &ctr0, sizeof(ctr0), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_su, &su, sizeof(su), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_cur, 0, sizeof(EcoStepPlan)));
      CUDA_CHECK(cudaMemset(d_cond, 0x00, sizeof(unsigned)));
      model::detail::eco_spec_in_solo_gpu(d_ring, d_ctr, d_ss, d_out, d_next, d_cur, d_su, d_cond, 0);
      auto hout_p = std::make_unique<StepIn>();
      EcoStepPlan cur{};
      unsigned cond = 0;
      CUDA_CHECK(cudaMemcpy(hout_p.get(), d_out, sizeof(StepIn), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&cur, d_cur, sizeof(cur), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&cond, d_cond, sizeof(cond), cudaMemcpyDeviceToHost));
      CHECK_EQ(hout_p->rows == exp_rows && (int)cond == exp_rows - 1 && cur.active == exp_active,
               "k_spec_in mismatch: rows=%d (exp %d) cond=%u active=%d (exp %d)",
               hout_p->rows, exp_rows, cond, cur.active, exp_active);
      if (exp_active) {
        for (int r = 0; r < 4; ++r)
          CHECK_EQ(hout_p->slot[r] == 0 && hout_p->pos[r] == 42 + r && hout_p->tokens[r] == 500 + r && hout_p->sess[r] == 0,
                   "primary row %d corrupt", r);
        CHECK_EQ(hout_p->slot[4] == 1 && hout_p->pos[4] == 42 && hout_p->tokens[4] == 500 && hout_p->sess[4] == 0,
                 "shadow root row 4 corrupt");
        CHECK_EQ(hout_p->slot[5] == 1 && hout_p->pos[5] == 43 && hout_p->tokens[5] == 9876 && hout_p->sess[5] == 0,
                 "shadow sibling row 5 corrupt");
      }
    };

    EcoStepPlan good{};
    good.active = 1; good.primary_rows = 4; good.total_rows = 6;
    good.sib_root_row = 4; good.sib_row = 5; good.pos0 = 42;
    good.primary_u = 0; good.shadow_u = 1; good.sib_tok = 9876;
    run_spec_in(good, 6, 1);

    EcoStepPlan bad_pr = good; bad_pr.primary_rows = 3; bad_pr.total_rows = 5; bad_pr.sib_root_row = 3; bad_pr.sib_row = 4;
    run_spec_in(bad_pr, 4, 0);

    EcoStepPlan bad_sr = good; bad_sr.sib_row = 6;
    run_spec_in(bad_sr, 4, 0);

    EcoStepPlan bad_su = good; bad_su.shadow_u = 0;
    run_spec_in(bad_su, 4, 0);

    CUDA_CHECK(cudaFree(d_ring));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ss));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_cur));
    CUDA_CHECK(cudaFree(d_ctr));
    CUDA_CHECK(cudaFree(d_su));
    CUDA_CHECK(cudaFree(d_cond));
    std::printf("  [2F] Real GPU k_spec_in shadow-row packing & stale-plan guards (cudaGraph switch): PASS\n");
  }

}

// =================================================================================================
// SUITE 3: fe::kJumpForward = 0x05 Wire Contract, Validation, Hot Injection & Lossless Flush
// =================================================================================================
void test_suite3_jump_forward_protocol_and_injection() {
  std::printf("\n=== [Suite 3] fe::kJumpForward=0x05 Wire Contract, Validation, Hot Injection & Lossless Flush ===\n");

  // ---- 3A: Byte-for-byte wire contract parity with Phase I (Rust dsfront) ----
  static_assert(fe::kHello == 0x01 && fe::kSubmit == 0x02 && fe::kCancel == 0x03 && fe::kRelease == 0x04);
  static_assert(fe::kJumpForward == 0x05);
  static_assert(fe::kHelloEngine == 0x81 && fe::kTokens == 0x82 && fe::kDone == 0x83);
  static_assert(fe::kJfDraft == 1u);
  static_assert(sizeof(fe::JumpForwardHeader) == 16);
  static_assert(offsetof(fe::JumpForwardHeader, req_id) == 0);
  static_assert(offsetof(fe::JumpForwardHeader, n_tokens) == 8);
  static_assert(offsetof(fe::JumpForwardHeader, flags) == 12);
  static_assert(sizeof(fe::FrameHeader) == 8 && sizeof(fe::SubmitHeader) == 72 && sizeof(fe::DoneHeader) == 56);

  auto encode_le_jf = [](uint64_t req_id, uint32_t n_tokens, uint32_t flags, const std::vector<uint32_t>& toks) {
    std::vector<uint8_t> buf(16 + toks.size() * 4);
    auto put64 = [&](size_t off, uint64_t v) {
      for (int i = 0; i < 8; ++i) buf[off + i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    };
    auto put32 = [&](size_t off, uint32_t v) {
      for (int i = 0; i < 4; ++i) buf[off + i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
    };
    put64(0, req_id);
    put32(8, n_tokens);
    put32(12, flags);
    for (size_t i = 0; i < toks.size(); ++i) put32(16 + i * 4, toks[i]);
    return buf;
  };

  fe::JumpForwardHeader hdr{};
  int32_t decoded[fe::kMaxJumpForwardTokens]{};
  {
    const std::vector<uint32_t> json_span = {123, 456, 789, 1011, 129279, 0};
    const auto wire = encode_le_jf(0x0123456789ABCDEFULL, (uint32_t)json_span.size(), fe::kJfDraft, json_span);
    CHECK_EQ(wire.size() == 16 + 6 * 4, "wire size");
    CHECK_EQ(fe::decode_jump_forward(wire.data(), wire.size(), model::kVocab, &hdr, decoded),
             "valid kJumpForward frame failed decode");
    CHECK_EQ(hdr.req_id == 0x0123456789ABCDEFULL && hdr.n_tokens == 6 && hdr.flags == fe::kJfDraft,
             "header fields mismatch");
    for (size_t i = 0; i < json_span.size(); ++i)
      CHECK_EQ((uint32_t)decoded[i] == json_span[i], "token[%zu] mismatch", i);

    // Boundary n_tokens = 64
    std::vector<uint32_t> max_span(64);
    for (uint32_t i = 0; i < 64; ++i) max_span[i] = 1000 + i;
    const auto w64 = encode_le_jf(99, 64, fe::kJfDraft, max_span);
    CHECK_EQ(fe::decode_jump_forward(w64.data(), w64.size(), model::kVocab, &hdr, decoded) && hdr.n_tokens == 64,
             "n_tokens=64 boundary failed");
    std::printf("  [3A] Wire contract (type=0x05, 16B LE header, boundaries n=1..64, 0 legacy changes): PASS\n");
  }

  // ---- 3B: Adversarial bounds / malformed / OOB-vocab / stale req_id rejection ----
  {
    // Truncated header
    uint8_t tiny[12]{};
    CHECK_EQ(!fe::decode_jump_forward(tiny, sizeof(tiny), model::kVocab, &hdr, decoded), "truncated header accepted");
    // n_tokens == 0
    const auto w0 = encode_le_jf(1, 0, fe::kJfDraft, {});
    CHECK_EQ(!fe::decode_jump_forward(w0.data(), w0.size(), model::kVocab, &hdr, decoded), "n_tokens=0 accepted");
    // n_tokens == 65 (> 64)
    const auto w65 = encode_le_jf(1, 65, fe::kJfDraft, std::vector<uint32_t>(65, 42));
    CHECK_EQ(!fe::decode_jump_forward(w65.data(), w65.size(), model::kVocab, &hdr, decoded), "n_tokens=65 accepted");
    // Size mismatch (header says 4 tokens, payload has 3 or 5)
    const auto wshort = encode_le_jf(1, 4, fe::kJfDraft, {1, 2, 3});
    const auto wlong = encode_le_jf(1, 4, fe::kJfDraft, {1, 2, 3, 4, 5});
    CHECK_EQ(!fe::decode_jump_forward(wshort.data(), wshort.size(), model::kVocab, &hdr, decoded), "short payload accepted");
    CHECK_EQ(!fe::decode_jump_forward(wlong.data(), wlong.size(), model::kVocab, &hdr, decoded), "long payload accepted");
    // OOB vocab tokens (kVocab, kVocab+1, 0xFFFFFFFF)
    const auto woob1 = encode_le_jf(1, 2, fe::kJfDraft, {10, (uint32_t)model::kVocab});
    const auto woob2 = encode_le_jf(1, 2, fe::kJfDraft, {10, 0xFFFFFFFFu});
    CHECK_EQ(!fe::decode_jump_forward(woob1.data(), woob1.size(), model::kVocab, &hdr, decoded), "tok==kVocab accepted");
    CHECK_EQ(!fe::decode_jump_forward(woob2.data(), woob2.size(), model::kVocab, &hdr, decoded), "tok==UINT32_MAX accepted");

    // Stale/finished/cancelled req_id table simulation (mirrors serve.cpp Io::frame lookup)
    std::unordered_map<uint64_t, int> active_req_slot = {{1001, 0}, {1002, 3}};
    srv::JumpForwardQueue slot_q[4];
    auto handle_frame = [&](const std::vector<uint8_t>& payload) -> bool {
      fe::JumpForwardHeader h{};
      int32_t tbuf[fe::kMaxJumpForwardTokens];
      if (!fe::decode_jump_forward(payload.data(), payload.size(), model::kVocab, &h, tbuf)) return false;
      const auto it = active_req_slot.find(h.req_id);
      if (it == active_req_slot.end()) return false;  // stale/finished req_id: silently ignore!
      return slot_q[it->second].push(tbuf, (int)h.n_tokens, model::kVocab, 50, h.flags);
    };
    const auto w_stale = encode_le_jf(9999, 3, fe::kJfDraft, {11, 22, 33});
    CHECK_EQ(!handle_frame(w_stale) && slot_q[0].empty() && slot_q[3].empty(), "stale req_id mutated slot queue");
    const auto w_live = encode_le_jf(1002, 3, fe::kJfDraft, {11, 22, 33});
    CHECK_EQ(handle_frame(w_live) && slot_q[3].size() == 3 && slot_q[0].empty(), "live req_id did not enqueue to slot 3");
    std::printf("  [3B] Adversarial validation (trunc/n=0/n=65/size-mismatch/OOB-vocab/stale req_id): PASS\n");
  }

  // ---- 3C: High-priority injection (CopySrc + spec_batch_layout mode=2) + 100% lossless target rejection flush ----
  {
    using namespace model::ops;
    srv::JumpForwardQueue jf;
    // Push 12-token forced JSON span anchored at pos=100
    const int32_t forced[12] = {500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511};
    CHECK_EQ(jf.push(forced, 12, model::kVocab, 100, fe::kJfDraft), "jf push failed");

    // 1. Priority over CopySam in CopySrc::window_priority
    srv::CopyCorpus prompt_corp;
    std::vector<int32_t> prompt_toks = {1, 2, 3, 4, 5, 6, 7, 8, 900, 901, 902, 903};
    prompt_corp.set(prompt_toks.data(), (int)prompt_toks.size());
    srv::CopySrc cs;
    std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7};
    cs.init(&prompt_corp, hist.data(), (int)hist.size(), 8, {});
    cs.jf = &jf;
    int32_t out_win[16]{};
    bool is_jf = false;
    const int n_pri = cs.window_priority(out_win, 16, 100, &is_jf);
    CHECK_EQ(is_jf && n_pri == 12 && out_win[0] == 500 && out_win[11] == 511,
             "CopySrc::window_priority did not prioritize JF over CopySam");

    // 2. spec_batch_layout with kCopyModeJumpForward (mode=2) overrides even when n_jf < nk (e.g., 3 < 6!)
    {
      auto d_p = std::make_unique<StepIn>();
      StepIn& d = *d_p;
      d.nsess = 1;
      d.sess_on[0] = 1;
      d.sess_slot[0] = 0;
      d.spos_end[0] = 1000;
      d.copy_on = 1;
      d.copy_cap = 32;
      // Put 3 forced tokens in CopyWin with mode = kCopyModeJumpForward (2) while DSpark has next_rows = 6 (5 drafts)
      d.copy_tok[0] = 8;  // anchor token at pos 100
      d.copy_tok[1] = 500;
      d.copy_tok[2] = 501;
      d.copy_tok[3] = 502;
      d.copy[0] = CopyWin{0, 100, 0, 4, 3, kCopyModeJumpForward};
      for (int w = 1; w < kCopyWin; ++w) d.copy[w].ent = -1, d.copy[w].n = 0;

      std::vector<SpecState> ss_v(kMaxSess);
      SpecState* ss = ss_v.data();
      ss[0].next_rows = 6;  // DSpark proposed 5 drafts [90..94]
      ss[0].next_pos0 = 100;
      ss[0].next_tok[0] = 8;
      for (int j = 1; j < 6; ++j) ss[0].next_tok[j] = 89 + j;

      int row0[kMaxSess]{}, ncopy[kMaxSess]{};
      const int R = spec_batch_layout(d, ss, row0, ncopy);
      CHECK_EQ(R == 4 && ncopy[0] == 3 && d.tokens[0] == 8 && d.tokens[1] == 500 && d.tokens[2] == 501 &&
                   d.tokens[3] == 502,
               "kCopyModeJumpForward failed to override DSpark when n_jf(3) < nk(6): R=%d ncopy=%d", R, ncopy[0]);

      // Confirm normal mode=0 STILL rejects n < nk (0 regression on normal CopySam!)
      d.copy[0].mode = 0;
      const int R_norm = spec_batch_layout(d, ss, row0, ncopy);
      CHECK_EQ(R_norm == 6 && ncopy[0] == 0 && d.tokens[1] == 90,
               "normal CopySam mode=0 regression: R=%d ncopy=%d", R_norm, ncopy[0]);
    }

    // 3. Single-step ALL-12 commit when target matches entire forced JSON/DSML span
    {
      auto d_p = std::make_unique<StepIn>();
      StepIn& d = *d_p;
      d.nsess = 1;
      d.sess_on[0] = 1;
      d.sess_slot[0] = 0;
      d.spos_end[0] = 1000;
      d.copy_on = 1;
      d.copy_cap = 32;
      d.copy_tok[0] = 8;
      int32_t jfb[12]{};
      const int nj = jf.peek(jfb, 12, 100);
      CHECK_EQ(nj == 12, "peek 12");
      for (int i = 0; i < 12; ++i) d.copy_tok[1 + i] = jfb[i];
      d.copy[0] = CopyWin{0, 100, 0, 13, 12, kCopyModeJumpForward};
      for (int w = 1; w < kCopyWin; ++w) d.copy[w].ent = -1, d.copy[w].n = 0;
      std::vector<SpecState> ss_v(kMaxSess);
      SpecState* ss = ss_v.data();
      ss[0].next_rows = 2, ss[0].next_pos0 = 100, ss[0].next_tok[0] = 8, ss[0].next_tok[1] = 77;
      int row0[kMaxSess]{}, ncopy[kMaxSess]{};
      const int R = spec_batch_layout(d, ss, row0, ncopy);
      CHECK_EQ(R == 13 && ncopy[0] == 12, "12-token JF single-step layout failed: R=%d", R);

      // Target matches ALL 12 forced tokens + emits bonus 600!
      int32_t fb[13];
      for (int i = 0; i < 12; ++i) fb[i] = forced[i];
      fb[12] = 600;
      SpecVerdict v[kMaxSess]{};
      spec_batch_verdicts(d, fb, true, v);
      CHECK_EQ(v[0].rows == 13 && v[0].bonus == 600, "all-12 verify mismatch: rows=%d bonus=%d", v[0].rows, v[0].bonus);
      for (int j = 0; j < v[0].rows; ++j) jf.on_emit(fb[j], 101 + j);
      CHECK_EQ(jf.empty() && jf.matched == 12 && jf.flushed == 0,
               "all-12 consumption state wrong: empty=%d matched=%llu flushed=%llu", (int)jf.empty(),
               (unsigned long long)jf.matched, (unsigned long long)jf.flushed);
    }

    // 4. Lossless target divergence & stale queue flush (diverge at token 3 of 12!)
    {
      CHECK_EQ(jf.push(forced, 12, model::kVocab, 200, fe::kJfDraft), "re-push 12");
      auto d_p = std::make_unique<StepIn>();
      StepIn& d = *d_p;
      d.nsess = 1, d.sess_on[0] = 1, d.sess_slot[0] = 0, d.spos_end[0] = 1000, d.copy_on = 1, d.copy_cap = 32;
      d.copy_tok[0] = 9;
      int32_t jfb[12]{};
      const int nj = jf.peek(jfb, 12, 200);
      for (int i = 0; i < nj; ++i) d.copy_tok[1 + i] = jfb[i];
      d.copy[0] = CopyWin{0, 200, 0, 1 + nj, nj, kCopyModeJumpForward};
      for (int w = 1; w < kCopyWin; ++w) d.copy[w].ent = -1, d.copy[w].n = 0;
      std::vector<SpecState> ss_v(kMaxSess);
      SpecState* ss = ss_v.data();
      ss[0].next_rows = 2, ss[0].next_pos0 = 200, ss[0].next_tok[0] = 9, ss[0].next_tok[1] = 77;
      int row0[kMaxSess]{}, ncopy[kMaxSess]{};
      const int R = spec_batch_layout(d, ss, row0, ncopy);
      CHECK_EQ(R == 13 && ncopy[0] == 12, "diverge layout");

      // Target matches 500, 501, 502 then DIVERGES to true token 7777 instead of 503!
      int32_t fb[13];
      for (int i = 0; i < 13; ++i) fb[i] = 9999;
      fb[0] = 500;
      fb[1] = 501;
      fb[2] = 502;
      fb[3] = 7777;  // target true token wins!
      SpecVerdict v[kMaxSess]{};
      spec_batch_verdicts(d, fb, true, v);
      CHECK_EQ(v[0].rows == 4 && v[0].bonus == 7777, "diverge verdict mismatch: rows=%d bonus=%d", v[0].rows, v[0].bonus);
      for (int j = 0; j < v[0].rows; ++j) jf.on_emit(fb[j], 201 + j);
      CHECK_EQ(jf.empty() && jf.flushed == 1, "stale remainder was not flushed on target divergence!");

      // Verify CopySrc::window_priority now seamlessly falls back to CopySam!
      int32_t fb_win[16]{};
      bool fallback_jf = true;
      const int n_fb = cs.window_priority(fb_win, 16, 204, &fallback_jf);
      CHECK_EQ(!fallback_jf && n_fb == 4 && fb_win[0] == 900,
               "CopySrc fallback after JF flush failed: is_jf=%d n=%d tok0=%d", (int)fallback_jf, n_fb, fb_win[0]);
    }

    // 5. Chunked solo verification (20 forced tokens verified in 7+7+6 chunks)
    {
      int32_t span20[20];
      for (int i = 0; i < 20; ++i) span20[i] = 1000 + i;
      CHECK_EQ(jf.push(span20, 20, model::kVocab, 300, fe::kJfDraft), "push 20");
      int cur_pos = 300;
      std::vector<int32_t> emitted;
      int steps = 0;
      while (jf.ready_at(cur_pos)) {
        int32_t chunk[kDrafts];
        const int k = jf.peek(chunk, kDrafts, cur_pos);
        CHECK_EQ(k >= 1 && k <= kDrafts, "chunk size");
        // Target matches all k forced tokens + emits next forced token (if any) or 9999 as bonus
        for (int j = 0; j < k; ++j) {
          emitted.push_back(chunk[j]);
          ++cur_pos;
          CHECK_EQ(jf.on_emit(chunk[j], cur_pos), "chunk match");
        }
        const int32_t bonus = !jf.empty() ? jf.q.front() : 9999;
        emitted.push_back(bonus);
        ++cur_pos;
        if (!jf.empty()) CHECK_EQ(jf.on_emit(bonus, cur_pos), "bonus match");
        ++steps;
      }
      CHECK_EQ(steps == 3 && jf.empty() && (int)emitted.size() == 21 && emitted[0] == 1000 && emitted[19] == 1019 &&
                   emitted[20] == 9999,
               "chunked 20-token solo JF failed: steps=%d emitted=%zu", steps, emitted.size());
    }
    std::printf("  [3C] High-priority injection (mode=2 override, all-12 1-step commit, diverge flush, 20-tok chunked): PASS\n");
  }
}

}  // namespace

int main() {
  std::printf("Wave 5 Phase H Verification Suite (Live EcoSpec + Mid-Stream Jump-Forward FSM)\n");
  test_suite1_dspark_eco_top2();
  test_suite2_ecospec_live_resolve_and_kv();
  test_suite3_jump_forward_protocol_and_injection();
  std::printf("\nALL WAVE 5 PHASE H TESTS PASSED (0 errors)!\n");
  return 0;
}

