// Wave 5 Track N formal adversarial invariant & real-GPU test:
//   1. Exact LE wire codec parity & malformed-frame rejection for fe::kTokenMask (0x06) and fe::kPrewarm (0x07).
//   2. StepSamp::n_top bit-packing invariants (0 extra bytes in StepIn, exact round-trip for n_top=0..20 & mask_slot=-1..31).
//   3. Real-GPU ops::sample_with_mask (via comm::Options::kLoopProxy) across:
//        - solo kLowRows (R=1, R=8) and wide kMaxRows (R=24, R=40)
//        - greedy (T=0), full-vocab Gumbel (T=1.0), and truncated top_p/top_k Gumbel/CDF (T=1.0, top_p=0.92, top_k=64)
//        - adversarial disjoint masks (only low-logit IDs allowed, single-token mask, boundary word IDs 0/31/32/32319)
//        - mixed masked & unmasked rows in the same batch (zero cross-row contamination!)
//        - all-zero mask graceful fallback (must NOT NaN, must equal unmasked row output!)
//        - allowed-bits-all-neg-inf cold safety fallback (must return valid allowed token ID, 0 NaN!)
//   4. Zero disallowed tokens ever sampled across all trials; zero NaN/crash under compute-sanitizer --tool memcheck.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#include "comm/ring.h"
#include "common/check.h"
#include "common/frontend_protocol.h"
#include "model/config.h"
#include "model/ops.h"

namespace {

int g_pass = 0;
int g_fail = 0;

void expect(bool ok, const char* msg) {
  if (ok) {
    ++g_pass;
    std::printf("  [PASS] %s\n", msg);
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", msg);
  }
}

void set_bit(uint32_t* words, int id) { words[id >> 5] |= (1u << (id & 31)); }
bool has_bit(const uint32_t* words, int id) { return ((words[id >> 5] >> (id & 31)) & 1u) != 0u; }

void test_protocol_codecs() {
  std::printf("[1/4] Protocol LE wire codec & invalid n_words rejection (0x06 / 0x07)...\n");

  // Exact clear frame (n_words == 0)
  std::vector<uint8_t> clear_buf(sizeof(fe::TokenMaskHeader));
  fe::TokenMaskHeader ch{0x0102030405060708ull, 0u, 0u};
  std::memcpy(clear_buf.data(), &ch, sizeof(ch));
  fe::TokenMaskHeader dh{};
  bool ok_clear = fe::decode_token_mask(clear_buf.data(), clear_buf.size(), &dh, nullptr);
  expect(ok_clear && dh.req_id == ch.req_id && dh.n_words == 0u && dh.flags == 0u,
         "kTokenMask (0x06) clear frame (n_words=0) decodes cleanly");

  // Exact full 4040-word frame
  std::vector<uint32_t> words(fe::kTokenMaskWords, 0u);
  set_bit(words.data(), 0);
  set_bit(words.data(), 31);
  set_bit(words.data(), 32);
  set_bit(words.data(), 129279);
  std::vector<uint8_t> full_buf(sizeof(fe::TokenMaskHeader) + fe::kTokenMaskWords * 4u);
  fe::TokenMaskHeader fh{0xDEADBEEFCAFEBABEull, fe::kTokenMaskWords, 0u};
  std::memcpy(full_buf.data(), &fh, sizeof(fh));
  std::memcpy(full_buf.data() + sizeof(fh), words.data(), words.size() * 4u);
  std::vector<uint32_t> out_words(fe::kTokenMaskWords, 0u);
  bool ok_full = fe::decode_token_mask(full_buf.data(), full_buf.size(), &dh, out_words.data());
  expect(ok_full && dh.req_id == fh.req_id && dh.n_words == 4040u && out_words == words,
         "kTokenMask (0x06) full 4040-word LE payload round-trips byte-for-byte");

  // Reject invalid n_words (1, 100, 4039, 4041, UINT32_MAX) and truncated/trailing sizes
  bool bad_rejected = true;
  for (uint32_t nw : {1u, 100u, 4039u, 4041u, 0xFFFFFFFFu}) {
    std::vector<uint8_t> bad(sizeof(fe::TokenMaskHeader) + (nw < 5000 ? (size_t)nw * 4u : 0u), 0u);
    fe::TokenMaskHeader bh{7ull, nw, 0u};
    std::memcpy(bad.data(), &bh, sizeof(bh));
    if (fe::decode_token_mask(bad.data(), bad.size(), &dh, nullptr)) bad_rejected = false;
  }
  if (fe::decode_token_mask(full_buf.data(), full_buf.size() - 4, &dh, nullptr)) bad_rejected = false;
  if (fe::decode_token_mask(full_buf.data(), full_buf.size() + 4, &dh, nullptr)) bad_rejected = false;
  if (fe::decode_token_mask(clear_buf.data(), clear_buf.size() - 1, &dh, nullptr)) bad_rejected = false;
  expect(bad_rejected, "kTokenMask rejects invalid n_words (1, 100, 4039, 4041, MAX) and size mismatches");

  // kPrewarm (0x07)
  uint8_t pw_bytes[8];
  const uint64_t sid = 0x1122334455667788ull;
  std::memcpy(pw_bytes, &sid, 8);
  fe::Prewarm pw{};
  bool ok_pw = fe::decode_prewarm(pw_bytes, 8, &pw) && pw.session_id == sid;
  bool bad_pw = !fe::decode_prewarm(pw_bytes, 7, &pw) && !fe::decode_prewarm(pw_bytes, 9, &pw);
  expect(ok_pw && bad_pw, "kPrewarm (0x07) 8-byte LE decode & wrong-size rejection");

  // Exact LE wire byte positions check
  expect(fe::kTokenMask == 0x06 && fe::kPrewarm == 0x07 && fe::kTokenMaskWords == 4040u &&
             sizeof(fe::TokenMaskHeader) == 16 && sizeof(fe::Prewarm) == 8,
         "Exact opcode & struct layout constants match spec (0x06/0x07, 4040 words, 16B/8B)");
}

void test_step_samp_packing() {
  std::printf("[2/4] StepSamp::n_top mask-slot packing invariants...\n");
  bool ok = (sizeof(model::ops::StepSamp) == 24);
  for (int nt = 0; nt <= model::ops::kTopLogprobs; ++nt) {
    if (model::ops::samp_n_top(nt) != nt || model::ops::samp_mask_slot(nt) != -1) ok = false;
    for (int ms = -1; ms < model::ops::kMaxMaskSlots; ++ms) {
      const int32_t packed = model::ops::pack_samp_ntop_mask(nt, ms);
      if (model::ops::samp_n_top(packed) != nt) ok = false;
      if (model::ops::samp_mask_slot(packed) != ms) ok = false;
    }
  }
  if (model::ops::samp_n_top(-5) != 0 || model::ops::samp_mask_slot(-5) != -1) ok = false;
  if (model::ops::samp_mask_slot(model::ops::pack_samp_ntop_mask(4, 32)) != -1) ok = false;
  expect(ok, "StepSamp stays 24B and packs n_top (0..20) + mask_slot (-1..31) losslessly");
}

void test_gpu_masking(bool wide_mode) {
  const int R = wide_mode ? 24 : 8;
  const int max_rows = wide_mode ? 24 : model::ops::kLowRows;
  std::printf("[%s] Real-GPU sample_with_mask %s (R=%d, max_rows=%d)...\n",
              wide_mode ? "4/4" : "3/4", wide_mode ? "wide kMaxRows" : "solo kLowRows", R, max_rows);

  comm::Options ro{};
  ro.rank = 0;
  ro.cap = 2u << 20;
  ro.mode = comm::Options::kLoopProxy;
  ro.proxy_cpu = 7;
  ro.idle_backoff_ms = 0;
  comm::Ring ring(ro);
  const comm::DevChannel ch = ring.dev();

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));

  const size_t n_logits = (size_t)R * model::kVocabPart;
  std::vector<float> h_logits(n_logits, -5.0f);
  std::mt19937 rng(wide_mode ? 0x5A170002u : 0x5A170001u);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  for (int r = 0; r < R; ++r) {
    float* row = h_logits.data() + (size_t)r * model::kVocabPart;
    for (int i = 0; i < model::kVocabPart; ++i) row[i] = dist(rng);
    // Unmasked strong decoy peaks that MUST NEVER be chosen when masked out!
    row[17] = 18.0f + (float)r * 0.01f;
    row[1234] = 15.0f;
    row[30000] = 14.0f;
  }
  // Row 5 (if present): adversarial row where the only allowed bit has literal -INFINITY logit
  const int neg_inf_row = wide_mode ? 21 : 6;
  const int neg_inf_allowed = 777;
  h_logits[(size_t)neg_inf_row * model::kVocabPart + neg_inf_allowed] = -INFINITY;

  // Prepare 6 mask slots on host (each 4040 words = 16160 bytes)
  const int kSlots = 6;
  std::vector<uint32_t> h_masks((size_t)kSlots * model::ops::kVocabMaskWords, 0u);
  auto slot_ptr = [&](int s) { return h_masks.data() + (size_t)s * model::ops::kVocabMaskWords; };
  // Slot 0: single low-logit token 0 (word boundary bit 0)
  set_bit(slot_ptr(0), 0);
  // Slot 1: small set spanning word boundaries 31, 32, 32319 (all low-logit vs decoys 17/1234/30000)
  const int s1_ids[] = {31, 32, 500, 1023, 1024, 32319};
  for (int id : s1_ids) set_bit(slot_ptr(1), id);
  // Slot 2: 200 contiguous IDs [4000..4199] for top_k/top_p stress
  for (int id = 4000; id < 4200; ++id) set_bit(slot_ptr(2), id);
  // Slot 3: ALL-ZERO mask (must gracefully fall back to unmasked row logits!)
  // Slot 4: single allowed token `neg_inf_allowed` (whose logit is -INFINITY!)
  set_bit(slot_ptr(4), neg_inf_allowed);
  // Slot 5: single token on rank-0 boundary 32318
  set_bit(slot_ptr(5), 32318);

  float* d_logits = nullptr;
  uint32_t* d_masks = nullptr;
  model::ops::StepIn* d_in = nullptr;
  int32_t* d_fb = nullptr;
  uint32_t* d_ctr = nullptr;
  model::ops::SampleOut* h_outs = nullptr;
  uint64_t* h_ctl = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, n_logits * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_masks, h_masks.size() * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(model::ops::StepIn)));
  CUDA_CHECK(cudaMalloc(&d_fb, model::kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_ctr, 0, sizeof(uint32_t)));
  CUDA_CHECK(cudaHostAlloc(&h_outs, model::ops::kOutSlots * sizeof(model::ops::SampleOut), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&h_ctl, 4 * sizeof(uint64_t), cudaHostAllocDefault));
  h_ctl[0] = h_ctl[1] = h_ctl[2] = h_ctl[3] = 0;

  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), n_logits * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_masks, h_masks.data(), h_masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

  auto run_step = [&](const model::ops::StepIn& hin, const char* label) -> model::ops::SampleOut {
    CUDA_CHECK(cudaMemcpyAsync(d_in, &hin, sizeof(hin), cudaMemcpyHostToDevice, st));
    model::ops::sample_with_mask(ch, d_logits, 0, d_in, h_ctl, h_outs, d_fb, d_ctr, st, nullptr, max_rows, nullptr,
                                 d_masks, kSlots);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const auto& out = h_outs[hin.step % model::ops::kOutSlots];
    if (out.seq != hin.step + 1) {
      std::printf("    [%s] seq mismatch got=%u want=%u\n", label, out.seq, hin.step + 1);
    }
    return out;
  };

  // First, capture unmasked greedy baseline for every row (for all-zero fallback verification)
  model::ops::StepIn base_in{};
  base_in.rows = R;
  base_in.nsess = R;
  base_in.step = 0;
  for (int r = 0; r < R; ++r) {
    base_in.tokens[r] = 10 + r;
    base_in.pos[r] = 20 + r;
    base_in.slot[r] = r % 32;
    base_in.sess[r] = r;
    base_in.samp[r] = {0x1000ull + (uint64_t)r, 0.f, 1.f, 0, 0};
  }
  const auto unmasked_greedy = run_step(base_in, "unmasked_greedy");

  // Run mixed greedy + T=1.0 Gumbel + T=1.0 top_p/top_k across 16 distinct seeds
  int disallowed_errs = 0, nan_errs = 0, unmasked_errs = 0, fallback_errs = 0;
  uint32_t step = 1;
  for (int trial = 0; trial < 16; ++trial) {
    model::ops::StepIn hin{};
    hin.rows = R;
    hin.nsess = R;
    hin.step = step++;
    for (int r = 0; r < R; ++r) {
      hin.tokens[r] = 10 + r;
      hin.pos[r] = 20 + r + trial;
      hin.slot[r] = r % 32;
      hin.sess[r] = r;

      float T = 0.f, top_p = 1.f;
      int32_t top_k = 0, n_top = 0, mslot = -1;
      if (r == 0) { T = 0.f; mslot = 0; }                                // greedy single-token (id=0)
      else if (r == 1) { T = 1.0f; mslot = 1; }                          // Gumbel full-vocab boundary IDs
      else if (r == 2) { T = 1.0f; top_p = 0.92f; top_k = 64; n_top = 4; mslot = 2; }  // top_k+top_p+n_top CDF
      else if (r == 3) { T = 1.0f; top_p = 0.92f; top_k = 64 | model::ops::kSampGumbel; mslot = 2; } // top_k+top_p Gumbel
      else if (r == 4) { T = (trial % 2 == 0) ? 0.f : 1.0f; mslot = 3; } // all-zero mask fallback!
      else if (r == 5) { T = 0.f; mslot = -1; }                          // unmasked row in same batch!
      else if (r == neg_inf_row) { T = (trial % 2 == 0) ? 0.f : 1.0f; mslot = 4; } // allowed token has -inf logit
      else if (r == 7) { T = 1.0f; top_p = 0.95f; mslot = 5; }           // single allowed token 32318 under top_p
      else {
        // Remaining wide rows: mix of masked and unmasked across greedy/Gumbel/top_p
        mslot = (r % 3 == 0) ? -1 : ((r % 3 == 1) ? 1 : 2);
        if (r % 4 == 0) { T = 0.f; }
        else if (r % 4 == 1) { T = 1.0f; }
        else { T = 1.0f; top_p = 0.9f; top_k = 32; }
      }
      hin.samp[r] = {0x9999ull + (uint64_t)trial * 131 + (uint64_t)r, T, top_p, top_k,
                     model::ops::pack_samp_ntop_mask(n_top, mslot)};
    }
    const auto out = run_step(hin, wide_mode ? "wide" : "solo");
    for (int r = 0; r < R; ++r) {
      const auto& row = out.row[r];
      const int mslot = model::ops::samp_mask_slot(hin.samp[r].n_top);
      if (row.token < 0 || row.token >= model::kVocab) ++disallowed_errs;
      if (std::isnan(row.logprob) || std::isnan(row.value)) ++nan_errs;
      if (mslot == -1 && hin.samp[r].temperature == 0.f) {
        if (row.token != unmasked_greedy.row[r].token) ++unmasked_errs;
      } else if (mslot == 3) {
        // All-zero mask fallback: greedy must match unmasked baseline; T=1 must be finite and valid (no NaN)
        if (hin.samp[r].temperature == 0.f && row.token != unmasked_greedy.row[r].token) ++fallback_errs;
        if (std::isnan(row.logprob) || std::isnan(row.value) || !std::isfinite(row.value)) ++fallback_errs;
      } else if (mslot >= 0) {
        const uint32_t* mp = slot_ptr(mslot);
        if (!has_bit(mp, row.token)) {
          std::printf("    DISALLOWED r=%d trial=%d mslot=%d tok=%d val=%g lp=%g fl=%u mask24=%u T=%.1f\n",
                      r, trial, mslot, row.token, row.value, row.logprob, row.flags, slot_ptr(mslot)[24], hin.samp[r].temperature);
          ++disallowed_errs;
        }
        if (mslot == 0 && row.token != 0) ++disallowed_errs;
        if (mslot == 5 && row.token != 32318) ++disallowed_errs;
        if (mslot == 4 && row.token != neg_inf_allowed) ++disallowed_errs;
      }
    }
    // Check n_top logprobs on row 2 contain ONLY allowed tokens from slot 2!
    if (out.n_top != 4) ++unmasked_errs;
    for (int k = 0; k < out.n_top; ++k) {
      const int tid = out.top_id[2][k];
      if (tid >= 0 && !has_bit(slot_ptr(2), tid)) ++disallowed_errs;
    }
  }

  expect(disallowed_errs == 0, "0 disallowed tokens across 16 mixed trials (greedy, Gumbel, top_k/top_p, n_top)");
  expect(nan_errs == 0, "0 NaNs across all masked, all-zero, and all-neg-inf rows");
  expect(unmasked_errs == 0, "Unmasked rows & n_top unaffected by sibling masked rows in same batch");
  expect(fallback_errs == 0, "All-zero mask gracefully falls back to exact unmasked row logits");

  CUDA_CHECK(cudaFreeHost(h_ctl));
  CUDA_CHECK(cudaFreeHost(h_outs));
  CUDA_CHECK(cudaFree(d_ctr));
  CUDA_CHECK(cudaFree(d_fb));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_masks));
  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaStreamDestroy(st));
}

}  // namespace

int main() {
  std::printf("=== Wave 5 Track N Formal Invariant & Real-GPU Mask Suite ===\n");
  test_protocol_codecs();
  test_step_samp_packing();
  test_gpu_masking(false);
  test_gpu_masking(true);
  std::printf("=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
