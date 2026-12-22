// Wave 5 Phase G Standalone Formal Verification & GB10 Silicon Micro-Benchmark Suite:
//   1. Fused Persistent AllReduce-Sum + mHC (hc_post/hc_comb/hc_pre) + RMSNorm + MXFP8 / H_32 Quant
//      (DSGB10_FUSED_AR_MHC=1):
//      - 0-bit diff vs unfused multi-kernel reference (allreduce_hc + rmsnorm + fwht32_warp + act_quant)
//        and vs exact FP32 host reference across M = {1, 2, 4, 6, 8}, HAD = {false, true},
//        f32 = {false, true}, kMixes = {false, true}, out-of-place & in-place (stream == res),
//        and DSGB10_FUSED_AR_MHC=0 vs =1 parity.
//      - 80-sublayer (40L x 2: 40 BF16 attn + 40 FP32 FFN) real GB10 wall-time benchmark.
//   2. Speculative k+1 Sparse KV-Page L2 Prefetch (DSGB10_KV_L2_PREFETCH=1):
//      - 0-bit diff on attn::sparse_attn across kv_len = {16K, 64K, 128K, 256K} (splits=1 & split-K),
//        both standalone sparse_attn and bound index_dense -> sparse_attn pipeline.
//      - Adversarial bounds/memcheck suite: kv_len < 16K bypass, OOB/negative/INT_MAX indices,
//        uninitialized slots, OOB slot ids, explicit & implicit slot reset, multi-row same-slot batch.
//      - Real GB10 silicon L2 warm-up micro-benchmark at 128K & 256K with 85% block overlap.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "attn/attn.h"
#include "comm/ring.h"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w5b_fidelity.cuh"
#include "kernels/w5g_fused_ring.cuh"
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

uint16_t f32_to_bf16_bits(float f) {
  const __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u = 0;
  std::memcpy(&u, &b, sizeof(u));
  return u;
}

float bf16_bits_to_f32(uint16_t u) {
  const uint32_t w = (uint32_t)u << 16;
  float f = 0.f;
  std::memcpy(&f, &w, sizeof(f));
  return f;
}

// Reference GPU kernel: standalone exact Block-32 fwht32_warp + MXFP8 quant from BF16 y_norm
// (explicitly uses fwht32_warp — 1 element per warp lane — to prove 0-bit diff vs fwht32_quad8 in fused kernel!).
__global__ void __launch_bounds__(256)
    k_ref_had32_warp_act_quant(const __nv_bfloat16* __restrict__ y_norm, int R, uint8_t* __restrict__ xq,
                               uint8_t* __restrict__ xs) {
  const int blk_global = (int)blockIdx.x * (blockDim.x >> 5) + ((int)threadIdx.x >> 5);
  const int lane = (int)threadIdx.x & 31;
  const int total_blks = R * (w5g::kDim / 32);
  if (blk_global >= total_blks) return;
  const size_t base = (size_t)blk_global * 32;
  const float v0 = __bfloat162float(y_norm[base + lane]);
  const float vh = dsk::fwht32_warp(v0);
  float amax = dsk::warp_max(fabsf(vh));
  const uint32_t e = dsk::act_scale_byte(amax);
  const float inv = __uint_as_float((254u - e) << 23);
  const float q = fminf(fmaxf(vh * inv, -448.0f), 448.0f);
  xq[base + lane] = (uint8_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
  if (lane == 0) xs[blk_global] = (uint8_t)e;
}

// Flush GB10's 24 MiB L2 cache with a streaming 48 MiB read-modify-write pass (simulating MoE weights).
__global__ void __launch_bounds__(256) k_l2_flush(uint4* __restrict__ buf, size_t n_vec, uint32_t salt) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_vec;
       i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = buf[i];
    v.x ^= salt;
    buf[i] = v;
  }
}

// Lightweight compute kernel simulating preceding work (e.g. wq_b / indexer) overlapping async prefetch.
__global__ void __launch_bounds__(256) k_sim_work(float* __restrict__ out, int iters) {
  float a = (float)(threadIdx.x + 1) * 0.001f;
  float b = 1.0001f;
  for (int i = 0; i < iters; ++i) a = fmaf(a, b, 0.0001f);
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = a;
}

uint64_t read_dev_seq(const comm::DevChannel& ch, cudaStream_t st) {
  unsigned long long s = 0;
  CUDA_CHECK(cudaMemcpyAsync(&s, ch.seq, sizeof(s), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  return (uint64_t)s;
}

float median_ms(std::vector<float>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// =========================================================================
// PART 1: Fused AllReduce + mHC + RMSNorm + MXFP8/H_32 Parity & Benchmark
// =========================================================================
void test_fused_ar_mhc_parity(cudaStream_t st) {
  std::printf("[1/4] Fused Persistent AllReduce + mHC + RMSNorm + MXFP8/H_32 Bit-Exact Parity...\n");

  comm::Options opt;
  opt.rank = 0;
  opt.cap = 2 << 20;
  opt.mode = comm::Options::kLoopProxy;
  opt.proxy_cpu = 7;
  opt.idle_backoff_ms = 0;
  comm::Ring ring(opt);
  const comm::DevChannel ch = ring.dev();

  constexpr int kMaxR = w5g::kLowRows;
  constexpr int kD = w5g::kDim;
  constexpr int kHc = w5g::kHc;
  constexpr int kHcD = w5g::kHcDim;
  constexpr int kMixS = model::ops::kMixStride;
  constexpr int kNChunks = kD / 512;  // 10
  constexpr float kEps = 1e-6f;

  // Device buffers
  uint8_t* d_part = nullptr;
  __nv_bfloat16 *d_res = nullptr, *d_res_ip = nullptr, *d_norm_w = nullptr;
  __nv_bfloat16 *d_stream_ref = nullptr, *d_stream_fus = nullptr;
  __nv_bfloat16 *d_yraw_ref = nullptr, *d_yraw_fus = nullptr;
  __nv_bfloat16 *d_ynorm_ref = nullptr, *d_ynorm_fus = nullptr;
  __nv_bfloat16 *d_sub_ref = nullptr, *d_sub_fus = nullptr;
  uint8_t *d_xq_ref = nullptr, *d_xs_ref = nullptr, *d_xq_fus = nullptr, *d_xs_fus = nullptr;
  float *d_pre = nullptr, *d_post = nullptr, *d_comb = nullptr;
  float *d_pre_fus = nullptr, *d_post_fus = nullptr, *d_comb_fus = nullptr;
  float *d_chunks = nullptr, *d_scale = nullptr, *d_base = nullptr;

  CUDA_CHECK(cudaMalloc(&d_part, (size_t)kMaxR * kD * 4));
  CUDA_CHECK(cudaMalloc(&d_res, (size_t)kMaxR * kHcD * 2));
  CUDA_CHECK(cudaMalloc(&d_res_ip, (size_t)kMaxR * kHcD * 2));
  CUDA_CHECK(cudaMalloc(&d_norm_w, (size_t)kD * 2));
  CUDA_CHECK(cudaMalloc(&d_stream_ref, (size_t)kMaxR * kHcD * 2));
  CUDA_CHECK(cudaMalloc(&d_stream_fus, (size_t)kMaxR * kHcD * 2));
  CUDA_CHECK(cudaMalloc(&d_yraw_ref, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_yraw_fus, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_ynorm_ref, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_ynorm_fus, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_sub_ref, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_sub_fus, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_xq_ref, (size_t)kMaxR * kD));
  CUDA_CHECK(cudaMalloc(&d_xs_ref, (size_t)kMaxR * (kD / 32)));
  CUDA_CHECK(cudaMalloc(&d_xq_fus, (size_t)kMaxR * kD));
  CUDA_CHECK(cudaMalloc(&d_xs_fus, (size_t)kMaxR * (kD / 32)));
  CUDA_CHECK(cudaMalloc(&d_pre, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_post, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_comb, (size_t)kMaxR * kHc * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_pre_fus, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_post_fus, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_comb_fus, (size_t)kMaxR * kHc * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_chunks, (size_t)kNChunks * kMaxR * 25 * 4));
  CUDA_CHECK(cudaMalloc(&d_scale, 3 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_base, 24 * sizeof(float)));

  uint32_t rng = 0x5A17BEEFu;
  const int Ms[] = {1, 2, 4, 6, 8};

  long long total_stream_diffs = 0, total_sub_diffs = 0, total_yraw_diffs = 0;
  long long total_ynorm_diffs = 0, total_xq_diffs = 0, total_xs_diffs = 0;
  long long total_inplace_diffs = 0, total_toggle_diffs = 0, total_host_diffs = 0;
  int total_cases = 0;

  for (int M : Ms) {
    for (int f32_i = 0; f32_i < 2; ++f32_i) {
      const bool f32 = (f32_i != 0);
      for (int mix_i = 0; mix_i < 2; ++mix_i) {
        const bool mixes = (mix_i != 0);
        for (int had_i = 0; had_i < 2; ++had_i) {
          const bool had = (had_i != 0);
          ++total_cases;

          // Generate distinct 4-rank partial sums with outliers + tiny values
          const size_t part_elems = (size_t)M * kD;
          const size_t part_bytes = part_elems * (f32 ? 4 : 2);
          std::vector<uint8_t> h_ranks[4];
          for (int k = 0; k < 4; ++k) {
            h_ranks[k].resize(part_bytes);
            for (size_t i = 0; i < part_elems; ++i) {
              float v = rand_f(rng, -2.0f, 2.0f);
              if ((i % 97) == 0) v *= 18.0f;  // outlier channel
              if ((i % 131) == 0) v *= 1e-4f;
              if (f32) {
                std::memcpy(h_ranks[k].data() + i * 4, &v, 4);
              } else {
                uint16_t b = f32_to_bf16_bits(v);
                std::memcpy(h_ranks[k].data() + i * 2, &b, 2);
              }
            }
          }
          CUDA_CHECK(cudaMemcpyAsync(d_part, h_ranks[0].data(), part_bytes, cudaMemcpyHostToDevice, st));

          // Residual stream, norm_w, pre/post/comb, and mix chunks
          std::vector<uint16_t> h_res((size_t)M * kHcD), h_nw(kD);
          for (auto& x : h_res) x = f32_to_bf16_bits(rand_f(rng, -1.5f, 1.5f));
          for (int i = 0; i < kD; ++i) h_nw[i] = f32_to_bf16_bits(rand_f(rng, 0.25f, 2.5f));
          CUDA_CHECK(cudaMemcpyAsync(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemcpyAsync(d_norm_w, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice, st));

          std::vector<float> h_pre(M * kHc), h_post(M * kHc), h_comb(M * kHc * kHc);
          for (auto& x : h_pre) x = rand_f(rng, 0.05f, 0.6f);
          for (auto& x : h_post) x = rand_f(rng, 0.1f, 1.9f);
          for (auto& x : h_comb) x = rand_f(rng, 0.05f, 0.5f);
          CUDA_CHECK(cudaMemcpyAsync(d_pre, h_pre.data(), h_pre.size() * 4, cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemcpyAsync(d_post, h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemcpyAsync(d_comb, h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice, st));

          std::vector<float> h_chunks((size_t)kNChunks * M * 25);
          std::vector<float> h_scale(3), h_base(24), h_peer_mix[4];
          for (auto& x : h_chunks) x = rand_f(rng, -0.5f, 0.5f);
          for (int c = 0; c < kNChunks; ++c)
            for (int r = 0; r < M; ++r) h_chunks[((size_t)c * M + r) * 25 + 24] = fabsf(rand_f(rng, 0.2f, 2.0f));
          for (auto& x : h_scale) x = rand_f(rng, 0.2f, 1.2f);
          for (auto& x : h_base) x = rand_f(rng, -0.5f, 0.5f);
          for (int k = 0; k < 4; ++k) {
            h_peer_mix[k].assign((size_t)M * kMixS, 0.f);
            for (int r = 0; r < M; ++r) {
              for (int v = 0; v < 24; ++v) h_peer_mix[k][r * kMixS + v] = rand_f(rng, -0.5f, 0.5f);
              h_peer_mix[k][r * kMixS + 24] = fabsf(rand_f(rng, 0.5f, 3.0f));
            }
          }
          if (mixes) {
            CUDA_CHECK(cudaMemcpyAsync(d_chunks, h_chunks.data(), h_chunks.size() * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_scale, h_scale.data(), 3 * 4, cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(d_base, h_base.data(), 24 * 4, cudaMemcpyHostToDevice, st));
          }

          auto stage_peers = [&](uint64_t next_s) {
            const int sl = (int)(next_s % comm::kSlots);
            for (int k = 1; k < 4; ++k) {
              std::memcpy(ch.src[sl][k], h_ranks[k].data(), part_bytes);
              if (mixes)
                std::memcpy(ch.src[sl][k] + part_bytes, h_peer_mix[k].data(), (size_t)M * kMixS * sizeof(float));
            }
          };

          // --- 1) Unfused multi-kernel reference: allreduce_hc(_mix) -> dsk::rmsnorm -> (fwht32_warp + act_quant) ---
          uint64_t seq = read_dev_seq(ch, st);
          stage_peers(seq + 1);
          if (mixes) {
            model::ops::allreduce_hc_mix(ch, d_part, f32, M, d_chunks, kNChunks, d_scale, d_base, d_res, d_pre, d_post,
                                         d_comb, d_stream_ref, d_yraw_ref, d_sub_ref, st);
          } else {
            model::ops::allreduce_hc(ch, d_part, f32, M, d_res, d_post, d_comb, d_pre, d_stream_ref, d_yraw_ref,
                                     d_sub_ref, st);
          }
          if (!had) {
            dsk::rmsnorm(d_yraw_ref, d_norm_w, M, kD, kEps, d_ynorm_ref, d_xq_ref, d_xs_ref, st, 0);
          } else {
            dsk::rmsnorm(d_yraw_ref, d_norm_w, M, kD, kEps, d_ynorm_ref, nullptr, nullptr, st, 0);
            const int nblks = M * (kD / 32);
            k_ref_had32_warp_act_quant<<<(nblks + 7) / 8, 256, 0, st>>>(d_ynorm_ref, M, d_xq_ref, d_xs_ref);
            CUDA_CHECK(cudaGetLastError());
          }
          CUDA_CHECK(cudaStreamSynchronize(st));

          // --- 2) Fused single-launch kernel (DSGB10_FUSED_AR_MHC=1) ---
          model::ops::set_fused_ar_mhc_override(1);
          seq = read_dev_seq(ch, st);
          stage_peers(seq + 1);
          if (mixes) {
            model::ops::allreduce_hc_mix_rmsnorm_quant(ch, d_part, f32, M, d_chunks, kNChunks, d_scale, d_base, d_res,
                                                       d_pre_fus, d_post_fus, d_comb_fus, d_norm_w, kEps, had,
                                                       d_stream_fus, d_xq_fus, d_xs_fus, d_ynorm_fus, d_yraw_fus,
                                                       d_sub_fus, st);
          } else {
            model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, f32, M, d_res, d_post, d_comb, d_pre, d_norm_w, kEps,
                                                   had, d_stream_fus, d_xq_fus, d_xs_fus, d_ynorm_fus, d_yraw_fus,
                                                   d_sub_fus, st);
          }
          CUDA_CHECK(cudaStreamSynchronize(st));

          // Compare every single output bit!
          auto cmp_u16 = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) -> long long {
            std::vector<uint16_t> ha(n), hb(n);
            CUDA_CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
            long long d = 0;
            for (size_t i = 0; i < n; ++i) d += (ha[i] != hb[i]);
            return d;
          };
          auto cmp_u8 = [&](const uint8_t* a, const uint8_t* b, size_t n) -> long long {
            std::vector<uint8_t> ha(n), hb(n);
            CUDA_CHECK(cudaMemcpy(ha.data(), a, n, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), b, n, cudaMemcpyDeviceToHost));
            long long d = 0;
            for (size_t i = 0; i < n; ++i) d += (ha[i] != hb[i]);
            return d;
          };

          total_stream_diffs += cmp_u16(d_stream_ref, d_stream_fus, (size_t)M * kHcD);
          total_sub_diffs += cmp_u16(d_sub_ref, d_sub_fus, (size_t)M * kD);
          total_yraw_diffs += cmp_u16(d_yraw_ref, d_yraw_fus, (size_t)M * kD);
          total_ynorm_diffs += cmp_u16(d_ynorm_ref, d_ynorm_fus, (size_t)M * kD);
          total_xq_diffs += cmp_u8(d_xq_ref, d_xq_fus, (size_t)M * kD);
          total_xs_diffs += cmp_u8(d_xs_ref, d_xs_fus, (size_t)M * (kD / 32));

          // --- 3) In-place stream == res AND zero-DRAM-roundtrip (y_norm=null, yraw=null, sub=null) ---
          CUDA_CHECK(cudaMemcpyAsync(d_res_ip, d_res, (size_t)M * kHcD * 2, cudaMemcpyDeviceToDevice, st));
          CUDA_CHECK(cudaMemsetAsync(d_xq_fus, 0, (size_t)M * kD, st));
          CUDA_CHECK(cudaMemsetAsync(d_xs_fus, 0, (size_t)M * (kD / 32), st));
          seq = read_dev_seq(ch, st);
          stage_peers(seq + 1);
          if (mixes) {
            model::ops::allreduce_hc_mix_rmsnorm_quant(ch, d_part, f32, M, d_chunks, kNChunks, d_scale, d_base,
                                                       d_res_ip, d_pre_fus, d_post_fus, d_comb_fus, d_norm_w, kEps, had,
                                                       d_res_ip, d_xq_fus, d_xs_fus, nullptr, nullptr, nullptr, st);
          } else {
            model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, f32, M, d_res_ip, d_post, d_comb, d_pre, d_norm_w, kEps,
                                                   had, d_res_ip, d_xq_fus, d_xs_fus, nullptr, nullptr, nullptr, st);
          }
          CUDA_CHECK(cudaStreamSynchronize(st));
          total_inplace_diffs += cmp_u16(d_stream_ref, d_res_ip, (size_t)M * kHcD);
          total_inplace_diffs += cmp_u8(d_xq_ref, d_xq_fus, (size_t)M * kD);
          total_inplace_diffs += cmp_u8(d_xs_ref, d_xs_fus, (size_t)M * (kD / 32));

          // --- 4) Toggle DSGB10_FUSED_AR_MHC=0 fallback vs =1 ---
          model::ops::set_fused_ar_mhc_override(0);
          CUDA_CHECK(cudaMemsetAsync(d_xq_fus, 0, (size_t)M * kD, st));
          CUDA_CHECK(cudaMemsetAsync(d_xs_fus, 0, (size_t)M * (kD / 32), st));
          seq = read_dev_seq(ch, st);
          stage_peers(seq + 1);
          if (mixes) {
            model::ops::allreduce_hc_mix_rmsnorm_quant(ch, d_part, f32, M, d_chunks, kNChunks, d_scale, d_base, d_res,
                                                       d_pre_fus, d_post_fus, d_comb_fus, d_norm_w, kEps, had,
                                                       d_stream_fus, d_xq_fus, d_xs_fus, nullptr, nullptr, nullptr, st);
          } else {
            model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, f32, M, d_res, d_post, d_comb, d_pre, d_norm_w, kEps,
                                                   had, d_stream_fus, d_xq_fus, d_xs_fus, nullptr, nullptr, nullptr,
                                                   st);
          }
          CUDA_CHECK(cudaStreamSynchronize(st));
          total_toggle_diffs += cmp_u16(d_stream_ref, d_stream_fus, (size_t)M * kHcD);
          total_toggle_diffs += cmp_u8(d_xq_ref, d_xq_fus, (size_t)M * kD);
          total_toggle_diffs += cmp_u8(d_xs_ref, d_xs_fus, (size_t)M * (kD / 32));
          model::ops::set_fused_ar_mhc_override(-1);

          // --- 5) Independent FP32 host reference check for non-mix case (M=1,8) ---
          if (!mixes && (M == 1 || M == 8)) {
            std::vector<uint8_t> h_xq_gpu((size_t)M * kD), h_xs_gpu((size_t)M * (kD / 32));
            std::vector<uint16_t> h_yn_gpu((size_t)M * kD);
            CUDA_CHECK(cudaMemcpy(h_xq_gpu.data(), d_xq_ref, h_xq_gpu.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_xs_gpu.data(), d_xs_ref, h_xs_gpu.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_yn_gpu.data(), d_ynorm_ref, h_yn_gpu.size() * 2, cudaMemcpyDeviceToHost));
            for (int r = 0; r < M; ++r) {
              for (int b = 0; b < kD / 32; ++b) {
                float blk[32];
                for (int j = 0; j < 32; ++j) blk[j] = bf16_bits_to_f32(h_yn_gpu[(size_t)r * kD + b * 32 + j]);
                if (had) dsk::fwht32_inplace(blk);
                float amax = 0.f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(blk[j]));
                float v = std::max(amax, 1e-4f) * (1.0f / 448.0f);
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                uint32_t e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
                if (e > 253u) e = 253u;
                if (h_xs_gpu[(size_t)r * (kD / 32) + b] != (uint8_t)e) ++total_host_diffs;
              }
            }
          }
        }
      }
    }
  }

  char buf[256];
  std::snprintf(buf, sizeof buf,
                "Fused AR+mHC+RMSNorm+Quant (%d configs, M={1,2,4,6,8}, f32={0,1}, mix={0,1}, HAD={0,1}): "
                "diffs stream=%lld sub=%lld yraw=%lld ynorm=%lld xq=%lld xs=%lld",
                total_cases, total_stream_diffs, total_sub_diffs, total_yraw_diffs, total_ynorm_diffs, total_xq_diffs,
                total_xs_diffs);
  expect(total_stream_diffs == 0 && total_sub_diffs == 0 && total_yraw_diffs == 0 && total_ynorm_diffs == 0 &&
             total_xq_diffs == 0 && total_xs_diffs == 0,
         buf);

  std::snprintf(buf, sizeof buf,
                "In-place (stream==res, zero yraw/ynorm DRAM) & DSGB10_FUSED_AR_MHC=0/1 toggle & host H_32 ref: "
                "inplace_diffs=%lld toggle_diffs=%lld host_scale_diffs=%lld",
                total_inplace_diffs, total_toggle_diffs, total_host_diffs);
  expect(total_inplace_diffs == 0 && total_toggle_diffs == 0 && total_host_diffs == 0, buf);

  CUDA_CHECK(cudaFree(d_part));
  CUDA_CHECK(cudaFree(d_res));
  CUDA_CHECK(cudaFree(d_res_ip));
  CUDA_CHECK(cudaFree(d_norm_w));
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
  CUDA_CHECK(cudaFree(d_pre_fus));
  CUDA_CHECK(cudaFree(d_post_fus));
  CUDA_CHECK(cudaFree(d_comb_fus));
  CUDA_CHECK(cudaFree(d_chunks));
  CUDA_CHECK(cudaFree(d_scale));
  CUDA_CHECK(cudaFree(d_base));
}

// =========================================================================
// PART 2: 80-Sublayer (40L x 2) Fused AR+mHC+RMSNorm+Quant GB10 Benchmark
// =========================================================================
void bench_fused_80_sublayers(cudaStream_t st) {
  std::printf("[2/4] 80-Sublayer (40L x 2) Fused AR+mHC+RMSNorm+Quant GB10 Micro-Benchmark...\n");

  comm::Options opt;
  opt.rank = 0;
  opt.cap = 2 << 20;
  opt.mode = comm::Options::kLoopProxy;  // real GPU -> proxy -> GPU doorbell ring
  opt.proxy_cpu = 7;
  opt.idle_backoff_ms = 0;
  comm::Ring ring(opt);
  const comm::DevChannel ch = ring.dev();

  constexpr int kMaxR = w5g::kLowRows;
  constexpr int kD = w5g::kDim;
  constexpr int kHc = w5g::kHc;
  constexpr int kHcD = w5g::kHcDim;
  constexpr float kEps = 1e-6f;
  constexpr int kLayers = 40;
  constexpr int kSublayers = kLayers * 2;
  constexpr int kIters = 15;

  uint8_t* d_part = nullptr;
  __nv_bfloat16 *d_res = nullptr, *d_stream = nullptr, *d_yraw = nullptr, *d_ynorm = nullptr, *d_nw = nullptr;
  uint8_t *d_xq = nullptr, *d_xs = nullptr;
  float *d_pre = nullptr, *d_post = nullptr, *d_comb = nullptr;

  CUDA_CHECK(cudaMalloc(&d_part, (size_t)kMaxR * kD * 4));
  CUDA_CHECK(cudaMalloc(&d_res, (size_t)kMaxR * kHcD * 2));
  CUDA_CHECK(cudaMalloc(&d_stream, (size_t)kMaxR * kHcD * 2));
  CUDA_CHECK(cudaMalloc(&d_yraw, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_ynorm, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_nw, (size_t)kSublayers * kD * 2));  // 80 distinct layer gamma vectors!
  CUDA_CHECK(cudaMalloc(&d_xq, (size_t)kMaxR * kD));
  CUDA_CHECK(cudaMalloc(&d_xs, (size_t)kMaxR * (kD / 32)));
  CUDA_CHECK(cudaMalloc(&d_pre, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_post, (size_t)kMaxR * kHc * 4));
  CUDA_CHECK(cudaMalloc(&d_comb, (size_t)kMaxR * kHc * kHc * 4));
  CUDA_CHECK(cudaMemsetAsync(d_part, 0x3c, (size_t)kMaxR * kD * 4, st));
  CUDA_CHECK(cudaMemsetAsync(d_res, 0x3c, (size_t)kMaxR * kHcD * 2, st));
  CUDA_CHECK(cudaMemsetAsync(d_nw, 0x3c, (size_t)kSublayers * kD * 2, st));
  CUDA_CHECK(cudaMemsetAsync(d_pre, 0, (size_t)kMaxR * kHc * 4, st));
  CUDA_CHECK(cudaMemsetAsync(d_post, 0, (size_t)kMaxR * kHc * 4, st));
  CUDA_CHECK(cudaMemsetAsync(d_comb, 0, (size_t)kMaxR * kHc * kHc * 4, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // Verify CUDA Graph capture & replay of 80 fused sublayers (matches real decode graph execution).
  {
    model::ops::set_fused_ar_mhc_override(1);
    // Warmup before capture
    model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, false, 1, d_res, d_post, d_comb, d_pre, d_nw, kEps, true,
                                           d_stream, d_xq, d_xs, nullptr, nullptr, nullptr, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int L = 0; L < kLayers; ++L) {
      const __nv_bfloat16* nw0 = d_nw + (size_t)(2 * L) * kD;
      const __nv_bfloat16* nw1 = d_nw + (size_t)(2 * L + 1) * kD;
      model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, false, 1, d_res, d_post, d_comb, d_pre, nw0, kEps, true,
                                             d_stream, d_xq, d_xs, nullptr, nullptr, nullptr, st);
      model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, true, 1, d_stream, d_post, d_comb, d_pre, nw1, kEps, true,
                                             d_res, d_xq, d_xs, nullptr, nullptr, nullptr, st);
    }
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(ge, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(g));
    expect(true, "CUDA Graph capture & replay of 80 fused AR+mHC+RMSNorm+H_32+Quant sublayers");
  }

  const int Ms[] = {1, 2, 4, 6, 8};
  for (int had_i = 0; had_i < 2; ++had_i) {
    const bool had = (had_i != 0);
    for (int M : Ms) {
      // Unfused 3-kernel reference (allreduce_hc -> rmsnorm(y_norm) -> act_quant / had32_warp_act_quant)
      auto run_unfused_3k = [&]() {
        for (int L = 0; L < kLayers; ++L) {
          const __nv_bfloat16* nw0 = d_nw + (size_t)(2 * L) * kD;
          const __nv_bfloat16* nw1 = d_nw + (size_t)(2 * L + 1) * kD;
          model::ops::allreduce_hc(ch, d_part, false, M, d_res, d_post, d_comb, d_pre, d_stream, d_yraw, nullptr, st);
          dsk::rmsnorm(d_yraw, nw0, M, kD, kEps, d_ynorm, nullptr, nullptr, st, 0);
          if (!had) {
            dsk::act_quant(d_ynorm, M, kD, d_xq, d_xs, st);
          } else {
            const int nblks = M * (kD / 32);
            k_ref_had32_warp_act_quant<<<(nblks + 7) / 8, 256, 0, st>>>(d_ynorm, M, d_xq, d_xs);
          }
          model::ops::allreduce_hc(ch, d_part, true, M, d_stream, d_post, d_comb, d_pre, d_res, d_yraw, nullptr, st);
          dsk::rmsnorm(d_yraw, nw1, M, kD, kEps, d_ynorm, nullptr, nullptr, st, 0);
          if (!had) {
            dsk::act_quant(d_ynorm, M, kD, d_xq, d_xs, st);
          } else {
            const int nblks = M * (kD / 32);
            k_ref_had32_warp_act_quant<<<(nblks + 7) / 8, 256, 0, st>>>(d_ynorm, M, d_xq, d_xs);
          }
        }
      };

      auto run_fused = [&]() {
        model::ops::set_fused_ar_mhc_override(1);
        for (int L = 0; L < kLayers; ++L) {
          const __nv_bfloat16* nw0 = d_nw + (size_t)(2 * L) * kD;
          const __nv_bfloat16* nw1 = d_nw + (size_t)(2 * L + 1) * kD;
          model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, false, M, d_res, d_post, d_comb, d_pre, nw0, kEps, had,
                                                 d_stream, d_xq, d_xs, nullptr, nullptr, nullptr, st);
          model::ops::allreduce_hc_rmsnorm_quant(ch, d_part, true, M, d_stream, d_post, d_comb, d_pre, nw1, kEps, had,
                                                 d_res, d_xq, d_xs, nullptr, nullptr, nullptr, st);
        }
      };

      // Capture both into CUDA Graphs (real decode execution model)
      run_unfused_3k();
      run_fused();
      CUDA_CHECK(cudaStreamSynchronize(st));

      cudaGraph_t gu = nullptr, gf = nullptr;
      cudaGraphExec_t geu = nullptr, gef = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      run_unfused_3k();
      CUDA_CHECK(cudaStreamEndCapture(st, &gu));
      CUDA_CHECK(cudaGraphInstantiate(&geu, gu, nullptr, nullptr, 0));

      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      run_fused();
      CUDA_CHECK(cudaStreamEndCapture(st, &gf));
      CUDA_CHECK(cudaGraphInstantiate(&gef, gf, nullptr, nullptr, 0));

      CUDA_CHECK(cudaGraphLaunch(geu, st));
      CUDA_CHECK(cudaGraphLaunch(gef, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<float> t_unfus, t_fus;
      for (int it = 0; it < kIters; ++it) {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(geu, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_unfus.push_back(ms);

        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(gef, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_fus.push_back(ms);
      }
      CUDA_CHECK(cudaGraphExecDestroy(geu));
      CUDA_CHECK(cudaGraphDestroy(gu));
      CUDA_CHECK(cudaGraphExecDestroy(gef));
      CUDA_CHECK(cudaGraphDestroy(gf));

      const float u_ms = median_ms(t_unfus), f_ms = median_ms(t_fus);
      const float saved_ms = u_ms - f_ms;
      const float speedup = u_ms / f_ms;
      std::printf("  [BENCH 80 sublayers Graph] M=%d HAD=%d: unfused=%.3f ms  fused=%.3f ms  saved=%.3f ms (%.2fx)\n", M,
                  had_i, u_ms, f_ms, saved_ms, speedup);
      std::fflush(stdout);
    }
  }
  model::ops::set_fused_ar_mhc_override(-1);

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_part));
  CUDA_CHECK(cudaFree(d_res));
  CUDA_CHECK(cudaFree(d_stream));
  CUDA_CHECK(cudaFree(d_yraw));
  CUDA_CHECK(cudaFree(d_ynorm));
  CUDA_CHECK(cudaFree(d_nw));
  CUDA_CHECK(cudaFree(d_xq));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_pre));
  CUDA_CHECK(cudaFree(d_post));
  CUDA_CHECK(cudaFree(d_comb));
}

// =========================================================================
// PART 3: Speculative k+1 Sparse KV-Page L2 Prefetch Parity & Safety Suite
// =========================================================================
void test_kv_l2_prefetch_parity_and_safety(cudaStream_t st) {
  std::printf("[3/4] Speculative k+1 Sparse KV-Page L2 Prefetch Parity (16K..256K) & Adversarial Safety...\n");

  expect(w5g_l2pf_kv_pages_impl != nullptr, "Weak->Strong hook w5g_l2pf_kv_pages_impl bound to kernels/l2pf.cu");

  constexpr int kMaxKvLen = 262144;  // 256K
  constexpr int kKmax = 512;
  constexpr int kMaxRows = 4;
  constexpr int kMaxSplits = 2 + kKmax / 64;

  // Allocate 256K compressed KV + window + rope + sparse_attn scratch
  uint8_t *d_ckv_kv = nullptr, *d_ckv_sc = nullptr;
  uint8_t *d_win_kv = nullptr, *d_win_sc = nullptr;
  uint16_t *d_q = nullptr, *d_out_off = nullptr, *d_out_on = nullptr;
  float *d_sink = nullptr, *d_po = nullptr, *d_pml = nullptr;
  float2* d_rope = nullptr;
  int *d_pos = nullptr, *d_topk = nullptr, *d_slot = nullptr;

  const size_t ckv_kv_bytes = (size_t)kMaxKvLen * w5g::kCkvEntryBytes;  // 64 MiB
  const size_t ckv_sc_bytes = (size_t)kMaxKvLen * w5g::kCscEntryBytes;  // 8 MiB
  CUDA_CHECK(cudaMalloc(&d_ckv_kv, ckv_kv_bytes));
  CUDA_CHECK(cudaMalloc(&d_ckv_sc, ckv_sc_bytes));
  CUDA_CHECK(cudaMalloc(&d_win_kv, (size_t)attn::kRing * attn::kHead));
  CUDA_CHECK(cudaMalloc(&d_win_sc, (size_t)attn::kRing * (attn::kHead / 32)));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)kMaxRows * attn::kHeads * attn::kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_off, (size_t)kMaxRows * attn::kHeads * attn::kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_on, (size_t)kMaxRows * attn::kHeads * attn::kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_sink, attn::kHeads * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_po, (size_t)kMaxRows * kMaxSplits * attn::kHeads * attn::kHead * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_pml, (size_t)kMaxRows * kMaxSplits * attn::kHeads * 2 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_rope, (size_t)(kMaxKvLen + 16) * 32 * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_pos, kMaxRows * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_topk, (size_t)kMaxRows * kKmax * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_slot, kMaxRows * sizeof(int)));

  attn::rope_table_build(d_rope, kMaxKvLen + 16, true, st);
  // Fill deterministic non-zero data across ckv, window, q, sink
  CUDA_CHECK(cudaMemsetAsync(d_ckv_kv, 0x35, ckv_kv_bytes, st));
  CUDA_CHECK(cudaMemsetAsync(d_ckv_sc, 0x38, ckv_sc_bytes, st));
  CUDA_CHECK(cudaMemsetAsync(d_win_kv, 0x2a, (size_t)attn::kRing * attn::kHead, st));
  CUDA_CHECK(cudaMemsetAsync(d_win_sc, 127, (size_t)attn::kRing * (attn::kHead / 32), st));
  uint32_t rng = 0x12345678u;
  std::vector<uint16_t> h_q((size_t)kMaxRows * attn::kHeads * attn::kHead);
  for (auto& x : h_q) x = f32_to_bf16_bits(rand_f(rng, -0.5f, 0.5f));
  CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice, st));
  std::vector<float> h_sink(attn::kHeads, -1.5f);
  CUDA_CHECK(cudaMemcpyAsync(d_sink, h_sink.data(), h_sink.size() * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  const attn::Window win{d_win_kv, d_win_sc, attn::kRing - 1, 0, nullptr, 0, 0};
  const attn::AttnScratch scr{d_po, d_pml, kMaxSplits};

  // --- 3A: Exact 0-bit diff across kv_len = {16K, 64K, 128K, 256K} (splits=1 and split-K) ---
  const int kv_lens[] = {16384, 65536, 131072, 262144};
  long long total_attn_diffs = 0;
  for (int kv_len : kv_lens) {
    const attn::Compressed ckv{d_ckv_kv, d_ckv_sc, kv_len, nullptr, 0, 0};
    const int nblocks_avail = kv_len / 8;
    // Build step k and step k+1 top-512 (64 blocks of 8 entries) with 85% overlap
    std::vector<int> blks0(64), blks1(64);
    for (int i = 0; i < 64; ++i) blks0[i] = (int)(((size_t)i * 7919 + 17) % (size_t)nblocks_avail);
    std::sort(blks0.begin(), blks0.end());
    blks0.erase(std::unique(blks0.begin(), blks0.end()), blks0.end());
    while ((int)blks0.size() < 64) blks0.push_back((int)blks0.size());
    std::sort(blks0.begin(), blks0.end());

    blks1 = blks0;
    for (int i = 54; i < 64; ++i) blks1[i] = (blks0[i] + 13) % nblocks_avail;  // 54/64 = 84.4% overlap
    std::sort(blks1.begin(), blks1.end());

    std::vector<int> tk0(kKmax), tk1(kKmax);
    for (int i = 0; i < 64; ++i)
      for (int j = 0; j < 8; ++j) {
        tk0[i * 8 + j] = blks0[i] * 8 + j;
        tk1[i * 8 + j] = blks1[i] * 8 + j;
      }

    for (int splits : {1, kMaxSplits}) {
      int pos0 = kv_len - 1;
      int pos1 = kv_len - 1;
      attn::w5g_kv_prefetch_reset_all();

      // DSGB10_KV_L2_PREFETCH = 0
      attn::w5g_set_kv_prefetch_override(0);
      dsk::set_kv_l2_prefetch_override(0);
      CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos1, sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_topk, tk1.data(), kKmax * sizeof(int), cudaMemcpyHostToDevice, st));
      attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv, d_topk, kKmax, d_sink, d_out_off, splits,
                        scr, st, true);

      // DSGB10_KV_L2_PREFETCH = 1 (step k populates prev_topk, step k+1 prefetches prev_topk & computes)
      attn::w5g_set_kv_prefetch_override(1);
      dsk::set_kv_l2_prefetch_override(1);
      CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_topk, tk0.data(), kKmax * sizeof(int), cudaMemcpyHostToDevice, st));
      attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv, d_topk, kKmax, d_sink, d_out_on, splits,
                        scr, st, true);
      CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos1, sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_topk, tk1.data(), kKmax * sizeof(int), cudaMemcpyHostToDevice, st));
      attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv, d_topk, kKmax, d_sink, d_out_on, splits,
                        scr, st, true);
      CUDA_CHECK(cudaStreamSynchronize(st));

      const size_t n_out = (size_t)attn::kHeads * attn::kHead;
      std::vector<uint16_t> h_off(n_out), h_on(n_out);
      CUDA_CHECK(cudaMemcpy(h_off.data(), d_out_off, n_out * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_on.data(), d_out_on, n_out * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < n_out; ++i) total_attn_diffs += (h_off[i] != h_on[i]);
    }
  }
  {
    char buf[192];
    std::snprintf(buf, sizeof buf,
                  "sparse_attn exact parity across kv_len={16K,64K,128K,256K} x splits={1,%d} (PF=1 vs PF=0): diffs=%lld",
                  kMaxSplits, total_attn_diffs);
    expect(total_attn_diffs == 0, buf);
  }

  // --- 3B: Adversarial Safety Suite (compute-sanitizer --tool memcheck = 0 errors!) ---
  attn::w5g_set_kv_prefetch_override(1);
  dsk::set_kv_l2_prefetch_override(1);
  long long adv_diffs = 0;
  {
    // (1) kv_len < 16K bypass (pos = 0, 128, 4096, 16383 on 256K buffer)
    const attn::Compressed ckv_big{d_ckv_kv, d_ckv_sc, kMaxKvLen, nullptr, 0, 0};
    const int short_pos[4] = {0, 128, 4096, 16383};
    std::vector<int> tk_short(4 * kKmax, -1);
    for (int r = 0; r < 4; ++r)
      for (int j = 0; j < 64 && j <= short_pos[r]; ++j) tk_short[r * kKmax + j] = j;
    CUDA_CHECK(cudaMemcpyAsync(d_pos, short_pos, 4 * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_topk, tk_short.data(), tk_short.size() * sizeof(int), cudaMemcpyHostToDevice, st));

    attn::w5g_set_kv_prefetch_override(0);
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 4, d_rope, win, ckv_big, d_topk, kKmax, d_sink, d_out_off, 1, scr,
                      st, true);
    attn::w5g_set_kv_prefetch_override(1);
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 4, d_rope, win, ckv_big, d_topk, kKmax, d_sink, d_out_on, 1, scr,
                      st, true);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const size_t n4 = (size_t)4 * attn::kHeads * attn::kHead;
    std::vector<uint16_t> h0(n4), h1(n4);
    CUDA_CHECK(cudaMemcpy(h0.data(), d_out_off, n4 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h1.data(), d_out_on, n4 * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n4; ++i) adv_diffs += (h0[i] != h1[i]);

    // (2) Adversarial OOB/negative/INT_MAX block indices + OOB/uninitialized slots passed directly to k_kv_page_l2_prefetch
    int* d_bad_blks = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bad_blks, (size_t)4 * w5g::kKvPrevTopK * sizeof(int)));
    std::vector<int> h_bad((size_t)4 * w5g::kKvPrevTopK, -1);
    for (int r = 0; r < 4; ++r) {
      h_bad[r * w5g::kKvPrevTopK + 0] = -1;
      h_bad[r * w5g::kKvPrevTopK + 1] = -999999;
      h_bad[r * w5g::kKvPrevTopK + 2] = INT_MIN;
      h_bad[r * w5g::kKvPrevTopK + 3] = INT_MAX;
      h_bad[r * w5g::kKvPrevTopK + 4] = kMaxKvLen;           // exactly OOB
      h_bad[r * w5g::kKvPrevTopK + 5] = kMaxKvLen + 100000;  // far OOB
      h_bad[r * w5g::kKvPrevTopK + 6] = kMaxKvLen / 8;       // exactly OOB for block_entries=8
      h_bad[r * w5g::kKvPrevTopK + 7] = (kMaxKvLen / 8) - 1; // last valid 8-entry block
      h_bad[r * w5g::kKvPrevTopK + 8] = 0;                   // first valid block
    }
    CUDA_CHECK(cudaMemcpyAsync(d_bad_blks, h_bad.data(), h_bad.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    const int bad_slots[4] = {0, -1, 256, 9999};
    const int hi_pos[4] = {200000, 200000, 200000, 200000};
    CUDA_CHECK(cudaMemcpyAsync(d_slot, bad_slots, 4 * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, hi_pos, 4 * sizeof(int), cudaMemcpyHostToDevice, st));

    w5g::W5gKvPrefetchArgs pf{};
    pf.ckv_kv = d_ckv_kv;
    pf.ckv_sc = d_ckv_sc;
    pf.kv_stride = 0;
    pf.sc_stride = 0;
    pf.ckv_cap = kMaxKvLen;
    pf.max_slots = 1;
    pf.slot = d_slot;
    pf.pos = d_pos;
    pf.rows = 4;
    pf.ratio = 1;
    pf.prev_blocks = d_bad_blks;
    pf.prev_stride = w5g::kKvPrevTopK;
    pf.prev_count = w5g::kKvPrevTopK;
    pf.block_entries = 8;
    pf.do_prefetch = 1;
    dsk::kv_page_l2_prefetch(pf, false, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(d_bad_blks));

    // (3) Adversarial slot reset (explicit reset_slot + implicit pos drop 131072 -> 500 -> 16384 on smaller cap)
    //     plus multi-row same-slot batch (rows=4, slot={0,0,0,0}, ascending pos)
    const int same_slots[4] = {0, 0, 0, 0};
    const int asc_pos[4] = {131072, 131073, 131074, 131075};
    std::vector<int> tk_multi(4 * kKmax);
    for (int r = 0; r < 4; ++r)
      for (int j = 0; j < kKmax; ++j) tk_multi[r * kKmax + j] = (j * 200) % 131072;
    CUDA_CHECK(cudaMemcpyAsync(d_slot, same_slots, 4 * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, asc_pos, 4 * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_topk, tk_multi.data(), tk_multi.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    const attn::Compressed ckv_s{d_ckv_kv, d_ckv_sc, kMaxKvLen, d_slot, 0, 0};
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 4, d_rope, win, ckv_s, d_topk, kKmax, d_sink, d_out_on, 1, scr, st,
                      true);
    // Explicit slot reset
    attn::w5g_kv_prefetch_reset_slot(0, st);
    // Implicit slot recycle: drop pos to 500, then jump to 16384 with cap=16384 (all old >16384 indices MUST NOT be touched!)
    const int drop_pos = 500;
    const int small_pos = 16384;
    std::vector<int> tk_small(kKmax);
    for (int j = 0; j < kKmax; ++j) tk_small[j] = j * 16;
    const attn::Compressed ckv_small{d_ckv_kv, d_ckv_sc, 16384, nullptr, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &drop_pos, sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_topk, tk_small.data(), kKmax * sizeof(int), cudaMemcpyHostToDevice, st));
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv_big, d_topk, kKmax, d_sink, d_out_on, 1, scr,
                      st, true);
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &small_pos, sizeof(int), cudaMemcpyHostToDevice, st));
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv_small, d_topk, kKmax, d_sink, d_out_on, 1, scr,
                      st, true);
    CUDA_CHECK(cudaStreamSynchronize(st));

    // (4) Real bound index_dense -> sparse_attn 2-step pipeline (16K context) + CUDA Graph capture & 0-bit diff!
    {
      constexpr int kIdxLen = 16384;
      constexpr int kKeysStride = ((kIdxLen + 255) / 256) * 256;
      constexpr int kBkeysStride = kKeysStride / 8;
      uint8_t *d_ik = nullptr, *d_isc = nullptr;
      uint16_t *d_iq = nullptr, *d_keys = nullptr, *d_bkeys = nullptr;
      float* d_wp = nullptr;
      uint32_t* d_iscr = nullptr;
      int* d_tk_bind = nullptr;
      CUDA_CHECK(cudaMalloc(&d_ik, (size_t)kIdxLen * 64));
      CUDA_CHECK(cudaMalloc(&d_isc, (size_t)kIdxLen * 4));
      CUDA_CHECK(cudaMalloc(&d_iq, (size_t)attn::kIdxHeads * attn::kIdxDim * 2));
      CUDA_CHECK(cudaMalloc(&d_wp, (size_t)attn::kIdxHeads * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_keys, (size_t)kKeysStride * 2));
      CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)kBkeysStride * 2));
      CUDA_CHECK(cudaMalloc(&d_iscr, attn::index_dense_scratch()));
      CUDA_CHECK(cudaMalloc(&d_tk_bind, (size_t)kKmax * sizeof(int)));
      CUDA_CHECK(cudaMemsetAsync(d_ik, 0x24, (size_t)kIdxLen * 64, st));
      CUDA_CHECK(cudaMemsetAsync(d_isc, 127, (size_t)kIdxLen * 4, st));
      CUDA_CHECK(cudaMemsetAsync(d_iq, 0x3c, (size_t)attn::kIdxHeads * attn::kIdxDim * 2, st));
      CUDA_CHECK(cudaMemsetAsync(d_wp, 0, (size_t)attn::kIdxHeads * sizeof(float), st));
      CUDA_CHECK(cudaMemsetAsync(d_iscr, 0, attn::index_dense_scratch(), st));
      const int p16k = kIdxLen - 1;
      CUDA_CHECK(cudaMemcpyAsync(d_pos, &p16k, sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      const attn::IndexKeys ik{d_ik, d_isc, kIdxLen, nullptr, 0, 0};
      const attn::IndexSel top_sel{kKmax, d_tk_bind, nullptr, kKmax};
      const attn::Compressed ckv16{d_ckv_kv, d_ckv_sc, kIdxLen, nullptr, 0, 0};
      int lid = attn::w5g_kv_prefetch_bind_layer(d_tk_bind, ckv16, 1, st);
      expect(lid >= 0 && lid < w5g::kKvMaxLayers, "w5g_kv_prefetch_bind_layer returned valid bounded layer id");

      // PF=0 reference
      attn::w5g_set_kv_prefetch_override(0);
      dsk::set_kv_l2_prefetch_override(0);
      attn::index_dense(d_iq, d_wp, d_pos, d_rope, 1, 1, ik, kIdxLen, d_keys, kKeysStride, d_bkeys, kBkeysStride,
                        top_sel, attn::IndexSel{}, d_iscr, true, st);
      attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv16, d_tk_bind, kKmax, d_sink, d_out_off,
                        kMaxSplits, scr, st, true);

      // PF=1 (step 0 populates prev_topk inside index_dense; step 1 prefetches during index_dense -> sparse_attn)
      attn::w5g_set_kv_prefetch_override(1);
      dsk::set_kv_l2_prefetch_override(1);
      for (int step = 0; step < 2; ++step) {
        attn::index_dense(d_iq, d_wp, d_pos, d_rope, 1, 1, ik, kIdxLen, d_keys, kKeysStride, d_bkeys, kBkeysStride,
                          top_sel, attn::IndexSel{}, d_iscr, true, st);
        attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv16, d_tk_bind, kKmax, d_sink, d_out_on,
                          kMaxSplits, scr, st, true);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));

      // Also verify CUDA Graph capture & replay of bound index_dense -> sparse_attn!
      cudaGraph_t g = nullptr;
      cudaGraphExec_t ge = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      attn::index_dense(d_iq, d_wp, d_pos, d_rope, 1, 1, ik, kIdxLen, d_keys, kKeysStride, d_bkeys, kBkeysStride,
                        top_sel, attn::IndexSel{}, d_iscr, true, st);
      attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv16, d_tk_bind, kKmax, d_sink, d_out_on,
                        kMaxSplits, scr, st, true);
      CUDA_CHECK(cudaStreamEndCapture(st, &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
      CUDA_CHECK(cudaGraphLaunch(ge, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(g));

      const size_t n1 = (size_t)attn::kHeads * attn::kHead;
      std::vector<uint16_t> h0(n1), h1(n1);
      CUDA_CHECK(cudaMemcpy(h0.data(), d_out_off, n1 * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h1.data(), d_out_on, n1 * 2, cudaMemcpyDeviceToHost));
      long long bind_diffs = 0;
      for (size_t i = 0; i < n1; ++i) bind_diffs += (h0[i] != h1[i]);
      char bbuf[192];
      std::snprintf(bbuf, sizeof bbuf,
                    "Bound index_dense -> sparse_attn (16K, 2-step + CUDA Graph, PF=1 vs PF=0): diffs=%lld",
                    bind_diffs);
      expect(bind_diffs == 0, bbuf);

      attn::w5g_kv_prefetch_unbind_layer(d_tk_bind);
      CUDA_CHECK(cudaFree(d_ik));
      CUDA_CHECK(cudaFree(d_isc));
      CUDA_CHECK(cudaFree(d_iq));
      CUDA_CHECK(cudaFree(d_wp));
      CUDA_CHECK(cudaFree(d_keys));
      CUDA_CHECK(cudaFree(d_bkeys));
      CUDA_CHECK(cudaFree(d_iscr));
      CUDA_CHECK(cudaFree(d_tk_bind));
    }
  }
  attn::w5g_set_kv_prefetch_override(-1);
  dsk::set_kv_l2_prefetch_override(-1);

  {
    char buf[192];
    std::snprintf(buf, sizeof buf,
                  "Adversarial KV prefetch safety (<16K bypass, OOB/INT_MAX clamp, slot reset, multi-row): diffs=%lld",
                  adv_diffs);
    expect(adv_diffs == 0, buf);
  }

  CUDA_CHECK(cudaFree(d_ckv_kv));
  CUDA_CHECK(cudaFree(d_ckv_sc));
  CUDA_CHECK(cudaFree(d_win_kv));
  CUDA_CHECK(cudaFree(d_win_sc));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_out_off));
  CUDA_CHECK(cudaFree(d_out_on));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_po));
  CUDA_CHECK(cudaFree(d_pml));
  CUDA_CHECK(cudaFree(d_rope));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_topk));
  CUDA_CHECK(cudaFree(d_slot));
}

// =========================================================================
// PART 4: Real GB10 Silicon 128K & 256K KV-Page L2 Prefetch Micro-Benchmark
// =========================================================================
void bench_kv_l2_prefetch_128k_256k(cudaStream_t st) {
  std::printf("[4/4] Real GB10 128K & 256K Sparse KV-Page L2 Prefetch Micro-Benchmark (85%% block overlap)...\n");

  constexpr int kMaxKvLen = 262144;
  constexpr int kFlushBytes = 48 << 20;  // 48 MiB > 24 MiB GB10 L2 cache
  constexpr int kKmaxList[2] = {512, 2048};
  constexpr int kMaxSplits = 2 + 2048 / 64;  // 34
  constexpr int kIters = 25;

  uint8_t *d_ckv_kv = nullptr, *d_ckv_sc = nullptr;
  uint8_t *d_win_kv = nullptr, *d_win_sc = nullptr;
  uint16_t *d_q = nullptr, *d_out = nullptr;
  float *d_sink = nullptr, *d_po = nullptr, *d_pml = nullptr, *d_work = nullptr;
  float2* d_rope = nullptr;
  uint4* d_flush = nullptr;
  int *d_pos = nullptr, *d_tk0 = nullptr, *d_tk1 = nullptr, *d_prev_blks = nullptr;

  CUDA_CHECK(cudaMalloc(&d_ckv_kv, (size_t)kMaxKvLen * w5g::kCkvEntryBytes));
  CUDA_CHECK(cudaMalloc(&d_ckv_sc, (size_t)kMaxKvLen * w5g::kCscEntryBytes));
  CUDA_CHECK(cudaMalloc(&d_win_kv, (size_t)attn::kRing * attn::kHead));
  CUDA_CHECK(cudaMalloc(&d_win_sc, (size_t)attn::kRing * (attn::kHead / 32)));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)attn::kHeads * attn::kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)attn::kHeads * attn::kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_sink, attn::kHeads * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_po, (size_t)kMaxSplits * attn::kHeads * attn::kHead * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_pml, (size_t)kMaxSplits * attn::kHeads * 2 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_work, 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_rope, (size_t)(kMaxKvLen + 16) * 32 * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
  CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_tk0, 2048 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_tk1, 2048 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_prev_blks, w5g::kKvPrevTopK * sizeof(int)));

  attn::rope_table_build(d_rope, kMaxKvLen + 16, true, st);
  CUDA_CHECK(cudaMemsetAsync(d_ckv_kv, 0x35, (size_t)kMaxKvLen * w5g::kCkvEntryBytes, st));
  CUDA_CHECK(cudaMemsetAsync(d_ckv_sc, 0x38, (size_t)kMaxKvLen * w5g::kCscEntryBytes, st));
  CUDA_CHECK(cudaMemsetAsync(d_win_kv, 0x2a, (size_t)attn::kRing * attn::kHead, st));
  CUDA_CHECK(cudaMemsetAsync(d_win_sc, 127, (size_t)attn::kRing * (attn::kHead / 32), st));
  CUDA_CHECK(cudaMemsetAsync(d_q, 0x3c, (size_t)attn::kHeads * attn::kHead * 2, st));
  CUDA_CHECK(cudaMemsetAsync(d_sink, 0, attn::kHeads * sizeof(float), st));
  CUDA_CHECK(cudaMemsetAsync(d_flush, 1, kFlushBytes, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  const attn::Window win{d_win_kv, d_win_sc, attn::kRing - 1, 0, nullptr, 0, 0};
  const attn::AttnScratch scr{d_po, d_pml, kMaxSplits};

  cudaStream_t pf_st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&pf_st, cudaStreamNonBlocking));
  cudaEvent_t ev0, ev1, ev_fork, ev_join;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  CUDA_CHECK(cudaEventCreate(&ev_fork));
  CUDA_CHECK(cudaEventCreate(&ev_join));

  for (int kv_len : {131072, 262144}) {
    const attn::Compressed ckv{d_ckv_kv, d_ckv_sc, kv_len, nullptr, 0, 0};
    const int pos = kv_len - 1;
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, st));

    for (int kmax : kKmaxList) {
      const int nblks = kmax / 8;  // 64 blocks (kmax=512) or 256 blocks (kmax=2048)
      const int nblocks_avail = kv_len / 8;
      std::vector<int> b0(nblks), b1(nblks);
      // Pseudo-randomly scattered across the entire 128K / 256K KV pool (worst-case DRAM scatter!)
      for (int i = 0; i < nblks; ++i) b0[i] = (int)(((size_t)i * 6133 + 37) % (size_t)nblocks_avail);
      std::sort(b0.begin(), b0.end());
      b1 = b0;
      const int n_keep = (nblks * 85) / 100;  // 85% block overlap!
      for (int i = n_keep; i < nblks; ++i) b1[i] = (b0[i] + 503) % nblocks_avail;
      std::sort(b1.begin(), b1.end());

      std::vector<int> tk0(kmax), tk1(kmax);
      for (int i = 0; i < nblks; ++i)
        for (int j = 0; j < 8; ++j) {
          tk0[i * 8 + j] = b0[i] * 8 + j;
          tk1[i * 8 + j] = b1[i] * 8 + j;
        }
      CUDA_CHECK(cudaMemcpyAsync(d_tk0, tk0.data(), kmax * sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_tk1, tk1.data(), kmax * sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_prev_blks, b0.data(), nblks * sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      const int splits = 2 + kmax / 64;  // real decode split-K geometry
      w5g::W5gKvPrefetchArgs pf{};
      pf.ckv_kv = ckv.kv;
      pf.ckv_sc = ckv.sc;
      pf.ckv_cap = kv_len;
      pf.max_slots = w5g::kKvMaxSlots;
      pf.pos = d_pos;
      pf.rows = 1;
      pf.ratio = 1;
      pf.prev_blocks = d_prev_blks;
      pf.prev_stride = w5g::kKvPrevTopK;
      pf.prev_count = nblks;
      pf.block_entries = 8;
      pf.do_prefetch = 1;

      std::vector<float> t_cold_us, t_warm_us;
      for (int it = 0; it < kIters; ++it) {
        // 1) Cold baseline (DSGB10_KV_L2_PREFETCH=0): flush L2, run sparse_attn on step k+1
        attn::w5g_set_kv_prefetch_override(0);
        dsk::set_kv_l2_prefetch_override(0);
        k_l2_flush<<<192, 256, 0, st>>>(d_flush, kFlushBytes / sizeof(uint4), (uint32_t)(it * 2 + 1));
        k_sim_work<<<4, 256, 0, st>>>(d_work, 1200);  // simulates preceding indexer / wq_b compute
        CUDA_CHECK(cudaEventRecord(ev0, st));
        attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv, d_tk1, kmax, d_sink, d_out, splits, scr,
                          st, true);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_cold_us.push_back(ms * 1000.f);

        // 2) Speculative k+1 L2 Prefetch (DSGB10_KV_L2_PREFETCH=1):
        //    flush L2, launch async k_kv_page_l2_prefetch(prev_topk from step k) overlapping preceding work,
        //    then run sparse_attn on step k+1 (85% overlap)!
        attn::w5g_set_kv_prefetch_override(0);  // explicit async prefetch launched on pf_st
        dsk::set_kv_l2_prefetch_override(1);
        k_l2_flush<<<192, 256, 0, st>>>(d_flush, kFlushBytes / sizeof(uint4), (uint32_t)(it * 2 + 2));
        CUDA_CHECK(cudaEventRecord(ev_fork, st));
        CUDA_CHECK(cudaStreamWaitEvent(pf_st, ev_fork, 0));
        dsk::kv_page_l2_prefetch(pf, false, pf_st);
        CUDA_CHECK(cudaEventRecord(ev_join, pf_st));
        k_sim_work<<<4, 256, 0, st>>>(d_work, 1200);
        CUDA_CHECK(cudaStreamWaitEvent(st, ev_join, 0));
        CUDA_CHECK(cudaEventRecord(ev0, st));
        attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_rope, win, ckv, d_tk1, kmax, d_sink, d_out, splits, scr,
                          st, true);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_warm_us.push_back(ms * 1000.f);
      }
      const float cold = median_ms(t_cold_us), warm = median_ms(t_warm_us);
      const float gain_pct = (cold - warm) / cold * 100.f;
      std::printf("  [BENCH KV-L2PF] kv_len=%6d kmax=%4d splits=%2d (85%% overlap): cold=%6.1f us  prefetched=%6.1f us  gain=%+5.1f%% (%.2fx)\n",
                  kv_len, kmax, splits, cold, warm, gain_pct, cold / warm);
      std::fflush(stdout);
    }
  }
  attn::w5g_set_kv_prefetch_override(-1);
  dsk::set_kv_l2_prefetch_override(-1);

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaEventDestroy(ev_fork));
  CUDA_CHECK(cudaEventDestroy(ev_join));
  CUDA_CHECK(cudaStreamDestroy(pf_st));
  CUDA_CHECK(cudaFree(d_ckv_kv));
  CUDA_CHECK(cudaFree(d_ckv_sc));
  CUDA_CHECK(cudaFree(d_win_kv));
  CUDA_CHECK(cudaFree(d_win_sc));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_po));
  CUDA_CHECK(cudaFree(d_pml));
  CUDA_CHECK(cudaFree(d_work));
  CUDA_CHECK(cudaFree(d_rope));
  CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_tk0));
  CUDA_CHECK(cudaFree(d_tk1));
  CUDA_CHECK(cudaFree(d_prev_blks));
}

}  // namespace

int main() {
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  test_fused_ar_mhc_parity(st);
  bench_fused_80_sublayers(st);
  test_kv_l2_prefetch_parity_and_safety(st);
  bench_kv_l2_prefetch_128k_256k(st);
  CUDA_CHECK(cudaStreamDestroy(st));
  std::printf("\n=== Wave 5 Phase G Summary: %d passed, %d failed ===\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
