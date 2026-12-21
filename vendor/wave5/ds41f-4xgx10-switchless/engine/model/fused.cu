// Collectives fused with the work around them (ops.h), from the ring_dev.cuh halves: each kernel
// copies this rank's contribution, posts it, lets the next kernel launch (PDL: the following GEMV
// loads its first weights while the contributions travel), waits, and consumes the four
// contributions in place, in rank order, exactly as the standalone collective plus the kernels it
// replaces would.
#include <algorithm>
#include <cstdlib>
#include <type_traits>

#include "attn/launch.h"
#include "attn/mhc_dev.cuh"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/w5b_fidelity.cuh"
#include "kernels/w5g_fused_ring.cuh"
#include "model/ops.h"

namespace model::ops {
namespace {

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// Before next_seq: the kernel before this one (and so every earlier collective) has finished.
__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// allreduce_hc's grid: block b takes columns [128 b, 128 b + 128) of every row, in items of 16 bytes of
// each contribution (8 columns of bf16 partial sums, 4 of fp32), one item per thread from warp 1 on. So
// the epilogue's 40 KB per row of hc_post and collapse is spread over 40 SMs (a kernel that waits may
// have at most 48 blocks), and a warp reads contiguous host memory (fp32 items of 8 columns, two loads
// 16 bytes apart, ran 2-4x slower). With the mixes riding along, warp w < R of block 0 works them out
// for row w before the other blocks are let go (wait_all's hook): 40 blocks reading the same few lines
// of host memory instead queue up for them (~11 µs at one row).
// The block holds the rows (an item per thread), so the kernels whose block size depends on the rows come in
// two instances by the row budget RB (ops.h row_budget): kLowRows, the kernels and launches of before B4, for
// steps of at most 8 rows; kDecodeRows for 9..16. wide64: 17..kMaxRows rows take k_allreduce_hc_wide (1024
// threads, items in a loop): each item's arithmetic is the same, so every output has the same bits.
constexpr int kArGrid = 40;
constexpr int kArCols = kDim / kArGrid;  // 128
// (kMixStride, ops.h: floats per row of the mix partials, after the partial sums)
constexpr int kMaxChunks = kDim / 512;   // attn::hc_project chunks of one copy
static_assert(kDim % kArGrid == 0, "allreduce_hc columns");
template <bool kF32, int RB>
struct ArShape {
  static constexpr int kCols = kF32 ? 4 : 8;      // columns per item
  static constexpr int kItems = kArCols / kCols;  // per row and block
  // >= 8 warps (up to kLowRows rows: as before B4); past them a warp per row and one more, for the mixes' hook
  static constexpr int kMin = RB <= kLowRows ? 256 : 32 * (RB + 1);
  static constexpr int kThreads = 32 + RB * kItems < kMin ? kMin : 32 + RB * kItems;
};
template <int N>
using BfVec = std::conditional_t<N == 8, uint4, uint2>;  // N bf16 values

template <bool kLdCg>
__device__ __forceinline__ void hc_post_pre_u2(uint2 sv2, int r, int d0, const uint16_t* __restrict__ res,
                                            const float* __restrict__ post, const float* __restrict__ comb,
                                            const float* __restrict__ pre, uint16_t* __restrict__ stream,
                                            uint16_t* __restrict__ yraw) {
  const uint2 x0v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)0 * kDim + d0);
  const uint2 x1v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)1 * kDim + d0);
  const uint2 x2v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)2 * kDim + d0);
  const uint2 x3v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)3 * kDim + d0);
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  uint16_t* so = stream + (size_t)r * kHcDim;
  const float* cb_r = comb + r * kHc * kHc;
  const float v0 = bf2f((uint16_t)(sv2.x & 0xffffu));
  const float v1 = bf2f((uint16_t)(sv2.x >> 16));
  const float v2 = bf2f((uint16_t)(sv2.y & 0xffffu));
  const float v3 = bf2f((uint16_t)(sv2.y >> 16));
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = kLdCg ? __ldcg(post + r * kHc + c) : post[r * kHc + c];
    const float c0 = kLdCg ? __ldcg(cb_r + c) : cb_r[c];
    const float c1 = kLdCg ? __ldcg(cb_r + 4 + c) : cb_r[4 + c];
    const float c2 = kLdCg ? __ldcg(cb_r + 8 + c) : cb_r[8 + c];
    const float c3 = kLdCg ? __ldcg(cb_r + 12 + c) : cb_r[12 + c];
    const float prc = yraw ? (kLdCg ? __ldcg(pre + r * kHc + c) : pre[r * kHc + c]) : 0.f;
    auto one = [&](uint16_t u0, uint16_t u1, uint16_t u2, uint16_t u3, float vm) -> uint16_t {
      float a = __fadd_rn(__fmul_rn(c0, bf2f(u0)), __fmul_rn(c1, bf2f(u1)));
      a = __fadd_rn(a, __fmul_rn(c2, bf2f(u2)));
      a = __fadd_rn(a, __fmul_rn(c3, bf2f(u3)));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), a));
    };
    const uint16_t y0 = one((uint16_t)x0v.x, (uint16_t)x1v.x, (uint16_t)x2v.x, (uint16_t)x3v.x, v0);
    const uint16_t y1 = one((uint16_t)(x0v.x >> 16), (uint16_t)(x1v.x >> 16), (uint16_t)(x2v.x >> 16), (uint16_t)(x3v.x >> 16), v1);
    const uint16_t y2 = one((uint16_t)x0v.y, (uint16_t)x1v.y, (uint16_t)x2v.y, (uint16_t)x3v.y, v2);
    const uint16_t y3 = one((uint16_t)(x0v.y >> 16), (uint16_t)(x1v.y >> 16), (uint16_t)(x2v.y >> 16), (uint16_t)(x3v.y >> 16), v3);
    *reinterpret_cast<uint2*>(so + (size_t)c * kDim + d0) =
        make_uint2((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16));
    if (yraw) {
      const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
      const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
      acc0 = (c == 0) ? t0 : __fadd_rn(acc0, t0);
      acc1 = (c == 0) ? t1 : __fadd_rn(acc1, t1);
      acc2 = (c == 0) ? t2 : __fadd_rn(acc2, t2);
      acc3 = (c == 0) ? t3 : __fadd_rn(acc3, t3);
    }
  }
  if (yraw) {
    *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + d0) =
        make_uint2((uint32_t)f2bf(acc0) | ((uint32_t)f2bf(acc1) << 16),
                   (uint32_t)f2bf(acc2) | ((uint32_t)f2bf(acc3) << 16));
  }
}

template <int N>
__device__ __forceinline__ BfVec<N> pack_bf16(const float* f) {
  BfVec<N> o;
  uint32_t* w = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < N / 2; ++j) w[j] = (uint32_t)f2bf(f[2 * j]) | ((uint32_t)f2bf(f[2 * j + 1]) << 16);
  return o;
}

// The sum of this rank's nchunks hc_project chunks [nchunks][R][25] of row r, value v < 25, in chunk order.
__device__ __forceinline__ float chunk_sum(const float* chunks, int nchunks, int R, int r, int v) {
  float pc[kMaxChunks], m = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) pc[c] = c < nchunks ? chunks[((size_t)c * R + r) * 25 + v] : 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c)
    if (c < nchunks) m = __fadd_rn(m, pc[c]);
  return m;
}

// kMixes: chunks [nchunks][R][25] (this rank's hc_project of its copy) are summed in chunk order and sent
// along; pre, post and comb are outputs. Otherwise they are inputs.
template <bool kF32, bool kMixes, int RB>
__global__ void __launch_bounds__((ArShape<kF32, RB>::kThreads))
    k_allreduce_hc(comm::DevChannel ch, const uint8_t* part, int R, const float* chunks, int nchunks,
                   const float* scale, const float* base, const uint16_t* res, float* pre, float* post, float* comb,
                   uint16_t* stream, uint16_t* yraw, uint16_t* sub) {
  constexpr int N = ArShape<kF32, RB>::kCols, kItems = ArShape<kF32, RB>::kItems, ES = kF32 ? 4 : 2;
  using Vec = BfVec<N>;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, i = t - 32;
  const bool item = i >= 0 && i < R * kItems;
  const int r = item ? i / kItems : 0, d0 = blockIdx.x * kArCols + (item ? i % kItems : 0) * N;
  float sc = 0.f, bs = 0.f;  // weights, read before the PDL wait
  if (kMixes && blockIdx.x == 0 && warp < R) {
    sc = attn::hc_lane_scale(scale, lane);
    bs = attn::hc_lane_base(base, lane);
  }
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  const size_t off = ((size_t)r * kDim + d0) * ES;  // the item's 16 bytes of each contribution
  if (item) *reinterpret_cast<uint4*>(sb + off) = *reinterpret_cast<const uint4*>(part + off);
  const size_t moff = (size_t)R * kDim * ES;    // mix partials [R][kMixStride]
  if (kMixes && blockIdx.x < R && t < 25)  // row b's 25 partials over this rank's copy
    reinterpret_cast<float*>(sb + moff)[blockIdx.x * kMixStride + t] = chunk_sum(chunks, nchunks, R, blockIdx.x, t);
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();
  // the stream's four copies at this item (and the mixes, when they are inputs) while the contributions travel
  Vec xin[kHc];
  float po[kHc], pr[kHc], cb[kHc * kHc];
  if (item) {
#pragma unroll
    for (int c = 0; c < kHc; ++c) xin[c] = *reinterpret_cast<const Vec*>(res + (size_t)r * kHcDim + (size_t)c * kDim + d0);
    if (!kMixes) {
#pragma unroll
      for (int j = 0; j < kHc; ++j) po[j] = post[r * kHc + j], pr[j] = yraw ? pre[r * kHc + j] : 0.f;
#pragma unroll
      for (int j = 0; j < kHc * kHc; ++j) cb[j] = comb[r * kHc * kHc + j];
    }
  }
  if constexpr (kMixes) {
    // block 0, warp w < R: row w's partials, the four ranks' added in rank order, and attn::hc_finish's
    // arithmetic into pre, post and comb, which the other blocks read once their wait_all returns
    comm::wait_all(ch, s, [&] {
      if (warp >= R) return;
      float mv = 0.f;
      if (lane < 25) {
        const size_t o = moff + ((size_t)warp * kMixStride + lane) * 4;
        mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
        for (int k = 1; k < kRanks; ++k)
          mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
      }
      const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
      if (lane < kHc) pre[warp * kHc + lane] = m;
      else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
      else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
    });
    if (item) {
#pragma unroll
      for (int j = 0; j < kHc; ++j) po[j] = __ldcg(post + r * kHc + j), pr[j] = __ldcg(pre + r * kHc + j);
#pragma unroll
      for (int j = 0; j < kHc * kHc; ++j) cb[j] = __ldcg(comb + r * kHc * kHc + j);
    }
  } else {
    comm::wait_all(ch, s);
  }
  float v[N];  // the reduced sublayer output, rounded to bf16 as the standalone all-reduce (+ f32_to_bf16)
  if (item) {
    if constexpr (kF32) {
      const float4 a = comm::sum4_f32(ch, s, off);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
      comm::sum8_bf16(ch, s, off, v);
    }
  }
  comm::finish_grid(ch, s);  // thread 0 has no item
  if (!item) return;
#pragma unroll
  for (int j = 0; j < N; ++j) v[j] = bf2f(f2bf(v[j]));
  if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = pack_bf16<N>(v);
  // hc_post (attn::hc_post's arithmetic): y[i] = bf16(post[i] v + (((c0i x0 + c1i x1) + c2i x2) + c3i x3))
  float y[kHc][N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float x[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) x[c] = bf2f(reinterpret_cast<const uint16_t*>(&xin[c])[j]);
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
      float a = __fadd_rn(__fmul_rn(cb[c], x[0]), __fmul_rn(cb[4 + c], x[1]));
      a = __fadd_rn(a, __fmul_rn(cb[8 + c], x[2]));
      a = __fadd_rn(a, __fmul_rn(cb[12 + c], x[3]));
      y[c][j] = bf2f(f2bf(__fadd_rn(__fmul_rn(po[c], v[j]), a)));
    }
  }
  uint16_t* so = stream + (size_t)r * kHcDim;
#pragma unroll
  for (int c = 0; c < kHc; ++c) *reinterpret_cast<Vec*>(so + (size_t)c * kDim + d0) = pack_bf16<N>(y[c]);
  if (!yraw) return;
  // the next sublayer's collapse (attn::hc_pre without the norm): bf16(((p0 y0 + p1 y1) + p2 y2) + p3 y3)
  float a[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float q = __fadd_rn(__fmul_rn(pr[0], y[0][j]), __fmul_rn(pr[1], y[1][j]));
    q = __fadd_rn(q, __fmul_rn(pr[2], y[2][j]));
    a[j] = __fadd_rn(q, __fmul_rn(pr[3], y[3][j]));
  }
  *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(a);
}

// The attention projections' all-gather, unpacked on the way out (ops::unpack_attn's layout).
// grid kRanks blocks (block k unpacks rank k's contribution). With chunks, the attention's mix partials
// ride along: their sums [R][kMixStride] follow the pack, and block k copies rank k's to mix[k].
__global__ void __launch_bounds__(256) k_allgather_attn(comm::DevChannel ch, const uint8_t* pack, int R, int ncomp,
                                                        uint32_t per_rank, bf16* qa, bf16* kv, float* ckv, float* csc,
                                                        const float* chunks, int nchunks, float* mix) {
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < per_rank / 16; i += gridDim.x * blockDim.x)
    reinterpret_cast<uint4*>(sb)[i] = reinterpret_cast<const uint4*>(pack)[i];
  // mix value gi % kMixStride of row gi / kMixStride (wide64: a loop past the grid's 1024 threads)
  for (int gi = blockIdx.x * blockDim.x + threadIdx.x; chunks && gi < R * kMixStride; gi += gridDim.x * blockDim.x) {
    const int v = gi % kMixStride;
    reinterpret_cast<float*>(sb + per_rank)[gi] = v < 25 ? chunk_sum(chunks, nchunks, R, gi / kMixStride, v) : 0.f;
  }
  comm::post_grid(ch, s, per_rank + (chunks ? (uint32_t)R * kMixStride * 4 : 0));
  comm::wait_all(ch, s);
  launch_dependents();
  const int k = blockIdx.x;
  const uint8_t* b = comm::src(ch, s, k);
  constexpr int cq = kQaPart / 8, ck = kKvPart / 8, cc = kCompPart / 4;  // 16-byte chunks per row
  const int per_row = cq + ck + ncomp * cc;
  for (int i = threadIdx.x; i < R * per_row; i += blockDim.x) {
    const int p = i / per_row;
    int j = i % per_row;
    const uint8_t* from;
    uint8_t* to;
    if (j < cq) {
      from = b + ((size_t)p * kQaPart + 8 * j) * 2;
      to = reinterpret_cast<uint8_t*>(qa + (size_t)p * kQLora + kQaPart * k + 8 * j);
    } else if ((j -= cq) < ck) {
      from = b + (size_t)R * kQaPart * 2 + ((size_t)p * kKvPart + 8 * j) * 2;
      to = reinterpret_cast<uint8_t*>(kv + (size_t)p * kHead + kKvPart * k + 8 * j);
    } else {
      j -= ck;
      const int which = j / cc;  // 0: ckv, 1: csc
      j %= cc;
      from = b + (size_t)R * (kQaPart + kKvPart) * 2 + (size_t)which * R * kCompPart * 4 + ((size_t)p * kCompPart + 4 * j) * 4;
      to = reinterpret_cast<uint8_t*>((which ? csc : ckv) + (size_t)p * kHead + kCompPart * k + 4 * j);
    }
    *reinterpret_cast<uint4*>(to) = comm::ld_cv16(from);
  }
  if (chunks)
    for (int i = threadIdx.x; i < R * kMixStride / 4; i += blockDim.x)
      reinterpret_cast<uint4*>(mix + (size_t)k * R * kMixStride)[i] = comm::ld_cv16(b + per_rank + 16 * i);
  comm::finish_grid(ch, s);
}

// A sublayer's mixes as a collective of their own, for a side stream: this rank's chunk sums [R][kMixStride]
// go out, and warp w < R adds row w's four in rank order and runs attn::hc_finish's arithmetic (as
// allreduce_hc_mix's hook does). One block of a warp per row of the budget RB (kLowRows: the 256 threads of
// before B4). Launched without PDL behind an event, after the kernel that finished the previous collective,
// so next_seq is this one's.
// wide64: RB = kMaxRows runs 32 warps, each over rows warp, warp + 32 (the same per-row arithmetic).
template <int RB>
__global__ void __launch_bounds__(32 * (RB < 32 ? RB : 32)) k_mix_allreduce(comm::DevChannel ch, const float* chunks,
                                                                           int nchunks, int R, const float* scale,
                                                                           const float* base, float* pre, float* post,
                                                                           float* comb) {
  const int t = threadIdx.x, lane = t & 31;
  constexpr int kNT = 32 * (RB < 32 ? RB : 32);
  constexpr int kWPB = kNT / 32;
  const int w0 = blockIdx.x * kWPB + (t >> 5);
  float sc = 0.f, bs = 0.f;
  if (w0 < R) sc = attn::hc_lane_scale(scale, lane), bs = attn::hc_lane_base(base, lane);
  const uint64_t s = comm::next_seq(ch);
  const int gstride = gridDim.x * kNT;
  for (int i = blockIdx.x * kNT + t; i < R * kMixStride; i += gstride) {
    const int v = i % kMixStride;
    reinterpret_cast<float*>(comm::send_buf(ch, s))[i] = v < 25 ? chunk_sum(chunks, nchunks, R, i / kMixStride, v) : 0.f;
  }
  comm::post_grid(ch, s, (uint32_t)R * kMixStride * 4);
  comm::wait_all(ch, s);
  for (int warp = w0; warp < R; warp += gridDim.x * kWPB) {
    float mv = 0.f;
    if (lane < 25) {
      const size_t o = ((size_t)warp * kMixStride + lane) * 4;
      mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
      for (int k = 1; k < kRanks; ++k) mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
    }
    const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
    if (lane < kHc) pre[warp * kHc + lane] = m;
    else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
    else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
  }
  comm::finish_grid(ch, s);
}

// The mixes from the four ranks' partial sums mix [kRanks][R][kMixStride], added in rank order (warp w:
// row w), with attn::hc_finish's arithmetic: allreduce_hc_mix's hook, as a kernel of its own. One block of a
// warp per row (R <= kMaxRows).
__global__ void __launch_bounds__(32 * kDecodeRows) k_mix_ranks(const float* mix, int R, const float* scale,
                                                                const float* base, float* pre, float* post, float* comb) {
  const int lane = threadIdx.x & 31;
  const float sc = attn::hc_lane_scale(scale, lane), bs = attn::hc_lane_base(base, lane);
  const int w0 = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  for (int warp = w0; warp < R; warp += gridDim.x * (blockDim.x >> 5)) {  // Wave 1F: multi-block across SMs
  float mv = 0.f;
  if (lane < 25) {
    mv = mix[warp * kMixStride + lane];
#pragma unroll
    for (int k = 1; k < kRanks; ++k) mv = __fadd_rn(mv, mix[((size_t)k * R + warp) * kMixStride + lane]);
  }
  const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
  if (lane < kHc) pre[warp * kHc + lane] = m;
  else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
  else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
  }
}

// wide64: k_allreduce_hc for 17..kMaxRows rows. The same per-item arithmetic as k_allreduce_hc (so the same bits),
// the items in a loop over 1023 threads (warp 0 keeps no item, as there), the mixes' hook a loop over the rows.
constexpr int kWideThreads = 1024;
template <bool kF32, bool kMixes>
__global__ void __launch_bounds__(kWideThreads)
    k_allreduce_hc_wide(comm::DevChannel ch, const uint8_t* part, int R, const float* chunks, int nchunks,
                        const float* scale, const float* base, const uint16_t* res, float* pre, float* post, float* comb,
                        uint16_t* stream, uint16_t* yraw, uint16_t* sub) {
  constexpr int N = kF32 ? 4 : 8, kItems = kArCols / N, ES = kF32 ? 4 : 2;
  using Vec = BfVec<N>;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  constexpr int kNW = kWideThreads / 32;
  float sc = 0.f, bs = 0.f;
  if (kMixes && blockIdx.x == 0) {
    sc = attn::hc_lane_scale(scale, lane);
    bs = attn::hc_lane_base(base, lane);
  }
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  const int nitems = R * kItems;
  for (int i = t - 32; i < nitems; i += kWideThreads - 32) {
    if (i < 0) continue;
    const int r = i / kItems, d0 = blockIdx.x * kArCols + (i % kItems) * N;
    const size_t off = ((size_t)r * kDim + d0) * ES;
    *reinterpret_cast<uint4*>(sb + off) = *reinterpret_cast<const uint4*>(part + off);
  }
  const size_t moff = (size_t)R * kDim * ES;
  if (kMixes)
    for (int rb = blockIdx.x; rb < R; rb += gridDim.x)
      if (t < 25) reinterpret_cast<float*>(sb + moff)[rb * kMixStride + t] = chunk_sum(chunks, nchunks, R, rb, t);
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();
  if constexpr (kMixes) {
    comm::wait_all(ch, s, [&] {
      for (int w = warp; w < R; w += kNW) {
        float mv = 0.f;
        if (lane < 25) {
          const size_t o = moff + ((size_t)w * kMixStride + lane) * 4;
          mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
          for (int k = 1; k < kRanks; ++k)
            mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
        }
        const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
        if (lane < kHc) pre[w * kHc + lane] = m;
        else if (lane < 2 * kHc) post[w * kHc + lane - kHc] = m;
        else if (lane < kMix) comb[w * kHc * kHc + lane - 2 * kHc] = m;
      }
    });
  } else {
    comm::wait_all(ch, s);
  }
  for (int i = t - 32; i < nitems; i += kWideThreads - 32) {
    if (i < 0) continue;
    const int r = i / kItems, d0 = blockIdx.x * kArCols + (i % kItems) * N;
    const size_t off = ((size_t)r * kDim + d0) * ES;
    float v[N];
    if constexpr (kF32) {
      const float4 a = comm::sum4_f32(ch, s, off);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
      comm::sum8_bf16(ch, s, off, v);
    }
    const Vec sv = pack_bf16<N>(v);
    if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
    if constexpr (N == 8) {
      hc_post_pre_u2<kMixes>(make_uint2(sv.x, sv.y), r, d0, res, post, comb, pre, stream, yraw);
      hc_post_pre_u2<kMixes>(make_uint2(sv.z, sv.w), r, d0 + 4, res, post, comb, pre, stream, yraw);
    } else {
      hc_post_pre_u2<kMixes>(sv, r, d0, res, post, comb, pre, stream, yraw);
    }
  }
  comm::finish_grid(ch, s);
}

template <bool kF32, bool kMixes>
void launch_allreduce_hc(const comm::DevChannel& ch, const void* part, int R, const float* chunks, int nchunks,
                         const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                         bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  const size_t bytes = (size_t)R * kDim * (kF32 ? 4 : 2) + (kMixes ? (size_t)R * kMixStride * 4 : 0);
  if (R < 1 || R > kMaxRows || bytes > ch.cap || (kMixes && (nchunks < 1 || nchunks > kMaxChunks)))
    die("allreduce_hc: %d rows, %d chunks, %zu bytes (cap %u)", R, nchunks, bytes, ch.cap);
  if (R <= kLowRows)
    attn::launch(k_allreduce_hc<kF32, kMixes, kLowRows>, dim3(kArGrid), dim3((ArShape<kF32, kLowRows>::kThreads)), 0, s,
                 true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
  else if (R > kDecodeRows)
    attn::launch(k_allreduce_hc_wide<kF32, kMixes>, dim3(kArGrid), dim3(kWideThreads), 0, s, true, ch,
                 static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
  else
    attn::launch(k_allreduce_hc<kF32, kMixes, kDecodeRows>, dim3(kArGrid), dim3((ArShape<kF32, kDecodeRows>::kThreads)), 0, s,
                 true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
}

}  // namespace

template <bool kInF32, bool kBf16Wire>
__global__ void __launch_bounds__(1024)
    k_allreduce_bulk_hc(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes, uint32_t chunk,
                        const uint16_t* __restrict__ res, const float* __restrict__ post,
                        const float* __restrict__ comb, const float* __restrict__ pre,
                        uint16_t* __restrict__ stream, uint16_t* __restrict__ yraw, uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  static_assert(kDim % N == 0, "kDim aligned to bulk vector width");
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part) + i * (size_t)(chunk / 8);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const float4 a = fin[2 * j], b = fin[2 * j + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      const uint4* cin = reinterpret_cast<const uint4*>(part) + i * (size_t)(chunk / 16);
      for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * m], f[2 * m + 1]);
          w[m] = *(const uint32_t*)&b;
        }
        red[j] = make_uint4(w[0], w[1], w[2], w[3]);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                    __float2bfloat16_rn(a.w)};
        red[j] = *(const uint2*)b;
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const uint32_t elem = (uint32_t)(elem_base + ((size_t)k * qchunks + j) * N);
        const int r = (int)(elem / (uint32_t)kDim), d0 = (int)(elem % (uint32_t)kDim);
        if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        if constexpr (N == 8) {
          hc_post_pre_u2<false>(make_uint2(sv.x, sv.y), r, d0, res, post, comb, pre, stream, yraw);
          hc_post_pre_u2<false>(make_uint2(sv.z, sv.w), r, d0 + 4, res, post, comb, pre, stream, yraw);
        } else {
          hc_post_pre_u2<false>(sv, r, d0, res, post, comb, pre, stream, yraw);
        }
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
}

void allreduce_bulk_hc(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R, const bf16* res,
                       const float* post, const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub,
                       cudaStream_t s) {
  static const int blocks = [] {
    int b = getenv("DSGB10_WIDE_AR_BLOCKS") ? atoi(getenv("DSGB10_WIDE_AR_BLOCKS")) : 32;
    return b < 1 ? 1 : b > 48 ? 48 : b;
  }();
  const bool wire_bf16 = !f32 || bf16_wire;
  const uint32_t row_bytes = (uint32_t)kDim * (wire_bf16 ? 2u : 4u);
  const size_t nbytes = (size_t)R * (size_t)row_bytes;
  // Align chunk to 4*row_bytes when possible so every rank quarter starts on a row boundary and matches
  // k_fused_wide_ar_mhc_rmsnorm_quant wire-for-wire (even if rank 0 runs unfused for dumps/awq_dump).
  const uint32_t chunk = (ch.cap >= 4u * row_bytes)
                             ? (ch.cap / (4u * row_bytes)) * (4u * row_bytes)
                             : ((ch.cap >= row_bytes) ? (ch.cap / row_bytes) * row_bytes
                                                      : (wire_bf16 ? (ch.cap & ~63u) : (ch.cap & ~127u)));
  const uint8_t* p = static_cast<const uint8_t*>(part);
  const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
  uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
  uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw);
  uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub);
  if (!f32)
    k_allreduce_bulk_hc<false, true><<<blocks, 1024, 0, s>>>(ch, p, nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
  else if (bf16_wire)
    k_allreduce_bulk_hc<true, true><<<blocks, 1024, 0, s>>>(ch, p, nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
  else
    k_allreduce_bulk_hc<true, false><<<blocks, 1024, 0, s>>>(ch, p, nbytes, chunk, r, post, comb, pre, st_o, yr_o, sb_o);
  CUDA_CHECK(cudaGetLastError());
}

template <bool kInF32, bool kBf16Wire>
__global__ void __launch_bounds__(1024)
    k_allreduce_bulk_hc_strip(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes, uint32_t chunk,
                              int col0, int cols, int part_stride, int part_col0, const uint16_t* __restrict__ res,
                              const float* __restrict__ post, const float* __restrict__ comb,
                              const float* __restrict__ pre, uint16_t* __restrict__ stream,
                              uint16_t* __restrict__ yraw, uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const uint32_t elem = (uint32_t)(elem_base + (size_t)j * 8);
        const int r = (int)(elem / (uint32_t)cols), d_rel = (int)(elem % (uint32_t)cols);
        const size_t idx4 = ((size_t)r * part_stride + part_col0 + d_rel) >> 2;
        const float4 a = fin[idx4], b = fin[idx4 + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      constexpr int kElemBytes = kInF32 ? 4 : 2;
      for (uint32_t j = t0; j < chunks; j += stride) {
        const uint32_t elem = (uint32_t)(elem_base + (size_t)j * N);
        const int r = (int)(elem / (uint32_t)cols), d_rel = (int)(elem % (uint32_t)cols);
        const size_t off = ((size_t)r * part_stride + part_col0 + d_rel) * kElemBytes;
        sb[j] = *reinterpret_cast<const uint4*>(part + off);
      }
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * m], f[2 * m + 1]);
          w[m] = *(const uint32_t*)&b;
        }
        red[j] = make_uint4(w[0], w[1], w[2], w[3]);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                    __float2bfloat16_rn(a.w)};
        red[j] = *(const uint2*)b;
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const uint32_t elem = (uint32_t)(elem_base + ((size_t)k * qchunks + j) * N);
        const int r = (int)(elem / (uint32_t)cols), d0 = col0 + (int)(elem % (uint32_t)cols);
        if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        if constexpr (N == 8) {
          hc_post_pre_u2<false>(make_uint2(sv.x, sv.y), r, d0, res, post, comb, pre, stream, yraw);
          hc_post_pre_u2<false>(make_uint2(sv.z, sv.w), r, d0 + 4, res, post, comb, pre, stream, yraw);
        } else {
          hc_post_pre_u2<false>(sv, r, d0, res, post, comb, pre, stream, yraw);
        }
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
}

void allreduce_bulk_hc_strip(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R, int col0,
                             int cols, int part_stride, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* stream, bf16* yraw, bf16* sub, int blocks, cudaStream_t s) {
  if (col0 < 0 || cols < 128 || (cols & 127) || col0 + cols > kDim)
    die("allreduce_bulk_hc_strip: bad strip col0=%d cols=%d", col0, cols);
  const int b = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const bool wire_bf16 = !f32 || bf16_wire;
  const size_t nbytes = (size_t)R * cols * (wire_bf16 ? 2 : 4);
  if (nbytes % (wire_bf16 ? 64 : 128))
    die("allreduce_bulk_hc_strip: unaligned nbytes=%zu (R=%d cols=%d)", nbytes, R, cols);
  const uint32_t chunk = wire_bf16 ? (ch.cap & ~63u) : (ch.cap & ~127u);
  const int part_col0 = (part_stride == kDim) ? col0 : 0;
  const uint8_t* p = static_cast<const uint8_t*>(part);
  const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
  uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
  uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw);
  uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub);
  if (!f32)
    k_allreduce_bulk_hc_strip<false, true><<<b, 1024, 0, s>>>(ch, p, nbytes, chunk, col0, cols, part_stride, part_col0,
                                                              r, post, comb, pre, st_o, yr_o, sb_o);
  else if (bf16_wire)
    k_allreduce_bulk_hc_strip<true, true><<<b, 1024, 0, s>>>(ch, p, nbytes, chunk, col0, cols, part_stride, part_col0,
                                                             r, post, comb, pre, st_o, yr_o, sb_o);
  else
    k_allreduce_bulk_hc_strip<true, false><<<b, 1024, 0, s>>>(ch, p, nbytes, chunk, col0, cols, part_stride, part_col0,
                                                              r, post, comb, pre, st_o, yr_o, sb_o);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_hc(const comm::DevChannel& ch, const void* part, bool f32, int R, const bf16* res, const float* post,
                  const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  float *pr = const_cast<float*>(pre), *po = const_cast<float*>(post), *cb = const_cast<float*>(comb);
  if (f32) launch_allreduce_hc<true, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, stream, yraw, sub, s);
  else launch_allreduce_hc<false, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, stream, yraw, sub, s);
}

void allreduce_hc_mix(const comm::DevChannel& ch, const void* part, bool f32, int R, const float* chunks, int nchunks,
                      const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                      bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  if (f32) launch_allreduce_hc<true, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw, sub, s);
  else launch_allreduce_hc<false, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw, sub, s);
}

void allgather_attn(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, bf16* qa, bf16* kv, float* ckv,
                    float* csc, cudaStream_t s) {
  attn::launch(k_allgather_attn, dim3(kRanks), dim3(256), 0, s, true, ch, pack, R, ncomp,
               (uint32_t)attn_pack_bytes(R, ncomp), qa, kv, ckv, csc, nullptr, 0, nullptr);
}

void allgather_attn_mix(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, const float* chunks,
                        int nchunks, bf16* qa, bf16* kv, float* ckv, float* csc, float* mix, cudaStream_t s) {
  const size_t bytes = attn_pack_bytes(R, ncomp) + (size_t)R * kMixStride * 4;
  if (R < 1 || R > kMaxRows || nchunks < 1 || nchunks > kMaxChunks || bytes > ch.cap)
    die("allgather_attn_mix: %d rows, %d chunks, %zu bytes (cap %u)", R, nchunks, bytes, ch.cap);
  attn::launch(k_allgather_attn, dim3(kRanks), dim3(256), 0, s, true, ch, pack, R, ncomp,
               (uint32_t)attn_pack_bytes(R, ncomp), qa, kv, ckv, csc, chunks, nchunks, mix);
}

void mix_allreduce(const comm::DevChannel& ch, const float* chunks, int nchunks, int R, const float* scale,
                   const float* base, float* pre, float* post, float* comb, cudaStream_t s) {
  if (R < 1 || R > kMaxRows || nchunks < 1 || nchunks > kMaxChunks || (size_t)R * kMixStride * 4 > ch.cap)
    die("mix_allreduce: %d rows, %d chunks (cap %u)", R, nchunks, ch.cap);
  if (R <= kLowRows)
    attn::launch(k_mix_allreduce<kLowRows>, dim3(1), dim3(32 * kLowRows), 0, s, false, ch, chunks, nchunks, R, scale, base,
                 pre, post, comb);
  else if (R <= kDecodeRows)
    attn::launch(k_mix_allreduce<kDecodeRows>, dim3(1), dim3(32 * kDecodeRows), 0, s, false, ch, chunks, nchunks, R, scale,
                 base, pre, post, comb);
  else {
    // Single-block side-stream collective: overlaps moe_prefill with 0 exposed latency and zero grid-barrier SM starvation risk
    attn::launch(k_mix_allreduce<kMaxRows>, dim3(1), dim3(32 * 32), 0, s, false, ch, chunks, nchunks, R, scale, base, pre,
                 post, comb);
  }
}

void mix_ranks(const float* mix, int R, const float* scale, const float* base, float* pre, float* post, float* comb,
               cudaStream_t s) {
  if (R < 1 || R > kMaxRows) die("mix_ranks: %d rows", R);
  const int wpb = std::min(R, kDecodeRows);
  const int nb = std::min((R + wpb - 1) / wpb, 2);
  attn::launch(k_mix_ranks, dim3(nb), dim3(32 * wpb), 0, s, false, mix, R, scale, base, pre, post, comb);
}

// =================================================================================================
// Wave 5 Phase G: Single-Launch 40-SM Cooperative Persistent AllReduce-Sum + mHC + RMSNorm + MXFP8 / H_32 Quant
// (DSGB10_FUSED_AR_MHC=1 default, M <= kLowRows = 8, zero intermediate yraw / y_norm DRAM roundtrips)
// =================================================================================================
namespace {

int g_w5g_fused_override = -1;       // -1: read DSGB10_FUSED_AR_MHC (default 1), 0: unfused, 1: fused
int g_w5g_fused_wide_override = -1;  // -1: read DSGB10_FUSED_AR_MHC_WIDE (default 1 when fused_ar_mhc_enabled), 0/1


// Bit-exact hc_post + hc_comb + hc_pre on 4 contiguous columns (kF32 path); supports in-place stream == res.
__device__ __forceinline__ uint2 w5g_hc_post_pre_u2(uint2 sv, uint2 rx0, uint2 rx1, uint2 rx2, uint2 rx3,
                                                    const float* __restrict__ s_mhc_r, uint16_t* stream_r, int d0) {
  const float v0 = dsk::bf16_lo(sv.x), v1 = dsk::bf16_hi(sv.x);
  const float v2 = dsk::bf16_lo(sv.y), v3 = dsk::bf16_hi(sv.y);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = s_mhc_r[c];
    const float c0 = s_mhc_r[4 + c], c1 = s_mhc_r[8 + c], c2 = s_mhc_r[12 + c], c3 = s_mhc_r[16 + c];
    const float prc = s_mhc_r[20 + c];
    auto one = [&](float u0, float u1, float u2, float u3, float vm) -> uint16_t {
      float acc = __fadd_rn(__fmul_rn(c0, u0), __fmul_rn(c1, u1));
      acc = __fadd_rn(acc, __fmul_rn(c2, u2));
      acc = __fadd_rn(acc, __fmul_rn(c3, u3));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), acc));
    };
    const uint16_t y0 = one(dsk::bf16_lo(rx0.x), dsk::bf16_lo(rx1.x), dsk::bf16_lo(rx2.x), dsk::bf16_lo(rx3.x), v0);
    const uint16_t y1 = one(dsk::bf16_hi(rx0.x), dsk::bf16_hi(rx1.x), dsk::bf16_hi(rx2.x), dsk::bf16_hi(rx3.x), v1);
    const uint16_t y2 = one(dsk::bf16_lo(rx0.y), dsk::bf16_lo(rx1.y), dsk::bf16_lo(rx2.y), dsk::bf16_lo(rx3.y), v2);
    const uint16_t y3 = one(dsk::bf16_hi(rx0.y), dsk::bf16_hi(rx1.y), dsk::bf16_hi(rx2.y), dsk::bf16_hi(rx3.y), v3);
    *reinterpret_cast<uint2*>(stream_r + (size_t)c * kDim + d0) =
        make_uint2((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16));
    const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
    const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
    a0 = (c == 0) ? t0 : __fadd_rn(a0, t0);
    a1 = (c == 0) ? t1 : __fadd_rn(a1, t1);
    a2 = (c == 0) ? t2 : __fadd_rn(a2, t2);
    a3 = (c == 0) ? t3 : __fadd_rn(a3, t3);
  }
  return make_uint2((uint32_t)f2bf(a0) | ((uint32_t)f2bf(a1) << 16), (uint32_t)f2bf(a2) | ((uint32_t)f2bf(a3) << 16));
}

// Bit-exact hc_post + hc_comb + hc_pre on 8 contiguous columns (BF16 path); supports in-place stream == res.
__device__ __forceinline__ uint4 w5g_hc_post_pre_u4(uint4 sv, uint4 rx0, uint4 rx1, uint4 rx2, uint4 rx3,
                                                    const float* __restrict__ s_mhc_r, uint16_t* stream_r, int d0) {
  const float v0 = dsk::bf16_lo(sv.x), v1 = dsk::bf16_hi(sv.x);
  const float v2 = dsk::bf16_lo(sv.y), v3 = dsk::bf16_hi(sv.y);
  const float v4 = dsk::bf16_lo(sv.z), v5 = dsk::bf16_hi(sv.z);
  const float v6 = dsk::bf16_lo(sv.w), v7 = dsk::bf16_hi(sv.w);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = s_mhc_r[c];
    const float c0 = s_mhc_r[4 + c], c1 = s_mhc_r[8 + c], c2 = s_mhc_r[12 + c], c3 = s_mhc_r[16 + c];
    const float prc = s_mhc_r[20 + c];
    auto one = [&](float u0, float u1, float u2, float u3, float vm) -> uint16_t {
      float acc = __fadd_rn(__fmul_rn(c0, u0), __fmul_rn(c1, u1));
      acc = __fadd_rn(acc, __fmul_rn(c2, u2));
      acc = __fadd_rn(acc, __fmul_rn(c3, u3));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), acc));
    };
    const uint16_t y0 = one(dsk::bf16_lo(rx0.x), dsk::bf16_lo(rx1.x), dsk::bf16_lo(rx2.x), dsk::bf16_lo(rx3.x), v0);
    const uint16_t y1 = one(dsk::bf16_hi(rx0.x), dsk::bf16_hi(rx1.x), dsk::bf16_hi(rx2.x), dsk::bf16_hi(rx3.x), v1);
    const uint16_t y2 = one(dsk::bf16_lo(rx0.y), dsk::bf16_lo(rx1.y), dsk::bf16_lo(rx2.y), dsk::bf16_lo(rx3.y), v2);
    const uint16_t y3 = one(dsk::bf16_hi(rx0.y), dsk::bf16_hi(rx1.y), dsk::bf16_hi(rx2.y), dsk::bf16_hi(rx3.y), v3);
    const uint16_t y4 = one(dsk::bf16_lo(rx0.z), dsk::bf16_lo(rx1.z), dsk::bf16_lo(rx2.z), dsk::bf16_lo(rx3.z), v4);
    const uint16_t y5 = one(dsk::bf16_hi(rx0.z), dsk::bf16_hi(rx1.z), dsk::bf16_hi(rx2.z), dsk::bf16_hi(rx3.z), v5);
    const uint16_t y6 = one(dsk::bf16_lo(rx0.w), dsk::bf16_lo(rx1.w), dsk::bf16_lo(rx2.w), dsk::bf16_lo(rx3.w), v6);
    const uint16_t y7 = one(dsk::bf16_hi(rx0.w), dsk::bf16_hi(rx1.w), dsk::bf16_hi(rx2.w), dsk::bf16_hi(rx3.w), v7);
    *reinterpret_cast<uint4*>(stream_r + (size_t)c * kDim + d0) =
        make_uint4((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16),
                   (uint32_t)y4 | ((uint32_t)y5 << 16), (uint32_t)y6 | ((uint32_t)y7 << 16));
    const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
    const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
    const float t4 = __fmul_rn(prc, bf2f(y4)), t5 = __fmul_rn(prc, bf2f(y5));
    const float t6 = __fmul_rn(prc, bf2f(y6)), t7 = __fmul_rn(prc, bf2f(y7));
    a0 = (c == 0) ? t0 : __fadd_rn(a0, t0);
    a1 = (c == 0) ? t1 : __fadd_rn(a1, t1);
    a2 = (c == 0) ? t2 : __fadd_rn(a2, t2);
    a3 = (c == 0) ? t3 : __fadd_rn(a3, t3);
    a4 = (c == 0) ? t4 : __fadd_rn(a4, t4);
    a5 = (c == 0) ? t5 : __fadd_rn(a5, t5);
    a6 = (c == 0) ? t6 : __fadd_rn(a6, t6);
    a7 = (c == 0) ? t7 : __fadd_rn(a7, t7);
  }
  return make_uint4((uint32_t)f2bf(a0) | ((uint32_t)f2bf(a1) << 16), (uint32_t)f2bf(a2) | ((uint32_t)f2bf(a3) << 16),
                    (uint32_t)f2bf(a4) | ((uint32_t)f2bf(a5) << 16), (uint32_t)f2bf(a6) | ((uint32_t)f2bf(a7) << 16));
}

__device__ __forceinline__ void w5g_acc8_ss(uint4 v, float& ss) {
  float a, b;
  a = dsk::bf16_lo(v.x), b = dsk::bf16_hi(v.x);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
  a = dsk::bf16_lo(v.y), b = dsk::bf16_hi(v.y);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
  a = dsk::bf16_lo(v.z), b = dsk::bf16_hi(v.z);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
  a = dsk::bf16_lo(v.w), b = dsk::bf16_hi(v.w);
  ss = fmaf(a, a, ss);
  ss = fmaf(b, b, ss);
}

template <bool HAD>
__device__ __forceinline__ void w5g_emit4_norm_quant(size_t r, uint2 v, uint2 wv, int d0, float inv_rms,
                                                     uint16_t* __restrict__ y_norm, uint8_t* __restrict__ xq,
                                                     uint8_t* __restrict__ xs, int lane, bool item) {
  const uint32_t p0 = dsk::pack_bf16x2(dsk::bf16_lo(wv.x) * (dsk::bf16_lo(v.x) * inv_rms),
                                       dsk::bf16_hi(wv.x) * (dsk::bf16_hi(v.x) * inv_rms));
  const uint32_t p1 = dsk::pack_bf16x2(dsk::bf16_lo(wv.y) * (dsk::bf16_lo(v.y) * inv_rms),
                                       dsk::bf16_hi(wv.y) * (dsk::bf16_hi(v.y) * inv_rms));
  if (item && y_norm) *reinterpret_cast<uint2*>(y_norm + r * kDim + d0) = make_uint2(p0, p1);
  if (xq) {
    float y[4] = {dsk::bf16_lo(p0), dsk::bf16_hi(p0), dsk::bf16_lo(p1), dsk::bf16_hi(p1)};
    if constexpr (HAD) w5g::fwht32_oct4(y);  // bit-identical to fwht32_warp and fwht32_inplace
    float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const uint32_t e = dsk::act_scale_byte(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint32_t q4 = dsk::e4m3x4_hw(y[0], y[1], y[2], y[3], inv);
    if (item) {
      *reinterpret_cast<uint32_t*>(xq + r * kDim + d0) = q4;
      if ((lane & 7) == 0 && xs) xs[r * (kDim / 32) + (d0 >> 5)] = (uint8_t)e;
    }
  }
}

template <bool HAD>
__device__ __forceinline__ void w5g_emit8_norm_quant(size_t r, uint4 v, uint4 wv, int d0, float inv_rms,
                                                     uint16_t* __restrict__ y_norm, uint8_t* __restrict__ xq,
                                                     uint8_t* __restrict__ xs, int lane, bool item) {
  const uint32_t p0 = dsk::pack_bf16x2(dsk::bf16_lo(wv.x) * (dsk::bf16_lo(v.x) * inv_rms),
                                       dsk::bf16_hi(wv.x) * (dsk::bf16_hi(v.x) * inv_rms));
  const uint32_t p1 = dsk::pack_bf16x2(dsk::bf16_lo(wv.y) * (dsk::bf16_lo(v.y) * inv_rms),
                                       dsk::bf16_hi(wv.y) * (dsk::bf16_hi(v.y) * inv_rms));
  const uint32_t p2 = dsk::pack_bf16x2(dsk::bf16_lo(wv.z) * (dsk::bf16_lo(v.z) * inv_rms),
                                       dsk::bf16_hi(wv.z) * (dsk::bf16_hi(v.z) * inv_rms));
  const uint32_t p3 = dsk::pack_bf16x2(dsk::bf16_lo(wv.w) * (dsk::bf16_lo(v.w) * inv_rms),
                                       dsk::bf16_hi(wv.w) * (dsk::bf16_hi(v.w) * inv_rms));
  if (item && y_norm) *reinterpret_cast<uint4*>(y_norm + r * kDim + d0) = make_uint4(p0, p1, p2, p3);
  if (xq) {
    float y[8] = {dsk::bf16_lo(p0), dsk::bf16_hi(p0), dsk::bf16_lo(p1), dsk::bf16_hi(p1),
                  dsk::bf16_lo(p2), dsk::bf16_hi(p2), dsk::bf16_lo(p3), dsk::bf16_hi(p3)};
    if constexpr (HAD) dsk::fwht32_quad8(y);  // bit-identical to fwht32_warp and fwht32_inplace
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                       fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t e = dsk::act_scale_byte(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint2 qv = make_uint2(dsk::e4m3x4_hw(y[0], y[1], y[2], y[3], inv),
                                dsk::e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
    if (item) {
      *reinterpret_cast<uint2*>(xq + r * kDim + d0) = qv;
      if ((lane & 3) == 0 && xs) xs[r * (kDim / 32) + (d0 >> 5)] = (uint8_t)e;
    }
  }
}

// Wide-path direct __ldg mHC post+comb+pre helpers (0 extra CTA barrier, bit-exact with hc_post_pre_u2/u4).
__device__ __forceinline__ uint2 w5l_hc_post_pre_u2_ldg(uint2 sv, uint2 rx0, uint2 rx1, uint2 rx2, uint2 rx3,
                                                        const float* __restrict__ post_r,
                                                        const float* __restrict__ comb_r,
                                                        const float* __restrict__ pre_r, uint16_t* stream_r, int d0) {
  const float v0 = dsk::bf16_lo(sv.x), v1 = dsk::bf16_hi(sv.x);
  const float v2 = dsk::bf16_lo(sv.y), v3 = dsk::bf16_hi(sv.y);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = __ldg(post_r + c);
    const float c0 = __ldg(comb_r + c), c1 = __ldg(comb_r + 4 + c), c2 = __ldg(comb_r + 8 + c), c3 = __ldg(comb_r + 12 + c);
    const float prc = __ldg(pre_r + c);
    auto one = [&](float u0, float u1, float u2, float u3, float vm) -> uint16_t {
      float acc = __fadd_rn(__fmul_rn(c0, u0), __fmul_rn(c1, u1));
      acc = __fadd_rn(acc, __fmul_rn(c2, u2));
      acc = __fadd_rn(acc, __fmul_rn(c3, u3));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), acc));
    };
    const uint16_t y0 = one(dsk::bf16_lo(rx0.x), dsk::bf16_lo(rx1.x), dsk::bf16_lo(rx2.x), dsk::bf16_lo(rx3.x), v0);
    const uint16_t y1 = one(dsk::bf16_hi(rx0.x), dsk::bf16_hi(rx1.x), dsk::bf16_hi(rx2.x), dsk::bf16_hi(rx3.x), v1);
    const uint16_t y2 = one(dsk::bf16_lo(rx0.y), dsk::bf16_lo(rx1.y), dsk::bf16_lo(rx2.y), dsk::bf16_lo(rx3.y), v2);
    const uint16_t y3 = one(dsk::bf16_hi(rx0.y), dsk::bf16_hi(rx1.y), dsk::bf16_hi(rx2.y), dsk::bf16_hi(rx3.y), v3);
    *reinterpret_cast<uint2*>(stream_r + (size_t)c * kDim + d0) =
        make_uint2((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16));
    const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
    const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
    a0 = (c == 0) ? t0 : __fadd_rn(a0, t0);
    a1 = (c == 0) ? t1 : __fadd_rn(a1, t1);
    a2 = (c == 0) ? t2 : __fadd_rn(a2, t2);
    a3 = (c == 0) ? t3 : __fadd_rn(a3, t3);
  }
  return make_uint2((uint32_t)f2bf(a0) | ((uint32_t)f2bf(a1) << 16),
                    (uint32_t)f2bf(a2) | ((uint32_t)f2bf(a3) << 16));
}

__device__ __forceinline__ uint4 w5l_hc_post_pre_u4_ldg(uint4 sv, uint4 rx0, uint4 rx1, uint4 rx2, uint4 rx3,
                                                        const float* __restrict__ post_r,
                                                        const float* __restrict__ comb_r,
                                                        const float* __restrict__ pre_r, uint16_t* stream_r, int d0) {
  const float v0 = dsk::bf16_lo(sv.x), v1 = dsk::bf16_hi(sv.x);
  const float v2 = dsk::bf16_lo(sv.y), v3 = dsk::bf16_hi(sv.y);
  const float v4 = dsk::bf16_lo(sv.z), v5 = dsk::bf16_hi(sv.z);
  const float v6 = dsk::bf16_lo(sv.w), v7 = dsk::bf16_hi(sv.w);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = __ldg(post_r + c);
    const float c0 = __ldg(comb_r + c), c1 = __ldg(comb_r + 4 + c), c2 = __ldg(comb_r + 8 + c), c3 = __ldg(comb_r + 12 + c);
    const float prc = __ldg(pre_r + c);
    auto one = [&](float u0, float u1, float u2, float u3, float vm) -> uint16_t {
      float acc = __fadd_rn(__fmul_rn(c0, u0), __fmul_rn(c1, u1));
      acc = __fadd_rn(acc, __fmul_rn(c2, u2));
      acc = __fadd_rn(acc, __fmul_rn(c3, u3));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), acc));
    };
    const uint16_t y0 = one(dsk::bf16_lo(rx0.x), dsk::bf16_lo(rx1.x), dsk::bf16_lo(rx2.x), dsk::bf16_lo(rx3.x), v0);
    const uint16_t y1 = one(dsk::bf16_hi(rx0.x), dsk::bf16_hi(rx1.x), dsk::bf16_hi(rx2.x), dsk::bf16_hi(rx3.x), v1);
    const uint16_t y2 = one(dsk::bf16_lo(rx0.y), dsk::bf16_lo(rx1.y), dsk::bf16_lo(rx2.y), dsk::bf16_lo(rx3.y), v2);
    const uint16_t y3 = one(dsk::bf16_hi(rx0.y), dsk::bf16_hi(rx1.y), dsk::bf16_hi(rx2.y), dsk::bf16_hi(rx3.y), v3);
    const uint16_t y4 = one(dsk::bf16_lo(rx0.z), dsk::bf16_lo(rx1.z), dsk::bf16_lo(rx2.z), dsk::bf16_lo(rx3.z), v4);
    const uint16_t y5 = one(dsk::bf16_hi(rx0.z), dsk::bf16_hi(rx1.z), dsk::bf16_hi(rx2.z), dsk::bf16_hi(rx3.z), v5);
    const uint16_t y6 = one(dsk::bf16_lo(rx0.w), dsk::bf16_lo(rx1.w), dsk::bf16_lo(rx2.w), dsk::bf16_lo(rx3.w), v6);
    const uint16_t y7 = one(dsk::bf16_hi(rx0.w), dsk::bf16_hi(rx1.w), dsk::bf16_hi(rx2.w), dsk::bf16_hi(rx3.w), v7);
    *reinterpret_cast<uint4*>(stream_r + (size_t)c * kDim + d0) =
        make_uint4((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16),
                   (uint32_t)y4 | ((uint32_t)y5 << 16), (uint32_t)y6 | ((uint32_t)y7 << 16));
    const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
    const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
    const float t4 = __fmul_rn(prc, bf2f(y4)), t5 = __fmul_rn(prc, bf2f(y5));
    const float t6 = __fmul_rn(prc, bf2f(y6)), t7 = __fmul_rn(prc, bf2f(y7));
    a0 = (c == 0) ? t0 : __fadd_rn(a0, t0);
    a1 = (c == 0) ? t1 : __fadd_rn(a1, t1);
    a2 = (c == 0) ? t2 : __fadd_rn(a2, t2);
    a3 = (c == 0) ? t3 : __fadd_rn(a3, t3);
    a4 = (c == 0) ? t4 : __fadd_rn(a4, t4);
    a5 = (c == 0) ? t5 : __fadd_rn(a5, t5);
    a6 = (c == 0) ? t6 : __fadd_rn(a6, t6);
    a7 = (c == 0) ? t7 : __fadd_rn(a7, t7);
  }
  return make_uint4((uint32_t)f2bf(a0) | ((uint32_t)f2bf(a1) << 16), (uint32_t)f2bf(a2) | ((uint32_t)f2bf(a3) << 16),
                    (uint32_t)f2bf(a4) | ((uint32_t)f2bf(a5) << 16), (uint32_t)f2bf(a6) | ((uint32_t)f2bf(a7) << 16));
}

// Wide pipelined bulk ReduceScatter+AllGather fused with mHC post/comb/pre + RMSNorm(5120) + optional H_32 + MXFP8 quant.
// chunk is guaranteed to be a positive multiple of row_bytes (= kDim * (kWireBf16 ? 2 : 4)), so every chunk holds
// complete rows [r_base, r_end) and every 16B/8B gathered vector lives entirely inside one rank quarter.
template <bool HAD, bool kInF32, bool kBf16Wire>
__global__ void __launch_bounds__(640, 1)
    k_fused_wide_ar_mhc_rmsnorm_quant(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes,
                                      uint32_t chunk, const uint16_t* res, const float* __restrict__ post,
                                      const float* __restrict__ comb, const float* __restrict__ pre,
                                      const uint16_t* __restrict__ norm_w, float eps, uint16_t* stream,
                                      uint8_t* __restrict__ xq, uint8_t* __restrict__ xs,
                                      uint16_t* __restrict__ y_norm, uint16_t* __restrict__ yraw,
                                      uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr uint32_t kRowBytes = (uint32_t)kDim * (kWireBf16 ? 2u : 4u);
  __shared__ float s_red[10];
  __shared__ uint4 s_yv_hi[320];  // 5 KiB SMEM (reused as float[320] for FP32-wire path)

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t t0 = blockIdx.x * 640u + (uint32_t)tid, stride = gridDim.x * 640u;

  uint4 w_bf{};
  uint2 w_f0{}, w_f1{};
  if constexpr (kWireBf16) {
    w_bf = *reinterpret_cast<const uint4*>(norm_w + 8 * tid);
  } else {
    w_f0 = *reinterpret_cast<const uint2*>(norm_w + 4 * tid);
    w_f1 = *reinterpret_cast<const uint2*>(norm_w + 2560 + 4 * tid);
  }

  const uint64_t s0 = comm::next_seq(ch);
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) -> uint32_t {
    return (uint32_t)(nbytes - i * (size_t)chunk < (size_t)chunk ? nbytes - i * (size_t)chunk : (size_t)chunk);
  };

  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16u;
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part) + i * (size_t)(chunk / 8u);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const float4 a = fin[2 * j], b = fin[2 * j + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      const uint4* cin = reinterpret_cast<const uint4*>(part) + i * (size_t)(chunk / 16u);
      for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };

  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64u;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16u;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16u, f);
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * m], f[2 * m + 1]);
          w[m] = *(const uint32_t*)&b;
        }
        red[j] = make_uint4(w[0], w[1], w[2], w[3]);
      }
      comm::post_grid(ch, s + 1, len(i) / 4u);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16u);
        const __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                    __float2bfloat16_rn(a.w)};
        red[j] = *(const uint2*)b;
      }
      comm::post_grid(ch, s + 1, len(i) / 8u);
    }
  };

  auto gather_norm_quant = [&](size_t i, uint64_t s) {
    const uint32_t rows_in_chunk = len(i) / kRowBytes;
    const int r_base = (int)((i * (size_t)chunk) / (size_t)kRowBytes);
    const int r_end = r_base + (int)rows_in_chunk;
    const uint32_t q_items = rows_in_chunk * (kWireBf16 ? 160u : 320u);
    for (int r = r_base + (int)blockIdx.x; r < r_end; r += (int)gridDim.x) {
      const uint16_t* res_r = res + (size_t)r * kHcDim;
      uint16_t* stream_r = stream + (size_t)r * kHcDim;
      const float* post_r = post + (size_t)r * kHc;
      const float* comb_r = comb + (size_t)r * kHc * kHc;
      const float* pre_r = pre + (size_t)r * kHc;
      if constexpr (kWireBf16) {
        uint32_t idx = (uint32_t)(r - r_base) * 640u + (uint32_t)tid;
        int rk = 0;
        if (idx >= 2u * q_items) { rk = 2; idx -= 2u * q_items; }
        if (idx >= q_items) { rk += 1; idx -= q_items; }
        const uint4 sv = comm::ld_cv16(comm::src(ch, s + 1, rk) + (size_t)idx * 16u);
        const uint4 rx0 = *reinterpret_cast<const uint4*>(res_r + (size_t)0 * kDim + 8 * tid);
        const uint4 rx1 = *reinterpret_cast<const uint4*>(res_r + (size_t)1 * kDim + 8 * tid);
        const uint4 rx2 = *reinterpret_cast<const uint4*>(res_r + (size_t)2 * kDim + 8 * tid);
        const uint4 rx3 = *reinterpret_cast<const uint4*>(res_r + (size_t)3 * kDim + 8 * tid);
        if (sub) *reinterpret_cast<uint4*>(sub + (size_t)r * kDim + 8 * tid) = sv;
        const uint4 yv = w5l_hc_post_pre_u4_ldg(sv, rx0, rx1, rx2, rx3, post_r, comb_r, pre_r, stream_r, 8 * tid);
        if (yraw) *reinterpret_cast<uint4*>(yraw + (size_t)r * kDim + 8 * tid) = yv;

        if (tid >= 320) s_yv_hi[tid - 320] = yv;
        __syncthreads();
        if (tid < 320) {
          float ss = 0.f;
          w5g_acc8_ss(yv, ss);
          w5g_acc8_ss(s_yv_hi[tid], ss);
          ss = dsk::warp_sum(ss);
          if (lane == 0) s_red[warp] = ss;
        }
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int m = 0; m < 10; ++m) tot += s_red[m];
        const float inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);
        w5g_emit8_norm_quant<HAD>((size_t)r, yv, w_bf, 8 * tid, inv_rms, y_norm, xq, xs, lane, true);
      } else {
        uint32_t idx0 = (uint32_t)(r - r_base) * 1280u + (uint32_t)tid;
        uint32_t idx1 = idx0 + 640u;
        int rk0 = 0, rk1 = 0;
        if (idx0 >= 2u * q_items) { rk0 = 2; idx0 -= 2u * q_items; }
        if (idx0 >= q_items) { rk0 += 1; idx0 -= q_items; }
        if (idx1 >= 2u * q_items) { rk1 = 2; idx1 -= 2u * q_items; }
        if (idx1 >= q_items) { rk1 += 1; idx1 -= q_items; }
        const uint2 sv0 = __ldcv(reinterpret_cast<const uint2*>(comm::src(ch, s + 1, rk0)) + idx0);
        const uint2 sv1 = __ldcv(reinterpret_cast<const uint2*>(comm::src(ch, s + 1, rk1)) + idx1);
        const uint2 rx0_0 = *reinterpret_cast<const uint2*>(res_r + (size_t)0 * kDim + 4 * tid);
        const uint2 rx1_0 = *reinterpret_cast<const uint2*>(res_r + (size_t)1 * kDim + 4 * tid);
        const uint2 rx2_0 = *reinterpret_cast<const uint2*>(res_r + (size_t)2 * kDim + 4 * tid);
        const uint2 rx3_0 = *reinterpret_cast<const uint2*>(res_r + (size_t)3 * kDim + 4 * tid);
        const uint2 rx0_1 = *reinterpret_cast<const uint2*>(res_r + (size_t)0 * kDim + 2560 + 4 * tid);
        const uint2 rx1_1 = *reinterpret_cast<const uint2*>(res_r + (size_t)1 * kDim + 2560 + 4 * tid);
        const uint2 rx2_1 = *reinterpret_cast<const uint2*>(res_r + (size_t)2 * kDim + 2560 + 4 * tid);
        const uint2 rx3_1 = *reinterpret_cast<const uint2*>(res_r + (size_t)3 * kDim + 2560 + 4 * tid);
        if (sub) {
          *reinterpret_cast<uint2*>(sub + (size_t)r * kDim + 4 * tid) = sv0;
          *reinterpret_cast<uint2*>(sub + (size_t)r * kDim + 2560 + 4 * tid) = sv1;
        }
        const uint2 yv0 = w5l_hc_post_pre_u2_ldg(sv0, rx0_0, rx1_0, rx2_0, rx3_0, post_r, comb_r, pre_r, stream_r, 4 * tid);
        const uint2 yv1 =
            w5l_hc_post_pre_u2_ldg(sv1, rx0_1, rx1_1, rx2_1, rx3_1, post_r, comb_r, pre_r, stream_r, 2560 + 4 * tid);
        if (yraw) {
          *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + 4 * tid) = yv0;
          *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + 2560 + 4 * tid) = yv1;
        }

        const uint32_t e45 = __shfl_down_sync(0xffffffffu, yv0.x, 1);
        const uint32_t e67 = __shfl_down_sync(0xffffffffu, yv0.y, 1);
        const uint32_t f45 = __shfl_down_sync(0xffffffffu, yv1.x, 1);
        const uint32_t f67 = __shfl_down_sync(0xffffffffu, yv1.y, 1);
        float* s_ss_t = reinterpret_cast<float*>(s_yv_hi);
        if ((lane & 1) == 0) {
          float ss = 0.f;
          w5g_acc8_ss(make_uint4(yv0.x, yv0.y, e45, e67), ss);
          w5g_acc8_ss(make_uint4(yv1.x, yv1.y, f45, f67), ss);
          s_ss_t[tid >> 1] = ss;
        }
        __syncthreads();
        if (tid < 320) {
          const float ws = dsk::warp_sum(s_ss_t[tid]);
          if (lane == 0) s_red[warp] = ws;
        }
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int m = 0; m < 10; ++m) tot += s_red[m];
        const float inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);
        w5g_emit4_norm_quant<HAD>((size_t)r, yv0, w_f0, 4 * tid, inv_rms, y_norm, xq, xs, lane, true);
        w5g_emit4_norm_quant<HAD>((size_t)r, yv1, w_f1, 2560 + 4 * tid, inv_rms, y_norm, xq, xs, lane, true);
      }
      if (r + (int)gridDim.x < r_end) __syncthreads();
    }
  };

  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather_norm_quant(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
}

// Single-launch 1-CTA-per-row fused persistent kernel for low-row decode (1 <= R <= kLowRows = 8):
//   grid = (R, 1, 1), block = (640, 1, 1) (20 warps per row):
//   - At R=1: gridDim.x == 1 ELIMINATES ALL 3 inter-CTA atomics/fences/spins in post_grid/wait_all/finish_grid!
//   - At R=2..8: R parallel CTAs (1 CTA per row, <= 8 <= 48 SMs), ZERO cross-CTA RMSNorm barrier!
//   - 100% coalesced 512-byte/warp contiguous host ring loads for BOTH BF16 (1 pass x 640x16B) and
//     FP32 (2 contiguous passes x 640x16B: cols [0..2559] and [2560..5119])!
//   - Zero intermediate global DRAM round-trips for yraw or y_norm!
//   - Exact 0-bit diff vs unfused allreduce_hc + k_rmsnorm_5120 + fwht32_warp + act_quant!
template <bool HAD, bool kF32, bool kMixes>
__global__ void __launch_bounds__(640, 1)
    k_fused_ar_mhc_rmsnorm_quant(comm::DevChannel ch, const uint8_t* __restrict__ part, int R,
                                 const float* __restrict__ chunks, int nchunks, const float* __restrict__ scale,
                                 const float* __restrict__ base, const uint16_t* res, float* pre, float* post,
                                 float* comb, const uint16_t* __restrict__ norm_w, float eps, uint16_t* stream,
                                 uint8_t* __restrict__ xq, uint8_t* __restrict__ xs, uint16_t* __restrict__ y_norm,
                                 uint16_t* __restrict__ yraw, uint16_t* __restrict__ sub) {
  __shared__ float s_mhc[24];     // [0..3]: post, [4..19]: comb, [20..23]: pre
  __shared__ float s_red[10];     // 10-warp RMSNorm reduction (exact k_rmsnorm_5120 parity)
  __shared__ uint4 s_yv_hi[320];  // 5 KB SMEM (reused as float[320] for kF32 ss parity)
  constexpr int ES = kF32 ? 4 : 2;
  const int r = (int)blockIdx.x;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

  // Preload static gamma weights (and Sinkhorn weights for kMixes) before PDL wait.
  float sc = 0.f, bs = 0.f;
  if constexpr (kMixes) {
    if (r == 0 && warp < R) {
      sc = attn::hc_lane_scale(scale, lane);
      bs = attn::hc_lane_base(base, lane);
    }
  }
  uint4 w_bf{};
  uint2 w_f0{}, w_f1{};
  if constexpr (kF32) {
    w_f0 = *reinterpret_cast<const uint2*>(norm_w + 4 * tid);
    w_f1 = *reinterpret_cast<const uint2*>(norm_w + 2560 + 4 * tid);
  } else {
    w_bf = *reinterpret_cast<const uint4*>(norm_w + 8 * tid);
  }

  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if constexpr (kF32) {
    const size_t off0 = ((size_t)r * kDim + 4 * tid) * 4;
    const size_t off1 = ((size_t)r * kDim + 2560 + 4 * tid) * 4;
    *reinterpret_cast<uint4*>(sb + off0) = *reinterpret_cast<const uint4*>(part + off0);
    *reinterpret_cast<uint4*>(sb + off1) = *reinterpret_cast<const uint4*>(part + off1);
  } else {
    const size_t off0 = ((size_t)r * kDim + 8 * tid) * 2;
    *reinterpret_cast<uint4*>(sb + off0) = *reinterpret_cast<const uint4*>(part + off0);
  }
  const size_t moff = (size_t)R * kDim * ES;
  if constexpr (kMixes) {
    if (tid < 25)
      reinterpret_cast<float*>(sb + moff)[r * kMixStride + tid] = chunk_sum(chunks, nchunks, R, r, tid);
  }
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();

  // Overlap ALL residual stream & mHC coefficient preloads (both halves for kF32!) with collective flight.
  const uint16_t* res_r = res + (size_t)r * kHcDim;
  uint4 rx0_bf{}, rx1_bf{}, rx2_bf{}, rx3_bf{};
  uint2 rx0_f0{}, rx1_f0{}, rx2_f0{}, rx3_f0{};
  uint2 rx0_f1{}, rx1_f1{}, rx2_f1{}, rx3_f1{};
  if constexpr (kF32) {
    rx0_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)0 * kDim + 4 * tid);
    rx1_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)1 * kDim + 4 * tid);
    rx2_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)2 * kDim + 4 * tid);
    rx3_f0 = *reinterpret_cast<const uint2*>(res_r + (size_t)3 * kDim + 4 * tid);
    rx0_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)0 * kDim + 2560 + 4 * tid);
    rx1_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)1 * kDim + 2560 + 4 * tid);
    rx2_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)2 * kDim + 2560 + 4 * tid);
    rx3_f1 = *reinterpret_cast<const uint2*>(res_r + (size_t)3 * kDim + 2560 + 4 * tid);
  } else {
    rx0_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)0 * kDim + 8 * tid);
    rx1_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)1 * kDim + 8 * tid);
    rx2_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)2 * kDim + 8 * tid);
    rx3_bf = *reinterpret_cast<const uint4*>(res_r + (size_t)3 * kDim + 8 * tid);
  }
  if constexpr (!kMixes) {
    if (tid < 4) s_mhc[tid] = post[r * 4 + tid];
    else if (tid < 20) s_mhc[tid] = comb[r * 16 + (tid - 4)];
    else if (tid < 24) s_mhc[tid] = pre[r * 4 + (tid - 20)];
  }

  if constexpr (kMixes) {
    comm::wait_all(ch, s, [&] {
      if (warp >= R) return;
      float mv = 0.f;
      if (lane < 25) {
        const size_t o = moff + ((size_t)warp * kMixStride + lane) * 4;
        mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
        for (int k = 1; k < kRanks; ++k)
          mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
      }
      const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
      if (lane < kHc) pre[warp * kHc + lane] = m;
      else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
      else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
    });
    if (tid < 4) s_mhc[tid] = __ldcg(post + r * 4 + tid);
    else if (tid < 20) s_mhc[tid] = __ldcg(comb + r * 16 + (tid - 4));
    else if (tid < 24) s_mhc[tid] = __ldcg(pre + r * 4 + (tid - 20));
    __syncthreads();
  } else {
    comm::wait_all(ch, s);
  }

  uint16_t* stream_r = stream + (size_t)r * kHcDim;
  if constexpr (kF32) {
    // Issue ALL 8 uncached host-ring ld.global.cv loads up front (8x host MLP!), then sum in exact rank order 0..3!
    const size_t off0 = ((size_t)r * kDim + 4 * tid) * 4;
    const size_t off1 = ((size_t)r * kDim + 2560 + 4 * tid) * 4;
    const int sl = comm::slot(s);
    const uint4 p00 = comm::ld_cv16(ch.src[sl][0] + off0);
    const uint4 p01 = comm::ld_cv16(ch.src[sl][1] + off0);
    const uint4 p02 = comm::ld_cv16(ch.src[sl][2] + off0);
    const uint4 p03 = comm::ld_cv16(ch.src[sl][3] + off0);
    const uint4 p10 = comm::ld_cv16(ch.src[sl][0] + off1);
    const uint4 p11 = comm::ld_cv16(ch.src[sl][1] + off1);
    const uint4 p12 = comm::ld_cv16(ch.src[sl][2] + off1);
    const uint4 p13 = comm::ld_cv16(ch.src[sl][3] + off1);
    auto sum4_v = [](uint4 v0, uint4 v1, uint4 v2, uint4 v3) -> uint2 {
      float x = __uint_as_float(v0.x) + __uint_as_float(v1.x) + __uint_as_float(v2.x) + __uint_as_float(v3.x);
      float y = __uint_as_float(v0.y) + __uint_as_float(v1.y) + __uint_as_float(v2.y) + __uint_as_float(v3.y);
      float z = __uint_as_float(v0.z) + __uint_as_float(v1.z) + __uint_as_float(v2.z) + __uint_as_float(v3.z);
      float w = __uint_as_float(v0.w) + __uint_as_float(v1.w) + __uint_as_float(v2.w) + __uint_as_float(v3.w);
      return make_uint2((uint32_t)f2bf(x) | ((uint32_t)f2bf(y) << 16),
                        (uint32_t)f2bf(z) | ((uint32_t)f2bf(w) << 16));
    };
    const uint2 sv0 = sum4_v(p00, p01, p02, p03);
    const uint2 sv1 = sum4_v(p10, p11, p12, p13);
    comm::finish_grid(ch, s);
    if (sub) {
      *reinterpret_cast<uint2*>(sub + (size_t)r * kDim + 4 * tid) = sv0;
      *reinterpret_cast<uint2*>(sub + (size_t)r * kDim + 2560 + 4 * tid) = sv1;
    }
    const uint2 yv0 = w5g_hc_post_pre_u2(sv0, rx0_f0, rx1_f0, rx2_f0, rx3_f0, s_mhc, stream_r, 4 * tid);
    const uint2 yv1 = w5g_hc_post_pre_u2(sv1, rx0_f1, rx1_f1, rx2_f1, rx3_f1, s_mhc, stream_r, 2560 + 4 * tid);
    if (yraw) {
      *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + 4 * tid) = yv0;
      *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + 2560 + 4 * tid) = yv1;
    }

    // Exact 0-bit-diff reduction matching k_rmsnorm_5120 (2 barriers total, no 3rd barrier!).
    const uint32_t e45 = __shfl_down_sync(0xffffffffu, yv0.x, 1);
    const uint32_t e67 = __shfl_down_sync(0xffffffffu, yv0.y, 1);
    const uint32_t f45 = __shfl_down_sync(0xffffffffu, yv1.x, 1);
    const uint32_t f67 = __shfl_down_sync(0xffffffffu, yv1.y, 1);
    float* s_ss_t = reinterpret_cast<float*>(s_yv_hi);
    if ((lane & 1) == 0) {
      float ss = 0.f;
      w5g_acc8_ss(make_uint4(yv0.x, yv0.y, e45, e67), ss);
      w5g_acc8_ss(make_uint4(yv1.x, yv1.y, f45, f67), ss);
      s_ss_t[tid >> 1] = ss;
    }
    __syncthreads();
    if (tid < 320) {
      const float ws = dsk::warp_sum(s_ss_t[tid]);
      if (lane == 0) s_red[warp] = ws;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += s_red[i];
    const float inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);

    w5g_emit4_norm_quant<HAD>((size_t)r, yv0, w_f0, 4 * tid, inv_rms, y_norm, xq, xs, lane, true);
    w5g_emit4_norm_quant<HAD>((size_t)r, yv1, w_f1, 2560 + 4 * tid, inv_rms, y_norm, xq, xs, lane, true);
  } else {
    const size_t off0 = ((size_t)r * kDim + 8 * tid) * 2;
    float f[8];
    comm::sum8_bf16(ch, s, off0, f);
    comm::finish_grid(ch, s);
    const uint4 sv = make_uint4((uint32_t)f2bf(f[0]) | ((uint32_t)f2bf(f[1]) << 16),
                                (uint32_t)f2bf(f[2]) | ((uint32_t)f2bf(f[3]) << 16),
                                (uint32_t)f2bf(f[4]) | ((uint32_t)f2bf(f[5]) << 16),
                                (uint32_t)f2bf(f[6]) | ((uint32_t)f2bf(f[7]) << 16));
    if (sub) *reinterpret_cast<uint4*>(sub + (size_t)r * kDim + 8 * tid) = sv;
    const uint4 yv = w5g_hc_post_pre_u4(sv, rx0_bf, rx1_bf, rx2_bf, rx3_bf, s_mhc, stream_r, 8 * tid);
    if (yraw) *reinterpret_cast<uint4*>(yraw + (size_t)r * kDim + 8 * tid) = yv;

    // Exact 0-bit-diff reduction matching k_rmsnorm_5120 (2 barriers total, no 3rd barrier!).
    if (tid >= 320) s_yv_hi[tid - 320] = yv;
    __syncthreads();
    if (tid < 320) {
      float ss = 0.f;
      w5g_acc8_ss(yv, ss);
      w5g_acc8_ss(s_yv_hi[tid], ss);
      ss = dsk::warp_sum(ss);
      if (lane == 0) s_red[warp] = ss;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += s_red[i];
    const float inv_rms = rsqrtf(tot * (1.0f / (float)kDim) + eps);

    w5g_emit8_norm_quant<HAD>((size_t)r, yv, w_bf, 8 * tid, inv_rms, y_norm, xq, xs, lane, true);
  }
}

// Standalone RMSNorm(5120) + optional H_32 + MXFP8 quant (unfused reference / fallback path).
template <bool HAD>
__global__ void __launch_bounds__(w5g::kFusedThreads)
    k_rmsnorm_5120_had_quant(const uint16_t* __restrict__ x, const uint16_t* __restrict__ norm_w, int M, float eps,
                             uint16_t* __restrict__ y_norm, uint8_t* __restrict__ xq, uint8_t* __restrict__ xs) {
  __shared__ float s_red[10];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c0 = tid, c1 = tid + 320;
  const uint4 w0 = *reinterpret_cast<const uint4*>(norm_w + 8 * c0);
  const uint4 w1 = *reinterpret_cast<const uint4*>(norm_w + 8 * c1);
  wait_prev();
  launch_dependents();
  const size_t r = blockIdx.x;
  if (r >= (size_t)M) return;
  const uint4 v0 = *reinterpret_cast<const uint4*>(x + r * kDim + 8 * c0);
  const uint4 v1 = *reinterpret_cast<const uint4*>(x + r * kDim + 8 * c1);
  float ss = 0.f;
  w5g_acc8_ss(v0, ss);
  w5g_acc8_ss(v1, ss);
  ss = dsk::warp_sum(ss);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += s_red[i];
    s_red[0] = rsqrtf(tot * (1.0f / (float)kDim) + eps);
  }
  __syncthreads();
  const float inv_rms = s_red[0];
  w5g_emit8_norm_quant<HAD>(r, v0, w0, 8 * c0, inv_rms, y_norm, xq, xs, lane, true);
  w5g_emit8_norm_quant<HAD>(r, v1, w1, 8 * c1, inv_rms, y_norm, xq, xs, lane, true);
}

bf16* w5g_unfused_yraw_scratch(int R) {
  static bf16* buf = nullptr;
  static int cap_rows = 0;
  if (R > cap_rows) {
    if (buf) CUDA_CHECK(cudaFree(buf));
    cap_rows = std::max(R, kDecodeRows);
    CUDA_CHECK(cudaMalloc(&buf, (size_t)cap_rows * kDim * sizeof(bf16)));
  }
  return buf;
}

template <bool kF32, bool kMixes>
void launch_fused_ar_mhc_rmsnorm_quant(const comm::DevChannel& ch, const void* part, int R, const float* chunks,
                                       int nchunks, const float* scale, const float* base, const bf16* res, float* pre,
                                       float* post, float* comb, const bf16* norm_w, float eps, bool hadamard,
                                       bf16* stream, uint8_t* xq, uint8_t* xs, bf16* y_norm_opt, bf16* yraw_opt,
                                       bf16* sub_opt, cudaStream_t s) {
  const size_t bytes = (size_t)R * kDim * (kF32 ? 4 : 2) + (kMixes ? (size_t)R * kMixStride * 4 : 0);
  const bool wide_route = !kMixes && R > kLowRows && fused_ar_mhc_wide_enabled();
  if (R < 1 || R > kMaxRows || (!wide_route && bytes > ch.cap) || (kMixes && (nchunks < 1 || nchunks > kMaxChunks)))
    die("allreduce_hc_rmsnorm_quant: %d rows, %d chunks, %zu bytes (cap %u)", R, nchunks, bytes, ch.cap);
  if (!norm_w) {
    if (wide_route)
      allreduce_bulk_hc(ch, part, kF32, false, R, res, post, comb, pre, stream, yraw_opt, sub_opt, s);
    else
      launch_allreduce_hc<kF32, kMixes>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw_opt,
                                        sub_opt, s);
    return;
  }
  if (wide_route) {
    allreduce_bulk_hc_rmsnorm_quant(ch, part, kF32, false, R, res, post, comb, pre, norm_w, eps, hadamard, stream, xq,
                                    xs, y_norm_opt, yraw_opt, sub_opt, s);
    return;
  }
  if (fused_ar_mhc_enabled() && R <= kLowRows) {
    auto fn = hadamard ? k_fused_ar_mhc_rmsnorm_quant<true, kF32, kMixes>
                       : k_fused_ar_mhc_rmsnorm_quant<false, kF32, kMixes>;
    attn::launch(fn, dim3(R), dim3(640), 0, s, true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale,
                 base, reinterpret_cast<const uint16_t*>(res), pre, post, comb,
                 reinterpret_cast<const uint16_t*>(norm_w), eps, reinterpret_cast<uint16_t*>(stream), xq, xs,
                 reinterpret_cast<uint16_t*>(y_norm_opt), reinterpret_cast<uint16_t*>(yraw_opt),
                 reinterpret_cast<uint16_t*>(sub_opt));
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  // Exact unfused fallback (DSGB10_FUSED_AR_MHC=0 or R > kLowRows).
  bf16* yraw_tmp = yraw_opt ? yraw_opt : (y_norm_opt ? y_norm_opt : w5g_unfused_yraw_scratch(R));
  launch_allreduce_hc<kF32, kMixes>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw_tmp,
                                    sub_opt, s);
  rmsnorm_5120_had_quant(yraw_tmp, norm_w, R, eps, hadamard, y_norm_opt, xq, xs, s);
}

}  // namespace

bool fused_ar_mhc_enabled() {
  if (g_w5g_fused_override >= 0) return g_w5g_fused_override != 0;
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_FUSED_AR_MHC");
    return !e || std::atoi(e) != 0;
  }();
  return on;
}

void set_fused_ar_mhc_override(int mode) { g_w5g_fused_override = mode; }

bool fused_ar_mhc_wide_enabled() {
  if (!fused_ar_mhc_enabled()) return false;
  if (g_w5g_fused_wide_override >= 0) return g_w5g_fused_wide_override != 0;
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_FUSED_AR_MHC_WIDE");
    return !e || std::atoi(e) != 0;
  }();
  return on;
}

void set_fused_ar_mhc_wide_override(int mode) { g_w5g_fused_wide_override = mode; }

void allreduce_bulk_hc_rmsnorm_quant(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R,
                                     const __nv_bfloat16* res, const float* post, const float* comb, const float* pre,
                                     const __nv_bfloat16* norm_w, float eps, bool hadamard, __nv_bfloat16* stream,
                                     uint8_t* xq, uint8_t* xs, __nv_bfloat16* y_norm_opt, __nv_bfloat16* yraw_opt,
                                     __nv_bfloat16* sub_opt, cudaStream_t s) {
  if (R < 1 || R > kMaxRows) die("allreduce_bulk_hc_rmsnorm_quant: %d rows", R);
  if (!norm_w) {
    allreduce_bulk_hc(ch, part, f32, bf16_wire, R, res, post, comb, pre, stream, yraw_opt, sub_opt, s);
    return;
  }
  const bool wire_bf16 = !f32 || bf16_wire;
  const uint32_t row_bytes = (uint32_t)kDim * (wire_bf16 ? 2u : 4u);
  if (fused_ar_mhc_wide_enabled() && ch.cap >= row_bytes) {
    static const int blocks = [] {
      int b = getenv("DSGB10_WIDE_AR_BLOCKS") ? atoi(getenv("DSGB10_WIDE_AR_BLOCKS")) : 32;
      return b < 1 ? 1 : b > 48 ? 48 : b;
    }();
    const uint32_t chunk =
        (ch.cap >= 4u * row_bytes) ? (ch.cap / (4u * row_bytes)) * (4u * row_bytes) : (ch.cap / row_bytes) * row_bytes;
    const size_t nbytes = (size_t)R * (size_t)row_bytes;
    const uint8_t* p = static_cast<const uint8_t*>(part);
    const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
    const uint16_t* nw = reinterpret_cast<const uint16_t*>(norm_w);
    uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
    uint16_t* yn_o = reinterpret_cast<uint16_t*>(y_norm_opt);
    uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw_opt);
    uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub_opt);
    const int launch_b = std::min(blocks, 48);
    if (!f32) {
      auto fn = hadamard ? k_fused_wide_ar_mhc_rmsnorm_quant<true, false, true>
                         : k_fused_wide_ar_mhc_rmsnorm_quant<false, false, true>;
      fn<<<launch_b, 640, 0, s>>>(ch, p, nbytes, chunk, r, post, comb, pre, nw, eps, st_o, xq, xs, yn_o, yr_o, sb_o);
    } else if (bf16_wire) {
      auto fn = hadamard ? k_fused_wide_ar_mhc_rmsnorm_quant<true, true, true>
                         : k_fused_wide_ar_mhc_rmsnorm_quant<false, true, true>;
      fn<<<launch_b, 640, 0, s>>>(ch, p, nbytes, chunk, r, post, comb, pre, nw, eps, st_o, xq, xs, yn_o, yr_o, sb_o);
    } else {
      auto fn = hadamard ? k_fused_wide_ar_mhc_rmsnorm_quant<true, true, false>
                         : k_fused_wide_ar_mhc_rmsnorm_quant<false, true, false>;
      fn<<<launch_b, 640, 0, s>>>(ch, p, nbytes, chunk, r, post, comb, pre, nw, eps, st_o, xq, xs, yn_o, yr_o, sb_o);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  bf16* yraw_tmp = yraw_opt ? yraw_opt : (y_norm_opt ? y_norm_opt : w5g_unfused_yraw_scratch(R));
  allreduce_bulk_hc(ch, part, f32, bf16_wire, R, res, post, comb, pre, stream, yraw_tmp, sub_opt, s);
  rmsnorm_5120_had_quant(yraw_tmp, norm_w, R, eps, hadamard, y_norm_opt, xq, xs, s);
}

void rmsnorm_5120_had_quant(const __nv_bfloat16* yraw, const __nv_bfloat16* norm_w, int R, float eps, bool hadamard,
                            __nv_bfloat16* y_norm_opt, uint8_t* xq, uint8_t* xs, cudaStream_t s) {
  if (R < 1 || R > kMaxRows) die("rmsnorm_5120_had_quant: %d rows", R);
  auto fn = hadamard ? k_rmsnorm_5120_had_quant<true> : k_rmsnorm_5120_had_quant<false>;
  attn::launch(fn, dim3(R), dim3(w5g::kFusedThreads), 0, s, true, reinterpret_cast<const uint16_t*>(yraw),
               reinterpret_cast<const uint16_t*>(norm_w), R, eps, reinterpret_cast<uint16_t*>(y_norm_opt), xq, xs);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_hc_rmsnorm_quant(const comm::DevChannel& ch, const void* part, bool f32, int R,
                                const __nv_bfloat16* res, const float* post, const float* comb, const float* pre,
                                const __nv_bfloat16* norm_w, float eps, bool hadamard, __nv_bfloat16* stream,
                                uint8_t* xq, uint8_t* xs, __nv_bfloat16* y_norm_opt, __nv_bfloat16* yraw_opt,
                                __nv_bfloat16* sub_opt, cudaStream_t s) {
  float *pr = const_cast<float*>(pre), *po = const_cast<float*>(post), *cb = const_cast<float*>(comb);
  if (f32)
    launch_fused_ar_mhc_rmsnorm_quant<true, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, norm_w,
                                                   eps, hadamard, stream, xq, xs, y_norm_opt, yraw_opt, sub_opt, s);
  else
    launch_fused_ar_mhc_rmsnorm_quant<false, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, norm_w,
                                                    eps, hadamard, stream, xq, xs, y_norm_opt, yraw_opt, sub_opt, s);
}

void allreduce_hc_mix_rmsnorm_quant(const comm::DevChannel& ch, const void* part, bool f32, int R,
                                    const float* chunks, int nchunks, const float* scale, const float* base,
                                    const __nv_bfloat16* res, float* pre, float* post, float* comb,
                                    const __nv_bfloat16* norm_w, float eps, bool hadamard, __nv_bfloat16* stream,
                                    uint8_t* xq, uint8_t* xs, __nv_bfloat16* y_norm_opt, __nv_bfloat16* yraw_opt,
                                    __nv_bfloat16* sub_opt, cudaStream_t s) {
  if (f32)
    launch_fused_ar_mhc_rmsnorm_quant<true, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb,
                                                  norm_w, eps, hadamard, stream, xq, xs, y_norm_opt, yraw_opt, sub_opt,
                                                  s);
  else
    launch_fused_ar_mhc_rmsnorm_quant<false, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb,
                                                   norm_w, eps, hadamard, stream, xq, xs, y_norm_opt, yraw_opt, sub_opt,
                                                   s);
}

}  // namespace model::ops
