// Wave 5 Phase G:
//   1. Fused Persistent AllReduce-Sum + mHC (hc_post/hc_comb/hc_pre) + RMSNorm + MXFP8/H_32
//      Activation Quant for low-row decode (M <= kLowRows = 8, DSGB10_FUSED_AR_MHC=1 default).
//   2. Speculative k+1 Sparse KV-Page L2 Prefetch for 128K-1M decode
//      (DSGB10_KV_L2_PREFETCH=1 default, 100% lossless pure cache hint).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace comm {
struct DevChannel;
}

namespace attn {
struct Compressed;
}

namespace w5g {

// ---- Shared Constants ----
inline constexpr int kLowRows = 8;
inline constexpr int kDim = 5120;
inline constexpr int kHc = 4;
inline constexpr int kHcDim = kHc * kDim;
inline constexpr int kFusedThreads = 320;  // 10 warps for standalone k_rmsnorm_5120_had_quant

#ifdef __CUDACC__
// Oct-wide exact 32-point orthonormal FWHT: 8 consecutive lanes (lane & 7) hold 4 contiguous elements each.
// Bit-identical butterfly stage order (bits 0, 1 local; bits 2, 3, 4 via shfl_xor 1, 2, 4) to fwht32_warp.
__device__ __forceinline__ void fwht32_oct4(float (&f)[4]) {
  constexpr float kInvSqrt32 = 0.17677669529663688f;
  {
    float a = f[0], b = f[1];
    f[0] = a + b;
    f[1] = a - b;
    a = f[2];
    b = f[3];
    f[2] = a + b;
    f[3] = a - b;
  }
  {
    float a = f[0], b = f[2];
    f[0] = a + b;
    f[2] = a - b;
    a = f[1];
    b = f[3];
    f[1] = a + b;
    f[3] = a - b;
  }
  const int lane = threadIdx.x & 31;
  const bool b2 = (lane & 1) != 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float o = __shfl_xor_sync(0xffffffffu, f[i], 1);
    f[i] = b2 ? (o - f[i]) : (f[i] + o);
  }
  const bool b3 = (lane & 2) != 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float o = __shfl_xor_sync(0xffffffffu, f[i], 2);
    f[i] = b3 ? (o - f[i]) : (f[i] + o);
  }
  const bool b4 = (lane & 4) != 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float o = __shfl_xor_sync(0xffffffffu, f[i], 4);
    f[i] = (b4 ? (o - f[i]) : (f[i] + o)) * kInvSqrt32;
  }
}
#endif

// ---- Speculative k+1 Sparse KV-Page L2 Prefetch Constants & PODs ----
inline constexpr int kKvPrefetchMinLen = 16384;  // trigger threshold (tokens)
inline constexpr int kKvPrevTopK = 256;          // bounded top-256 block indices per (layer, slot)
inline constexpr int kKvMaxLayers = 16;          // bounded tracked (ckv, topk) layers (DeepSeek V4.1 has 8 idx slots)
inline constexpr int kKvMaxSlots = 256;          // bounded session units (matches model::kMaxUnits=256)
inline constexpr int kCkvEntryBytes = 256;       // kHead/2 = 256 B e2m1 compressed KV entry
inline constexpr int kCscEntryBytes = 32;        // kHead/16 = 32 B e4m3 scale entry

// Per-(layer, slot) metadata in GPU memory (16 B aligned).
// Total ring VRAM across all 16 layers x 256 slots = 4.06 MiB fixed (~16 KB per active slot across all 16 layers).
struct alignas(16) W5gKvSlotMeta {
  int32_t count;          // valid indices stored in prev_topk[layer][slot][0..count) (0..256)
  int32_t last_pos;       // token position when recorded; cur_pos < last_pos => slot reset/recycled
  int32_t block_entries;  // compressed entries per stored index (1 or 8)
  uint32_t epoch;         // must match layer_epoch; incremented on reset/rebind for O(1) invalidation
};
static_assert(sizeof(W5gKvSlotMeta) == 16, "W5gKvSlotMeta must be 16 bytes");

// POD argument block passed by value to k_kv_page_l2_prefetch (kernels/l2pf.cu).
struct W5gKvPrefetchArgs {
  const uint8_t* ckv_kv;        // Compressed::kv base pointer
  const uint8_t* ckv_sc;        // Compressed::sc base pointer
  size_t kv_stride;             // Compressed::kv_stride (bytes between slots)
  size_t sc_stride;             // Compressed::sc_stride (bytes between slots)
  int ckv_cap;                  // Compressed::cap (max valid compressed entries per slot)
  int max_slots;                // upper bound on valid slot id (<= kKvMaxSlots)
  const int* slot;              // device [rows] slot ids (nullptr => slot 0)
  const int* pos;               // device [rows] token positions (kv_len check: pos[r] >= 16384)
  int rows;                     // query rows in this launch
  int ratio;                    // compression ratio (1 or 2; <= 1 clamps by min(ckv_cap, pos+1))
  // Optional explicit block list (if non-null, prefetches from prev_blocks instead of ring):
  const int* prev_blocks;       // device [rows][prev_stride]
  int prev_stride;              // stride between rows in prev_blocks
  int prev_count;               // number of indices per row (<= kKvPrevTopK)
  int block_entries;            // entries per block (1..8)
  // Bounded per-(layer, slot) ring buffers:
  int32_t* ring_idx;            // [kKvMaxLayers][kKvMaxSlots][kKvPrevTopK]
  W5gKvSlotMeta* ring_meta;     // [kKvMaxLayers][kKvMaxSlots]
  int layer_id;                 // [0, kKvMaxLayers)
  uint32_t layer_epoch;         // active valid epoch for layer_id
  // Optional current-step topk/pool to record into ring for step k+1:
  const int* cur_topk;          // device [rows][cur_kmax] (nullptr => prefetch-only)
  int cur_kmax;                 // elements per row in cur_topk
  int cur_is_blocks;            // 0 = entry indices (dedup to 8-entry blocks if > 256); 1 = 8-entry block indices
  int do_prefetch;              // 1 = run Phase A prefetch; 0 = record-only
};

#ifdef __CUDACC__
// Pure L2 cache hint: never modifies architectural state or output bits.
__device__ __forceinline__ void prefetch_l2_line(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
#endif

}  // namespace w5g

// Strong definition in engine/kernels/l2pf.cu; weak declaration elsewhere so standalone dsattn
// targets (e.g. attn_tests, wave2_invariants_test) link cleanly without circular dependencies.
#ifdef W5G_DEFINE_STRONG_L2PF_HOOK
extern "C" void w5g_l2pf_kv_pages_impl(const w5g::W5gKvPrefetchArgs* args, int pdl, cudaStream_t s);
#else
extern "C" void w5g_l2pf_kv_pages_impl(const w5g::W5gKvPrefetchArgs* args, int pdl, cudaStream_t s)
    __attribute__((weak));
#endif

// ---- Deliverable 1: Fused AllReduce + mHC + RMSNorm + MXFP8/H_32 Quant (implemented in model/fused.cu) ----
namespace model::ops {

// DSGB10_FUSED_AR_MHC (default 1): enable single-launch fused kernel for M <= kLowRows (8).
bool fused_ar_mhc_enabled();
// Runtime override for testing (-1 = env var DSGB10_FUSED_AR_MHC, 0 = unfused, 1 = fused).
void set_fused_ar_mhc_override(int mode);
// DSGB10_FUSED_AR_MHC_WIDE (default ON when DSGB10_FUSED_AR_MHC=1): fuse wide R=9..896 bulk AR + mHC + RMSNorm + quant.
bool fused_ar_mhc_wide_enabled();
void set_fused_ar_mhc_wide_override(int mode);

// Safe GB10 L2 persistence budget computation (strictly below persist_max - margin and respecting free VRAM).
inline size_t l2_pin_budget_bytes(size_t requested_bytes, size_t persist_max, size_t max_win, size_t free_vram,
                                  size_t persist_margin = (1u << 20), size_t vram_margin = (256u << 20)) {
  if (requested_bytes == 0 || persist_max == 0 || max_win == 0) return 0;
  const size_t cap = persist_max < max_win ? persist_max : max_win;
  const size_t safe_cap = cap > persist_margin ? (cap - persist_margin) : 0;
  size_t b = requested_bytes < safe_cap ? requested_bytes : safe_cap;
  if (free_vram > 0) {
    const size_t vcap = free_vram > vram_margin ? (free_vram - vram_margin) : 0;
    if (b > vcap) b = vcap;
  }
  return b;
}

// Single-launch fused AllReduce-Sum + mHC (hc_post/hc_comb/hc_pre) + RMSNorm + MXFP8/H_32 quant.
// Supports in-place stream == res. Zero intermediate DRAM roundtrips for yraw or y_norm when optional ptrs are null.
void allreduce_hc_rmsnorm_quant(const comm::DevChannel& ch, const void* part, bool f32, int R,
                                const __nv_bfloat16* res, const float* post, const float* comb, const float* pre,
                                const __nv_bfloat16* norm_w, float eps, bool hadamard, __nv_bfloat16* stream,
                                uint8_t* xq, uint8_t* xs, __nv_bfloat16* y_norm_opt, __nv_bfloat16* yraw_opt,
                                __nv_bfloat16* sub_opt, cudaStream_t s);

// Same with mHC mix partials riding the same ring collective (kMixes=true).
void allreduce_hc_mix_rmsnorm_quant(const comm::DevChannel& ch, const void* part, bool f32, int R,
                                    const float* chunks, int nchunks, const float* scale, const float* base,
                                    const __nv_bfloat16* res, float* pre, float* post, float* comb,
                                    const __nv_bfloat16* norm_w, float eps, bool hadamard, __nv_bfloat16* stream,
                                    uint8_t* xq, uint8_t* xs, __nv_bfloat16* y_norm_opt, __nv_bfloat16* yraw_opt,
                                    __nv_bfloat16* sub_opt, cudaStream_t s);

// Wide bulk AllReduce + mHC + RMSNorm(5120) + optional H_32 + MXFP8 quant for R = 1..896 (target R = 9..896).
// Supports FP32/BF16 input and FP32/BF16 wire; eliminates intermediate yraw/y_norm DRAM roundtrips when optional ptrs are null.
void allreduce_bulk_hc_rmsnorm_quant(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R,
                                     const __nv_bfloat16* res, const float* post, const float* comb, const float* pre,
                                     const __nv_bfloat16* norm_w, float eps, bool hadamard, __nv_bfloat16* stream,
                                     uint8_t* xq, uint8_t* xs, __nv_bfloat16* y_norm_opt, __nv_bfloat16* yraw_opt,
                                     __nv_bfloat16* sub_opt, cudaStream_t s);

// Unfused reference RMSNorm(5120) + optional exact H_32 (fwht32_quad8) + MXFP8 quant.
void rmsnorm_5120_had_quant(const __nv_bfloat16* yraw, const __nv_bfloat16* norm_w, int R, float eps, bool hadamard,
                            __nv_bfloat16* y_norm_opt, uint8_t* xq, uint8_t* xs, cudaStream_t s);

}  // namespace model::ops

// ---- Deliverable 2: Speculative k+1 Sparse KV-Page L2 Prefetch (l2pf.cu + indexer.cu + sparse_attn.cu) ----
namespace dsk {

// DSGB10_KV_L2_PREFETCH (default 1): enable speculative k+1 sparse KV-page L2 prefetch for kv_len >= 16384.
bool kv_l2_prefetch_enabled();
// Runtime override for testing (-1 = env var DSGB10_KV_L2_PREFETCH, 0 = off, 1 = on).
void set_kv_l2_prefetch_override(int mode);

// Direct launch of k_kv_page_l2_prefetch (explicit block list or ring-backed), async on stream s.
void kv_page_l2_prefetch(const w5g::W5gKvPrefetchArgs& args, bool pdl, cudaStream_t s);

}  // namespace dsk

namespace attn {

// Env var query & test override inside dsattn (reads DSGB10_KV_L2_PREFETCH, default 1).
bool w5g_kv_prefetch_enabled();
void w5g_set_kv_prefetch_override(int mode);

// Optional explicit binding of a live Compressed KV table to an indexer topk buffer pointer,
// allowing index_dense / index_dense_blocks to trigger k+1 L2 prefetch while the indexer runs!
// Call w5g_kv_prefetch_unbind_layer(topk_ptr) before freeing ckv buffers.
int w5g_kv_prefetch_bind_layer(const int* topk_ptr, const Compressed& ckv, int ratio, cudaStream_t s = nullptr);
void w5g_kv_prefetch_unbind_layer(const int* topk_ptr);

// Reset all tracked layers or a single session slot (for slot recycle / adversarial reset testing).
void w5g_kv_prefetch_reset_all();
void w5g_kv_prefetch_reset_slot(int slot, cudaStream_t s = nullptr);

// Internal cross-TU helpers within libdsattn.a (defined in indexer.cu, used by sparse_attn.cu).
int w5g_kv_ring_prepare_sparse_attn(const Compressed& ckv, const int* topk_ptr, int rows, bool& out_already_prefetched,
                                    uint32_t& out_epoch, int32_t*& out_idx, w5g::W5gKvSlotMeta*& out_meta,
                                    int& out_ratio, cudaStream_t s);

}  // namespace attn
