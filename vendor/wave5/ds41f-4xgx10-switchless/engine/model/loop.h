#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace model {
namespace loop {

using bf16 = __nv_bfloat16;

struct EntryW {
  float* gs = nullptr;   // [4, 5120] fp32
  float* gm = nullptr;   // [4, 5120] fp32
  float* a_t = nullptr;  // [entry_rank, 10240] fp32 (transposed from [10240, entry_rank])
  float* b = nullptr;    // [entry_rank, 5120] fp32
  bool is_zero = true;
};

struct LoraPair {
  float* a_t = nullptr;  // [rank, in_dim] fp32 (transposed from [in_dim, rank])
  float* b = nullptr;    // [rank, out_dim] fp32 (pre-multiplied by lora_scale)
  int in_dim = 0;
  int out_dim = 0;
  int rank = 0;
  bool is_zero = true;
};

struct GroupedLoraPair {
  float* a_t = nullptr;  // [groups, rank, in_dim] fp32
  float* b = nullptr;    // [groups, rank, out_dim] fp32 (pre-multiplied by lora_scale)
  int groups = 0;
  int in_dim = 0;
  int out_dim = 0;
  int rank = 0;
  bool is_zero = true;
};

struct LayerLoRA {
  LoraPair wq_a, wq_b, wkv, wo_b, sh_w1, sh_w3, sh_w2;
  GroupedLoraPair wo_a;
  bool is_zero = true;
};

constexpr int kCoreStart = 24;
constexpr int kCoreEnd = 36;
constexpr int kCoreLayers = kCoreEnd - kCoreStart;  // 12
constexpr int kCodaStart = 36;
constexpr int kCodaEnd = 40;
constexpr int kCodaLayers = kCodaEnd - kCodaStart;  // 4
constexpr int kMaxTrainedPasses = 4;
constexpr int kEntryChunkRows = 64;

struct State {
  bool loaded = false;
  bool zero_mode = false;
  bool anchor_only = false;
  bool delta_rms_match = false;
  int core_start = kCoreStart;
  int core_end = kCoreEnd;
  int trained_passes = 3;
  int entry_rank = 128;
  int lora_rank = 16;
  float lora_scale = 2.0f;
  float cd_omega = 0.0f;

  EntryW entries[kMaxTrainedPasses];   // index 1..trained_passes-1
  LayerLoRA core[kCoreLayers];         // layer 24..35
  LayerLoRA coda[kCodaLayers];         // layer 36..39

  // Scratch buffers (allocated lazily up to scratch_cap rows)
  int scratch_cap = 0;
  bf16* anchor_x = nullptr;      // [cap, 4, 5120]
  bf16* s_prev = nullptr;        // [cap, 4, 5120]
  float* anchor_pm = nullptr;    // [cap, 4]
  // Fixed-size entry chunk buffers (up to kEntryChunkRows rows per chunk)
  float* entry_pair = nullptr;   // [4 * chunk, 10240]
  float* entry_mid = nullptr;    // [4 * chunk, entry_rank]
  float* entry_delta = nullptr;  // [4 * chunk, 5120]
  float* entry_scale = nullptr;  // [4 * chunk]
  float* entry_rmsa = nullptr;   // [4 * chunk]
  // LoRA & shared-expert scratch (up to scratch_cap rows)
  float* lora_mid = nullptr;     // [cap, max(2, groups) * lora_rank]
  float* lora_mid_g = nullptr;   // [cap, lora_rank] (for prefill allgather)
  bf16* z_woa = nullptr;         // [cap, 2048]
  bf16* sh_g1 = nullptr;         // [cap, 576]
  bf16* sh_g3 = nullptr;         // [cap, 576]
  bf16* sh_act = nullptr;        // [cap, 576]
  uint8_t* sh_q = nullptr;       // [cap, 576]
  uint8_t* sh_s = nullptr;       // [cap, 18]

  const EntryW& entry_for_pass(int p) const {
    int slot = p < 1 ? 1 : (p >= trained_passes ? trained_passes - 1 : p);
    return entries[slot];
  }
  const LayerLoRA* active_lora(int L, int depth, int pass) const {
    if (!loaded || depth <= 1 || zero_mode) return nullptr;
    if (L >= core_start && L < core_end) {
      if (pass >= 1 && !core[L - core_start].is_zero) return &core[L - core_start];
      return nullptr;
    }
    if (L >= kCodaStart && L < kCodaEnd) {
      if (!coda[L - kCodaStart].is_zero) return &coda[L - kCodaStart];
      return nullptr;
    }
    return nullptr;
  }
};

// Load a sushi-dsv41-loop-v1 export directory (loop.json, entry.safetensors, core/, coda/)
// sharded for `rank` of `tp_size` (typically TP=4).
bool load(State& st, const char* dir, int rank, int tp_size);
void free_state(State& st);
void ensure_scratch(State& st, int max_rows);

// Exact WorkspaceEntry matching vllm_loop/dsv41_loop/math_ops.py::entry_apply.
void entry_apply(bf16* out, const bf16* anchor, const bf16* s, const EntryW& e, State& st, int R,
                 cudaStream_t stream);

// Exact LoopCD-Hidden matching vllm_loop/dsv41_loop/math_ops.py::loop_cd.
void loop_cd(bf16* out, const bf16* final_x, const bf16* ref_x, float omega, int R, cudaStream_t stream);

// Exact FP32-intermediate LoRA: y += bf16((x_f32 @ A) @ B_scaled).
void lora_add_bf16(bf16* y, const bf16* x, const LoraPair& lp, float* mid, int R, cudaStream_t stream);
void lora_proj_a(const bf16* x, const LoraPair& lp, float* mid, int R, cudaStream_t stream);
void lora_add_b_bf16(bf16* y, const float* mid, const LoraPair& lp, int R, cudaStream_t stream);

// Exact grouped wo_a LoRA: z [R, G, 1024] += bf16((o [R, G, 4096] @ A_g) @ B_g_scaled).
void grouped_woa_lora_add(bf16* z, const bf16* o, const GroupedLoraPair& lp, float* mid, int R,
                          cudaStream_t stream);

// Exact clamped SwiGLU matching kernels/moe.cu (up in [-10, 10], gate <= 10).
void swiglu_clamp_bf16(const bf16* g1, const bf16* g3, bf16* act, int n, cudaStream_t stream);

}  // namespace loop
}  // namespace model
