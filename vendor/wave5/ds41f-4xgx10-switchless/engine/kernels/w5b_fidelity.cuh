// Wave 5 Track B (Decode Fidelity): shared helpers and extended entry points for:
//   1. Boot-time MSE-optimal {e_max, e_max-1, e_max-2} ue8m0 scale search (DSGB10_FP4_MSE=1)
//   2. Parameter-free block-32 Walsh-Hadamard (H_32) decode MXFP4 rotation (DSGB10_DEC_HADAMARD)
//   3. Surgical per-layer exact-FP8 override mask parser (DSGB10_DEC_FP8_LAYERS)
//   4. MTP-confidence / high-entropy & structured-boundary exact MoE routing
//      (DSGB10_OEA_CONF_EXACT=1, DSGB10_OEA_CONF_THRESH=0.75, DSGB10_STRUCT_EXACT=1)
//   5. Opt-in zero-latency sampling upgrades: EDT, min_p, Target-vs-DSpark Contrastive Guidance
//   6. L2 cache persistence pinning via cudaAccessPolicyWindow (DSGB10_L2_PIN=1)
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/dsk.h"

namespace comm {
struct DevChannel;
}
namespace model::ops {
struct StepIn;
struct SampleOut;
struct SpecState;
}  // namespace model::ops

namespace dsk {

// ---- 1 & 2. Boot-Time MSE-Optimal MXFP4 + Parameter-Free Block-32 Walsh-Hadamard (H_32) ----

inline constexpr float kW5bInvSqrt32 = 0.17677669529663688f;  // 1 / sqrt(32)

// Exact 32-point orthonormal Walsh-Hadamard transform (H_32^T = H_32, H_32^2 = I_32) in place.
__host__ __device__ __forceinline__ void fwht32_inplace(float v[32]) {
#pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    for (int i = 0; i < 32; i += (step << 1)) {
      for (int j = 0; j < step; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) v[i] *= kW5bInvSqrt32;
}

#ifdef __CUDACC__
// Warp-wide exact 32-point orthonormal FWHT: 1 element per lane (5 shfl_xor_sync ops).
__device__ __forceinline__ float fwht32_warp(float v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, v, step);
    v = (lane & step) ? (o - v) : (v + o);
  }
  return v * kW5bInvSqrt32;
}

// Quad-wide exact 32-point orthonormal FWHT: 4 consecutive lanes (lane & 3) hold 8 contiguous elements each.
// Bit-identical butterfly stage order (bits 0, 1, 2 local; bits 3, 4 via shfl_xor 1, 2) to fwht32_warp.
__device__ __forceinline__ void fwht32_quad8(float (&f)[8]) {
  {
    float a, b;
    a = f[0]; b = f[1]; f[0] = a + b; f[1] = a - b;
    a = f[2]; b = f[3]; f[2] = a + b; f[3] = a - b;
    a = f[4]; b = f[5]; f[4] = a + b; f[5] = a - b;
    a = f[6]; b = f[7]; f[6] = a + b; f[7] = a - b;
  }
  {
    float a, b;
    a = f[0]; b = f[2]; f[0] = a + b; f[2] = a - b;
    a = f[1]; b = f[3]; f[1] = a + b; f[3] = a - b;
    a = f[4]; b = f[6]; f[4] = a + b; f[6] = a - b;
    a = f[5]; b = f[7]; f[5] = a + b; f[7] = a - b;
  }
  {
    float a, b;
    a = f[0]; b = f[4]; f[0] = a + b; f[4] = a - b;
    a = f[1]; b = f[5]; f[1] = a + b; f[5] = a - b;
    a = f[2]; b = f[6]; f[2] = a + b; f[6] = a - b;
    a = f[3]; b = f[7]; f[3] = a + b; f[7] = a - b;
  }
  const int lane = threadIdx.x & 31;
  const bool b3 = (lane & 1) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float o = __shfl_xor_sync(0xffffffffu, f[i], 1);
    f[i] = b3 ? (o - f[i]) : (f[i] + o);
  }
  const bool b4 = (lane & 2) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float o = __shfl_xor_sync(0xffffffffu, f[i], 2);
    f[i] = (b4 ? (o - f[i]) : (f[i] + o)) * kW5bInvSqrt32;
  }
}

// Pair-wide exact 32-point orthonormal FWHT: 2 consecutive lanes (lane & 1) hold 16 contiguous elements each.
// Bit-identical butterfly stage order (bits 0..3 local; bit 4 via shfl_xor 1) to fwht32_warp.
__device__ __forceinline__ void fwht32_pair16(float (&f)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i += 2) {
    const float a = f[i], b = f[i + 1];
    f[i] = a + b; f[i + 1] = a - b;
  }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    float a = f[i], b = f[i + 2]; f[i] = a + b; f[i + 2] = a - b;
    a = f[i + 1]; b = f[i + 3]; f[i + 1] = a + b; f[i + 3] = a - b;
  }
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = f[i + j], b = f[i + j + 4];
      f[i + j] = a + b; f[i + j + 4] = a - b;
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float a = f[j], b = f[j + 8];
    f[j] = a + b; f[j + 8] = a - b;
  }
  const bool b4 = (threadIdx.x & 1) != 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float o = __shfl_xor_sync(0xffffffffu, f[i], 1);
    f[i] = (b4 ? (o - f[i]) : (f[i] + o)) * kW5bInvSqrt32;
  }
}
#endif  // __CUDACC__

// Implemented in kernels/gemv_fp4.cu:
int fp4_mse_mode();
bool fp4_mse_enabled();
void quant_fp8_to_mxf4_l3_mode(const uint8_t* W8, const uint8_t* S8, uint8_t* W4, uint8_t* S4, int N, int K,
                               int mse_mode, bool hadamard, cudaStream_t st);  // DSGB10_FP4_MSE (default 1)
void quant_fp8_to_mxf4_l3_ex(const uint8_t* W8, const uint8_t* S8, uint8_t* W4, uint8_t* S4, int N, int K,
                             bool mse_opt, bool hadamard, cudaStream_t st);
void gemv_mxf4_had(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                   __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st);
void gemv_mxf4_norm_had(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W4,
                        const uint8_t* S4, int N, int K, __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st,
                        uint8_t* q_out = nullptr, uint8_t* qs_out = nullptr);
void gemv_mxf4_woa_had(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                       int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st);
void gemv_fp4w_f32_had(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                       GemvCfg cfg, cudaStream_t st);
// Implemented in kernels/norm_router.cu:
void rmsnorm_1280_mxf4_had(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, uint8_t* q4, uint8_t* s4,
                           uint8_t* q8, uint8_t* s8, cudaStream_t st);

// Parse DSGB10_DEC_HADAMARD: 0/unset=off, 1=all (1|2|4|8=15: sh|wob|woa|wqb), >1=bitmask (1=sh, 2=wob, 4=woa, 8=wqb).
// Value 14 preserves legacy wob|woa|wqb-only mode for A/B comparison.
enum DecHadBit : uint8_t {
  kDecHadSh = 1u << 0,
  kDecHadWob = 1u << 1,
  kDecHadWoa = 1u << 2,
  kDecHadWqb = 1u << 3,
  kDecHadAll = kDecHadSh | kDecHadWob | kDecHadWoa | kDecHadWqb,
};

inline int parse_dec_hadamard(const char* env) {
  if (!env || !env[0]) return 0;
  const int v = std::atoi(env);
  if (v == 1) return (int)kDecHadAll;
  if (v > 1) return v & (int)kDecHadAll;
  return 0;
}

// ---- 3. Surgical Per-Layer Exact-FP8 Override Mask (DSGB10_DEC_FP8_LAYERS) ----

enum DecFp8Bit : uint8_t {
  kFp8Sh = 1u << 0,    // shared expert
  kFp8Wob = 1u << 1,   // wo_b
  kFp8Woa = 1u << 2,   // wo_a
  kFp8Wqb = 1u << 3,   // wq_b
  kFp8Gate = 1u << 4,  // router gate (keeps exact BF16)
  kFp8All = kFp8Sh | kFp8Wob | kFp8Woa | kFp8Wqb | kFp8Gate,
};

// Parse DSGB10_DEC_FP8_LAYERS, e.g. "0,1,2,3,18,19,38,39", "0-3,38-39", "2:all,5:wob,10-12:woa+wqb".
// Sets mask[L] |= bits for each specified layer L in [0, n_layers). Returns count of layers with mask[L] != 0.
inline int parse_dec_fp8_layers(const char* spec, uint8_t* mask, int n_layers) {
  if (!mask || n_layers <= 0) return 0;
  std::memset(mask, 0, (size_t)n_layers);
  if (!spec || !*spec) return 0;

  auto skip_ws = [](const char*& p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
  };
  auto parse_int = [](const char*& p, int& out) -> bool {
    if (*p < '0' || *p > '9') return false;
    int v = 0;
    while (*p >= '0' && *p <= '9') {
      v = v * 10 + (*p - '0');
      ++p;
    }
    out = v;
    return true;
  };
  auto parse_mat_bits = [&](const char*& p) -> uint8_t {
    uint8_t bits = 0;
    while (*p && *p != ',') {
      skip_ws(p);
      const char* s = p;
      while (*p && *p != ',' && *p != '+' && *p != '|' && *p != ' ' && *p != '\t') ++p;
      const size_t len = (size_t)(p - s);
      if (len == 3 && std::strncmp(s, "all", 3) == 0) bits |= kFp8All;
      else if (len == 2 && std::strncmp(s, "sh", 2) == 0) bits |= kFp8Sh;
      else if (len == 3 && std::strncmp(s, "wob", 3) == 0) bits |= kFp8Wob;
      else if (len == 3 && std::strncmp(s, "woa", 3) == 0) bits |= kFp8Woa;
      else if (len == 3 && std::strncmp(s, "wqb", 3) == 0) bits |= kFp8Wqb;
      else if (len == 4 && std::strncmp(s, "gate", 4) == 0) bits |= kFp8Gate;
      skip_ws(p);
      if (*p == '+' || *p == '|') ++p;
    }
    return bits;
  };

  const char* p = spec;
  while (*p) {
    skip_ws(p);
    if (!*p) break;
    int lo = -1, hi = -1;
    if (!parse_int(p, lo)) {
      while (*p && *p != ',') ++p;
      if (*p == ',') ++p;
      continue;
    }
    skip_ws(p);
    if (*p == '-') {
      ++p;
      skip_ws(p);
      if (!parse_int(p, hi)) hi = lo;
    } else {
      hi = lo;
    }
    if (hi < lo) {
      const int tmp = lo;
      lo = hi;
      hi = tmp;
    }
    skip_ws(p);
    uint8_t bits = kFp8All;
    if (*p == ':') {
      ++p;
      bits = parse_mat_bits(p);
    }
    for (int L = lo; L <= hi; ++L) {
      if (L >= 0 && L < n_layers) mask[L] |= bits;
    }
    skip_ws(p);
    if (*p == ',') ++p;
  }
  int cnt = 0;
  for (int L = 0; L < n_layers; ++L)
    if (mask[L] != 0) ++cnt;
  return cnt;
}

// ---- 4. MTP-Confidence / High-Entropy & Structured-Boundary Exact MoE Routing ----

struct W5bOeaUnit {
  int32_t conf_pos;      // position where conf_prob applies (-1 = unset)
  int32_t conf_tok;      // token id at conf_pos
  float conf_prob;       // preceding target/draft top-1 probability in [0, 1]
  int32_t struct_pos;    // position where struct_flags applies (-1 = unset)
  int32_t struct_tok;    // token id at struct_pos
  int32_t struct_flags;  // bit 0: code fence, bit 1: saw '\', bit 2: \box hdr, bit 3: math, bits 8..13: brace_depth
  int32_t pad[2];
};
static_assert(sizeof(W5bOeaUnit) == 32, "W5bOeaUnit");

// Exact token IDs verified against DeepSeek V4.1 tokenizer.json:
__host__ __device__ __forceinline__ bool w5b_is_code_fence_tok(int32_t tok) {
  return tok == 9854 || tok == 20759 || tok == 28986 || tok == 35739 || tok == 84154 || tok == 106931;
}
__host__ __device__ __forceinline__ bool w5b_is_json_open_tok(int32_t tok) {
  return tok == 93 || tok == 680 || tok == 875 || tok == 2054 || tok == 24313 || tok == 3757 || tok == 7721 ||
         tok == 61 || tok == 764;
}
__host__ __device__ __forceinline__ bool w5b_is_json_close_tok(int32_t tok) {
  return tok == 95 || tok == 837 || tok == 1554 || tok == 1778 || tok == 2365 || tok == 2376 || tok == 6989 ||
         tok == 7413 || tok == 10656 || tok == 63 || tok == 6105;
}

// Advance structured-output state machine by one token. Returns true iff this row must use exact 6/6 MoE.
__host__ __device__ __forceinline__ bool w5b_step_struct_flags(int32_t& flags, int32_t tok) {
  if (tok == 0 || tok == 1) {
    flags = 0;
    return false;
  }
  const int depth = (flags >> 8) & 0x3F;
  const bool was_active = ((flags & (1 | 4 | 8)) != 0) || (depth > 0);
  if (w5b_is_code_fence_tok(tok)) {
    flags = (flags ^ 1) & ~(2 | 4);
    return true;
  }
  if (w5b_is_json_open_tok(tok)) {
    const int nd = depth < 31 ? depth + 1 : 31;
    flags = (flags & ~(0x3F00 | 2 | 4)) | (nd << 8);
    return true;
  }
  if (w5b_is_json_close_tok(tok)) {
    const int nd = depth > 0 ? depth - 1 : 0;
    flags = (flags & ~(0x3F00 | 2 | 4)) | (nd << 8);
    return true;
  }
  if (tok == 62) {  // '\'
    flags = (flags | 2) & ~4;
    return true;
  }
  if (tok == 7353 && (flags & 2)) {  // '\' + 'box' (start of \boxed{...})
    flags = (flags | 4) & ~2;
    return true;
  }
  if (tok == 284 && (flags & 4)) {  // 'ed' of \boxed{...}
    flags &= ~2;
    return true;
  }
  if (tok == 9237 || tok == 29827) {  // '$$' / '$$\n'
    flags = (flags ^ 8) & ~(2 | 4);
    return true;
  }
  if (tok == 7490 || tok == 3289) {  // '\[' / '\('
    flags = (flags | 8) & ~(2 | 4);
    return true;
  }
  if (tok == 23862 || tok == 2201) {  // '\]' / '\)'
    flags &= ~(8 | 2 | 4);
    return true;
  }
  if (tok == 18832 || tok == 66802 || (tok >= 128806 && tok <= 128814) || tok == 128838 || tok == 128840 ||
      tok == 128841) {
    flags &= ~(2 | 4);
    return true;
  }
  flags &= ~(2 | 4);
  return was_active;
}

// Implemented in kernels/norm_router.cu:
bool oea_conf_exact_enabled();    // DSGB10_OEA_CONF_EXACT (default 1)
float oea_conf_thresh();          // DSGB10_OEA_CONF_THRESH (default 0.75)
bool oea_struct_exact_enabled();  // DSGB10_STRUCT_EXACT (default 1)
void set_w5b_oea_state(W5bOeaUnit* state, int max_units);
void router_topk_oea_w5b(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                         int k0, int kp, cudaStream_t st, const int* sess, const int* rows, const int32_t* tok,
                         const int32_t* pos, const int32_t* slot, const int32_t* state, int max_units,
                         const W5bOeaUnit* w5b_state, bool conf_exact, float conf_thresh, bool struct_exact,
                         const float* row_conf = nullptr);

// ---- 5. Opt-In Zero-Latency Sampling Math Helpers (EDT, min_p, Contrastive Guidance) ----

struct W5bSampCfg {
  bool edt_on = false;
  float edt_tmin = 0.15f;
  float edt_hlo = 0.3f;
  float edt_hhi = 1.2f;
  float min_p = 0.0f;
  float contrast_alpha = 0.0f;
  float contrast_beta = 0.1f;
  const float* draft_logits = nullptr;
};

// Exact Shannon entropy H (nats) of softmax(logits[0..n-1]) using a single logf (zero 0*log(0) NaNs).
__host__ __device__ __forceinline__ float w5b_topk_entropy(const float* logits, int n) {
  if (n <= 1) return 0.f;
  float m = logits[0];
  for (int i = 1; i < n; ++i)
    if (logits[i] > m) m = logits[i];
  float z = 0.f, wd = 0.f;
  for (int i = 0; i < n; ++i) {
    const float d = logits[i] - m;
    if (d > -80.f) {
      const float w = expf(d);
      z += w;
      wd += w * d;
    }
  }
  if (!(z > 0.f)) return 0.f;
  const float h = logf(z) - wd / z;
  return h > 0.f ? h : 0.f;
}

// Smoothstep Entropy-Dynamic Temperature: maps H <= h_lo -> min(t_min, T_req), H >= h_hi -> T_req.
__host__ __device__ __forceinline__ float w5b_edt_temp(float H, float T_req, float t_min, float h_lo, float h_hi) {
  if (!(T_req > 0.f)) return 0.f;
  const float t_lo = t_min < T_req ? (t_min > 1e-4f ? t_min : 1e-4f) : T_req;
  const float span = h_hi - h_lo;
  float u = span > 1e-6f ? (H - h_lo) / span : (H >= h_hi ? 1.f : 0.f);
  u = u < 0.f ? 0.f : (u > 1.f ? 1.f : u);
  const float s = u * u * (3.f - 2.f * u);
  return t_lo + s * (T_req - t_lo);
}

// min_p truncation on descending logits: keeps prefix {i : p_i >= min_p * p_max}, always >= 1.
__host__ __device__ __forceinline__ int w5b_min_p_keep(const float* sorted_logits, int n, float invT, float min_p) {
  if (n <= 1 || !(min_p > 0.f)) return n;
  const float m0 = sorted_logits[0];
  int keep = 1;
  for (int i = 1; i < n; ++i) {
    if (expf((sorted_logits[i] - m0) * invT) >= min_p) keep = i + 1;
    else break;
  }
  return keep;
}

// Plausibility-masked Contrastive Decoding: filters {i : P_target(i) >= beta * P_target_max},
// scores by log P_target(i) - alpha * log P_draft(i), compacts and sorts descending in place.
// Returns count of surviving plausible candidates (>= 1 when nu >= 1).
__host__ __device__ __forceinline__ int w5b_contrastive_filter_sort(float* uv, int* ui, const float* udv, int nu,
                                                                    float logZt1, float logZd, float alpha,
                                                                    float beta) {
  if (nu <= 0) return 0;
  const float m0 = uv[0];
  int kept = 0;
  for (int i = 0; i < nu; ++i) {
    if (i == 0 || expf(uv[i] - m0) >= beta) {
      const float log_pt = uv[i] - logZt1;
      const float log_pd = udv[i] - logZd;
      uv[kept] = log_pt - alpha * log_pd;
      ui[kept] = ui[i];
      ++kept;
    }
  }
  // In-place insertion sort descending (ties -> ascending token id), zero stack arrays.
  for (int i = 1; i < kept; ++i) {
    const float kv = uv[i];
    const int ki = ui[i];
    int j = i - 1;
    while (j >= 0 && (kv > uv[j] || (kv == uv[j] && ki < ui[j]))) {
      uv[j + 1] = uv[j];
      ui[j + 1] = ui[j];
      --j;
    }
    uv[j + 1] = kv;
    ui[j + 1] = ki;
  }
  return kept;
}

// ---- 6. L2 Cache Persistence Pinning (DSGB10_L2_PIN=1, implemented in kernels/l2pf.cu) ----

struct L2PinCaps {
  size_t l2_bytes = 0;
  size_t persist_max = 0;
  size_t max_win = 0;
  bool supported = false;
};

L2PinCaps l2_pin_query();
bool l2_pin_enabled();  // DSGB10_L2_PIN (default 1)
size_t l2_pin_reserve(size_t requested_bytes);
bool l2_pin_window(cudaStream_t st, const void* base_ptr, size_t num_bytes, float hit_ratio = 1.0f,
                   cudaAccessProperty miss_prop = cudaAccessPropertyNormal);
void l2_pin_reset(cudaStream_t st);

}  // namespace dsk

namespace model::ops {
// Implemented in model/sample.cu:
void set_w5b_sample_oea_state(dsk::W5bOeaUnit* state, int max_units);
void set_w5b_draft_logits(const float* draft_logits);
void sample_w5b(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint64_t* ctl,
                SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss, int max_rows,
                int32_t* dsml_state, dsk::W5bOeaUnit* w5b_oea, int w5b_max_units, const dsk::W5bSampCfg& cfg);
}  // namespace model::ops
