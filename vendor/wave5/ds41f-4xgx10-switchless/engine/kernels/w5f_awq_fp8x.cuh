// Wave 5 Phase F:
//   1. Bit-exact lossless FP8X MXFP8 x FP8X -> BF16 decode GEMV declarations (paired with dsk::fp8x_encode /
//      dsk::fp8x_check / dsk::gemv_fp8x_f32 in gemv_fp8.cu & dsk.h) for DSGB10_FP8X live wiring.
//   2. Boot-time activation-weighted Hessian {e0, e0-1, e0-2} ue8m0 + mathematically exact RMSNorm-folded AWQ
//      channel scaling (DSGB10_AWQ_SCALES, DSGB10_AWQ_DUMP, DSGB10_AWQ_DUMP_N, DSGB10_AWQ_ALPHA) + W5AWQ1 I/O.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/dsk.h"

namespace dsk {

// ---- 1. Bit-Exact Lossless FP8X MXFP8 x FP8X -> BF16 Decode GEMVs (implemented in kernels/gemv_fp4.cu) ----

struct Fp8xSeg {
  const uint8_t* X;
  const uint8_t* S;
  __nv_bfloat16* y;
  int N;
};

void gemv_fp8x_bf16(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* X, const uint8_t* S, int N, int K,
                    __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st);
void gemv_fp8x_multi_bf16(const uint8_t* xq, const uint8_t* xs, int M, const Fp8xSeg* segs, int nseg, int K,
                          GemvCfg cfg, cudaStream_t st);
void gemv_fp8x_norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const Fp8xSeg* segs,
                         int nseg, int K, GemvCfg cfg, cudaStream_t st, __nv_bfloat16* y_out = nullptr,
                         uint8_t* q_out = nullptr, uint8_t* qs_out = nullptr);

// ---- 2. W5AWQ1 Compact Binary Activation-RMS File Format & Helpers ----

inline constexpr char kW5AwqMagic[8] = {'W', '5', 'A', 'W', 'Q', '1', '\0', '\0'};
inline constexpr uint32_t kW5AwqVersion = 1u;

enum W5AwqFlag : uint32_t {
  kW5AwqHasWqb  = 1u << 0,
  kW5AwqHasWob  = 1u << 1,
  kW5AwqHasSh13 = 1u << 2,
};

struct W5AwqHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t k_wqb;
  uint32_t k_wob;
  uint32_t k_sh13;
  int32_t wob_rank;  // rank owning s_wob slice (0..3), or -1 if rank-agnostic
  uint32_t flags;    // W5AwqFlag bitmask
  uint64_t samples_wqb;
  uint64_t samples_wob;
  uint64_t samples_sh13;
};
static_assert(sizeof(W5AwqHeader) == 64, "W5AwqHeader must be 64 bytes");

struct W5AwqData {
  uint32_t n_layers = 0;
  uint32_t k_wqb = 0;
  uint32_t k_wob = 0;
  uint32_t k_sh13 = 0;
  int32_t wob_rank = 0;
  uint32_t flags = 0;
  uint64_t samples_wqb = 0;
  uint64_t samples_wob = 0;
  uint64_t samples_sh13 = 0;
  std::vector<float> s_wqb;   // [n_layers * k_wqb]
  std::vector<float> s_wob;   // [n_layers * k_wob]
  std::vector<float> s_sh13;  // [n_layers * k_sh13]

  const float* wqb_layer(int L) const {
    return ((flags & kW5AwqHasWqb) && L >= 0 && (uint32_t)L < n_layers && k_wqb > 0 &&
            s_wqb.size() == (size_t)n_layers * k_wqb)
               ? (s_wqb.data() + (size_t)L * k_wqb)
               : nullptr;
  }
  const float* wob_layer(int L, int rank) const {
    if (!(flags & kW5AwqHasWob) || L < 0 || (uint32_t)L >= n_layers || k_wob == 0 ||
        s_wob.size() != (size_t)n_layers * k_wob)
      return nullptr;
    if (wob_rank >= 0 && wob_rank != rank) return nullptr;
    return s_wob.data() + (size_t)L * k_wob;
  }
  const float* sh13_layer(int L) const {
    return ((flags & kW5AwqHasSh13) && L >= 0 && (uint32_t)L < n_layers && k_sh13 > 0 &&
            s_sh13.size() == (size_t)n_layers * k_sh13)
               ? (s_sh13.data() + (size_t)L * k_sh13)
               : nullptr;
  }
};

inline bool w5awq_save(const std::string& path, const W5AwqData& data, std::string* err = nullptr) {
  auto fail = [&](const char* msg) {
    if (err) *err = msg;
    return false;
  };
  if (path.empty() || data.n_layers == 0 || data.n_layers > 256) return fail("invalid path or n_layers");

  W5AwqHeader hdr{};
  std::memcpy(hdr.magic, kW5AwqMagic, 8);
  hdr.version = kW5AwqVersion;
  hdr.n_layers = data.n_layers;
  hdr.k_wqb = data.k_wqb;
  hdr.k_wob = data.k_wob;
  hdr.k_sh13 = data.k_sh13;
  hdr.wob_rank = data.wob_rank;
  hdr.flags = 0;
  hdr.samples_wqb = data.samples_wqb;
  hdr.samples_wob = data.samples_wob;
  hdr.samples_sh13 = data.samples_sh13;

  if ((data.flags & kW5AwqHasWqb) && data.k_wqb > 0 && data.s_wqb.size() == (size_t)data.n_layers * data.k_wqb)
    hdr.flags |= kW5AwqHasWqb;
  if ((data.flags & kW5AwqHasWob) && data.k_wob > 0 && data.s_wob.size() == (size_t)data.n_layers * data.k_wob)
    hdr.flags |= kW5AwqHasWob;
  if ((data.flags & kW5AwqHasSh13) && data.k_sh13 > 0 && data.s_sh13.size() == (size_t)data.n_layers * data.k_sh13)
    hdr.flags |= kW5AwqHasSh13;

  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  const bool use_tmp = (f != nullptr);
  if (!f) f = std::fopen(path.c_str(), "wb");
  if (!f) return fail("fopen failed");

  auto write_vec = [&](const std::vector<float>& v) -> bool {
    std::vector<float> clean(v.size());
    for (size_t i = 0; i < v.size(); ++i) clean[i] = (std::isfinite(v[i]) && v[i] > 0.f) ? v[i] : 0.f;
    return clean.empty() || std::fwrite(clean.data(), sizeof(float), clean.size(), f) == clean.size();
  };

  bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
  if (ok && (hdr.flags & kW5AwqHasWqb)) ok = write_vec(data.s_wqb);
  if (ok && (hdr.flags & kW5AwqHasWob)) ok = write_vec(data.s_wob);
  if (ok && (hdr.flags & kW5AwqHasSh13)) ok = write_vec(data.s_sh13);
  if (ok) ok = (std::fflush(f) == 0);
  if (std::fclose(f) != 0) ok = false;
  if (!ok) {
    if (use_tmp) std::remove(tmp.c_str());
    return fail("fwrite/fclose failed");
  }
  if (use_tmp && std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    return fail("rename failed");
  }
  return true;
}

inline bool w5awq_load(const std::string& path, W5AwqData& out, std::string* err = nullptr) {
  auto fail = [&](const char* msg) {
    if (err) *err = msg;
    return false;
  };
  out = W5AwqData{};
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return fail("fopen failed");
  W5AwqHeader hdr{};
  if (std::fread(&hdr, sizeof(hdr), 1, f) != 1) {
    std::fclose(f);
    return fail("short header");
  }
  if (std::memcmp(hdr.magic, kW5AwqMagic, 8) != 0) {
    std::fclose(f);
    return fail("bad W5AWQ1 magic");
  }
  if (hdr.version != kW5AwqVersion) {
    std::fclose(f);
    return fail("unsupported W5AWQ1 version");
  }
  if (hdr.n_layers == 0 || hdr.n_layers > 256 || hdr.k_wqb > 65536 || hdr.k_wob > 65536 || hdr.k_sh13 > 65536) {
    std::fclose(f);
    return fail("invalid W5AWQ1 dimensions");
  }
  out.n_layers = hdr.n_layers;
  out.k_wqb = hdr.k_wqb;
  out.k_wob = hdr.k_wob;
  out.k_sh13 = hdr.k_sh13;
  out.wob_rank = hdr.wob_rank;
  out.flags = hdr.flags;
  out.samples_wqb = hdr.samples_wqb;
  out.samples_wob = hdr.samples_wob;
  out.samples_sh13 = hdr.samples_sh13;

  auto read_vec = [&](std::vector<float>& v, size_t n) -> bool {
    v.resize(n);
    if (n == 0) return true;
    if (std::fread(v.data(), sizeof(float), n, f) != n) return false;
    for (size_t i = 0; i < n; ++i)
      if (!std::isfinite(v[i]) || v[i] < 0.f) v[i] = 0.f;
    return true;
  };

  bool ok = true;
  if (ok && (hdr.flags & kW5AwqHasWqb)) ok = read_vec(out.s_wqb, (size_t)hdr.n_layers * hdr.k_wqb);
  if (ok && (hdr.flags & kW5AwqHasWob)) ok = read_vec(out.s_wob, (size_t)hdr.n_layers * hdr.k_wob);
  if (ok && (hdr.flags & kW5AwqHasSh13)) ok = read_vec(out.s_sh13, (size_t)hdr.n_layers * hdr.k_sh13);
  std::fclose(f);
  if (!ok) {
    out = W5AwqData{};
    return fail("truncated W5AWQ1 payload");
  }
  return true;
}

// Parse DSGB10_AWQ_ALPHA (default 0.5, clamped to [0.0, 2.0]).
inline float awq_alpha_exp() {
  const char* e = std::getenv("DSGB10_AWQ_ALPHA");
  if (!e || !e[0]) return 0.5f;
  const float p = std::strtof(e, nullptr);
  if (!std::isfinite(p) || p < 0.f) return 0.f;
  return p > 2.f ? 2.f : p;
}

// Computes AWQ channel scales alpha_j = clamp((s_j / mean(s))^p, 0.25, 4.0).
inline void compute_awq_alpha(const float* s, int K, float p, float* alpha_out) {
  if (!alpha_out || K <= 0) return;
  if (!s || !(p > 0.f)) {
    for (int j = 0; j < K; ++j) alpha_out[j] = 1.0f;
    return;
  }
  double sum = 0.0;
  int nz = 0;
  for (int j = 0; j < K; ++j) {
    if (std::isfinite(s[j]) && s[j] > 0.f) {
      sum += (double)s[j];
      ++nz;
    }
  }
  if (nz == 0 || !(sum > 0.0)) {
    for (int j = 0; j < K; ++j) alpha_out[j] = 1.0f;
    return;
  }
  const float inv_mean = 1.0f / fmaxf((float)(sum / (double)K), 1e-12f);
  for (int j = 0; j < K; ++j) {
    const float sj = (std::isfinite(s[j]) && s[j] > 0.f) ? s[j] : 0.f;
    float a = (sj > 0.f) ? powf(sj * inv_mean, p) : 0.25f;
    if (!(a >= 0.25f)) a = 0.25f;
    if (a > 4.0f) a = 4.0f;
    alpha_out[j] = a;
  }
}

// Mathematically exact BF16-compensated RMSNorm folding:
//   gamma_out[j] = bf16(gamma_in[j] / alpha[j])
//   alpha_eff[j] = gamma_in[j] / float(gamma_out[j])   (so float(gamma_out[j]) * alpha_eff[j] == float(gamma_in[j])!)
//   hess_eff[j]  = (s[j] / alpha_eff[j])^2
inline void fold_rmsnorm_awq_host(const __nv_bfloat16* gamma_in, const float* s, int K, float p,
                                  __nv_bfloat16* gamma_out, float* alpha_eff_out, float* hess_eff_out) {
  std::vector<float> alpha(K, 1.0f);
  compute_awq_alpha(s, K, p, alpha.data());
  for (int j = 0; j < K; ++j) {
    const float g0 = __bfloat162float(gamma_in[j]);
    const float sj = (s && std::isfinite(s[j]) && s[j] > 0.f) ? s[j] : 0.f;
    float a_eff = 1.0f;
    __nv_bfloat16 g_out = gamma_in[j];
    if (p > 0.f && fabsf(g0) > 0.f) {
      const __nv_bfloat16 g_cand = __float2bfloat16_rn(g0 / alpha[j]);
      const float gf = __bfloat162float(g_cand);
      if (fabsf(gf) > 0.f) {
        const float ratio = g0 / gf;
        if (std::isfinite(ratio) && ratio >= 0.2f && ratio <= 5.0f) {
          g_out = g_cand;
          a_eff = ratio;
        }
      }
    }
    gamma_out[j] = g_out;
    alpha_eff_out[j] = a_eff;
    const float s_eff = sj / a_eff;
    hess_eff_out[j] = s_eff * s_eff;
  }
}

// ---- 3. Boot-Time Activation-Weighted Hessian Quantizer & Collector Kernels (kernels/gemv_fp4.cu) ----

// Quantizes FP8-L1 (W8, S8) -> L3 MXFP4 (W4, S4) with optional per-input-channel AWQ scaling alpha[K]
// (applied BEFORE H_32 Walsh-Hadamard rotation) and optional per-input-channel diagonal Hessian h[K] = s_eff[K]^2
// (exact rotated quadratic form sum_j h_j * (H_32(dq - v))_j^2 when hadamard=true).
void quant_fp8_to_mxf4_l3_awq(const uint8_t* W8, const uint8_t* S8, uint8_t* W4, uint8_t* S4, int N, int K,
                              const float* alpha, const float* hess, int mse_mode, bool hadamard, cudaStream_t st);

// Opt-in Rank-0 calibration collectors (CUDA-Graph safe, 0 atomics, FP64 per-channel running sum_sq).
void awq_accum_rmsnorm_bf16(const __nv_bfloat16* raw, const __nv_bfloat16* gamma, float eps, int R, int K,
                            float* inv_rms_tmp, double* sum_sq, uint64_t* count, uint64_t max_n, cudaStream_t st);
void awq_accum_mxfp8(const uint8_t* xq, const uint8_t* xs, int R, int K, double* sum_sq, uint64_t* count,
                     uint64_t max_n, cudaStream_t st);

}  // namespace dsk

