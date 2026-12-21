// Wave 5A: Parameter-free, exact in-register radix-2 Walsh-Hadamard transform (FWHT-16 / FWHT-32)
// helpers for NVFP4 sparse attention QK rotation (DSGB10_PF_ATTN32=3 + DSGB10_PF_ATTN_HAD=1|2).
//
// Because H is symmetric and orthogonal (H^T H = I), (Q H)(K H)^T = Q K^T is mathematically exact
// in FP32 while spreading outlier channels across the 16-elem NVFP4 scale block prior to e2m1 quant.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

#include "kernels/pa_common.cuh"

namespace dsk {
namespace w5a {

__device__ __forceinline__ float fast_rcpf(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r * (2.0f - x * r);
}

__device__ __forceinline__ uint32_t quant8_e2m1(const float x[8], float inv) {
  uint32_t b0, b1, b2, b3;
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b0) : "f"(x[1] * inv), "f"(x[0] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b1) : "f"(x[3] * inv), "f"(x[2] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b2) : "f"(x[5] * inv), "f"(x[4] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b3) : "f"(x[7] * inv), "f"(x[6] * inv));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void unpack8_e2m1(uint32_t w, float (&x)[8]) {
  const uint32_t h0 = pa::e2m1x2_h2(w);
  const uint32_t h1 = pa::e2m1x2_h2(w >> 8);
  const uint32_t h2 = pa::e2m1x2_h2(w >> 16);
  const uint32_t h3 = pa::e2m1x2_h2(w >> 24);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
  x[4] = f2.x; x[5] = f2.y; x[6] = f3.x; x[7] = f3.y;
}

// Exact unnormalized 8-point radix-2 Walsh-Hadamard butterfly (pure registers, 0 shuffles).
__device__ __forceinline__ void fwht8_inplace(float (&x)[8]) {
  const float a0 = x[0] + x[1], b0 = x[0] - x[1];
  const float a1 = x[2] + x[3], b1 = x[2] - x[3];
  const float a2 = x[4] + x[5], b2 = x[4] - x[5];
  const float a3 = x[6] + x[7], b3 = x[6] - x[7];

  const float c0 = a0 + a1, d0 = a0 - a1;
  const float c1 = b0 + b1, d1 = b0 - b1;
  const float c2 = a2 + a3, d2 = a2 - a3;
  const float c3 = b2 + b3, d3 = b2 - b3;

  x[0] = c0 + c2; x[4] = c0 - c2;
  x[1] = c1 + c3; x[5] = c1 - c3;
  x[2] = d0 + d2; x[6] = d0 - d2;
  x[3] = d1 + d3; x[7] = d1 - d3;
}

// Exact orthonormal 16-point FWHT across lane pair (t, t^1):
// (t & 1) == 0 holds elements [0..7], (t & 1) == 1 holds elements [8..15].
// Scale factor 1/sqrt(16) = 0.25f is an exact IEEE-754 power of two.
__device__ __forceinline__ void fwht16_lane8(float (&x)[8], int t) {
  fwht8_inplace(x);
  const bool hi = (t & 1) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float p = __shfl_xor_sync(0xffffffffu, x[i], 1);
    x[i] = (hi ? (p - x[i]) : (x[i] + p)) * 0.25f;
  }
}

// Exact orthonormal 32-point FWHT across 4 lanes t = 0..3:
// lane t holds elements [8*t .. 8*t + 7].
__device__ __forceinline__ void fwht32_lane8(float (&x)[8], int t) {
  fwht8_inplace(x);
  const bool hi1 = (t & 1) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float p = __shfl_xor_sync(0xffffffffu, x[i], 1);
    x[i] = hi1 ? (p - x[i]) : (x[i] + p);
  }
  const bool hi2 = (t & 2) != 0;
  constexpr float kInvSqrt32 = 0.17677669529663688f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float p = __shfl_xor_sync(0xffffffffu, x[i], 2);
    x[i] = (hi2 ? (p - x[i]) : (x[i] + p)) * kInvSqrt32;
  }
}

// Transform one 32-dim NVFP4 K half (two 16-elem blocks on t=0,1 and t=2,3) with FWHT-16.
__device__ __forceinline__ uint32_t had16_nvf4_k_half(uint32_t& b, uint32_t sc_byte, int t) {
  const uint32_t hs = pa::e4m3x2_h2(sc_byte);
  const float sk = __half22float2(*reinterpret_cast<const __half2*>(&hs)).x;
  float k[8];
  unpack8_e2m1(b, k);
  fwht16_lane8(k, t);
  float mx = fmaxf(fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3]))),
                   fmaxf(fmaxf(fabsf(k[4]), fabsf(k[5])), fmaxf(fabsf(k[6]), fabsf(k[7]))));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  uint32_t sc16 = 0;
  asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
      : "=r"(sc16) : "f"(0.f), "f"((mx * sk) * (1.f / 6.f)));
  const uint32_t hn = pa::e4m3x2_h2(sc16);
  const float sfn = __half22float2(*reinterpret_cast<const __half2*>(&hn)).x;
  const float inv = sfn > 0.f ? (sk * fast_rcpf(sfn)) : 0.f;
  b = quant8_e2m1(k, inv);
  return sc16 & 0xffu;
}

// Transform one 32-dim NVFP4 K half with FWHT-32.
__device__ __forceinline__ uint32_t had32_nvf4_k_half(uint32_t& b, uint32_t sc_byte, int t) {
  const uint32_t hs = pa::e4m3x2_h2(sc_byte);
  const float sk = __half22float2(*reinterpret_cast<const __half2*>(&hs)).x;
  float k[8];
  unpack8_e2m1(b, k);
#pragma unroll
  for (int i = 0; i < 8; ++i) k[i] *= sk;
  fwht32_lane8(k, t);
  float mx = fmaxf(fmaxf(fmaxf(fabsf(k[0]), fabsf(k[1])), fmaxf(fabsf(k[2]), fabsf(k[3]))),
                   fmaxf(fmaxf(fabsf(k[4]), fabsf(k[5])), fmaxf(fabsf(k[6]), fabsf(k[7]))));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  uint32_t sc16 = 0;
  asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
      : "=r"(sc16) : "f"(0.f), "f"(mx * (1.f / 6.f)));
  const uint32_t hn = pa::e4m3x2_h2(sc16);
  const float sfn = __half22float2(*reinterpret_cast<const __half2*>(&hn)).x;
  const float inv = sfn > 0.f ? fast_rcpf(sfn) : 0.f;
  b = quant8_e2m1(k, inv);
  return sc16 & 0xffu;
}

// In-register FWHT-16 rotation + NVFP4 re-quantization of one 64-dim K fragment (b0, b1, sfb).
__device__ __forceinline__ void had16_nvf4_k_pair(uint32_t& b0, uint32_t& b1, uint32_t& sfb, int g, int t) {
  const uint32_t scl_new = had16_nvf4_k_half(b0, (sfb >> (t < 2 ? 0 : 8)) & 0xffu, t);
  const uint32_t sch_new = had16_nvf4_k_half(b1, (sfb >> (t < 2 ? 16 : 24)) & 0xffu, t);
  const uint32_t n0 = __shfl_sync(0xffffffffu, scl_new, g * 4 + 0);
  const uint32_t n1 = __shfl_sync(0xffffffffu, scl_new, g * 4 + 2);
  const uint32_t n2 = __shfl_sync(0xffffffffu, sch_new, g * 4 + 0);
  const uint32_t n3 = __shfl_sync(0xffffffffu, sch_new, g * 4 + 2);
  sfb = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
}

// In-register FWHT-32 rotation + NVFP4 re-quantization of one 64-dim K fragment (b0, b1, sfb).
__device__ __forceinline__ void had32_nvf4_k_pair(uint32_t& b0, uint32_t& b1, uint32_t& sfb, int g, int t) {
  const uint32_t scl_new = had32_nvf4_k_half(b0, (sfb >> (t < 2 ? 0 : 8)) & 0xffu, t);
  const uint32_t sch_new = had32_nvf4_k_half(b1, (sfb >> (t < 2 ? 16 : 24)) & 0xffu, t);
  const uint32_t n0 = __shfl_sync(0xffffffffu, scl_new, g * 4 + 0);
  const uint32_t n1 = __shfl_sync(0xffffffffu, scl_new, g * 4 + 2);
  const uint32_t n2 = __shfl_sync(0xffffffffu, sch_new, g * 4 + 0);
  const uint32_t n3 = __shfl_sync(0xffffffffu, sch_new, g * 4 + 2);
  sfb = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
}

}  // namespace w5a
}  // namespace dsk

