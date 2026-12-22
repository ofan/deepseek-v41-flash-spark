// Wave 5 Track C: Bit-exact lossless FP8 (e4m3) exponent-bitplane / nibble-packed dense weight codec.
//
// Encodes tile_fp8-laid-out weights W [N/8][K/64][8 rows][64 bytes] (T = (N/8)*(K/64) tiles of 512 bytes;
// lane l in 0..31 owns 16 contiguous e4m3 bytes = uint4).
//
// Bijective decomposition of every e4m3 byte b (0x00..0xFF, including -0.0, subnormals, NaN 0x7F/0xFF):
//   sm = ((b >> 4) & 0x8) | (b & 0x7)    (4 bits: sign | mantissa)
//   e  = (b >> 3) & 0xF                  (4 bits: exponent)
//   b  = ((sm & 0x8) << 4) | (e << 3) | (sm & 0x7)
//
// Buffer X layout (all sections 16B/256B aligned):
//   [0 .. T*8)              uint64_t desc[T]:
//                             bits [31:0]  = off16 (payload byte offset / 16 from payload_base)
//                             bits [63:32] = meta:
//                               bits [31:30] = mode:
//                                 0 (kFp8xModeE2):    2-bit exp delta [base..base+3], 384 B (256B SM + 128B E2)
//                                 1 (kFp8xModeE3):    3-bit exp delta [base..base+7], 448 B (256B SM + 128B E_lo + 64B E_hi)
//                                 2 (kFp8xModeE2Esc): 2-bit top-3 exp + warp-register 4-bit escapes, 384 B + 4*esc_words B
//                                                     meta bit 4 = flag_zero (0: [base,base+1,base+2]; 1: {0,base,base+1})
//                                                     meta bits [10:5] = esc_words (u32 words in escape stream, <= 28)
//                                 3 (kFp8xModeRaw):   verbatim 512 B fallback (zero error guaranteed for any bit pattern)
//                               bits [3:0]   = base exponent
//                               bit  [4]     = flag_zero (Mode 2 only)
//                               bits [10:5]  = esc_words (Mode 2 only, <= 28 -> fits in 1 register per lane across warp!)
//   [payload_off .. bytes)  packed tile payloads, each a multiple of 16 bytes.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace dsk {

constexpr uint32_t kFp8xModeE2 = 0u;
constexpr uint32_t kFp8xModeE3 = 1u;
constexpr uint32_t kFp8xModeE2Esc = 2u;
constexpr uint32_t kFp8xModeRaw = 3u;

__host__ __device__ constexpr size_t fp8x_payload_off(size_t T) {
  return (T * sizeof(uint64_t) + 255u) & ~(size_t)255u;
}

__host__ __device__ constexpr uint32_t fp8x_make_meta(uint32_t mode, uint32_t base, uint32_t flag_zero = 0u,
                                                      uint32_t esc_words = 0u) {
  return (mode << 30) | ((esc_words & 0x3Fu) << 5) | ((flag_zero & 1u) << 4) | (base & 0xFu);
}

__host__ __device__ constexpr uint32_t fp8x_meta_mode(uint32_t meta) { return (meta >> 30) & 3u; }
__host__ __device__ constexpr uint32_t fp8x_meta_base(uint32_t meta) { return meta & 0xFu; }
__host__ __device__ constexpr uint32_t fp8x_meta_zero(uint32_t meta) { return (meta >> 4) & 1u; }
__host__ __device__ constexpr uint32_t fp8x_meta_esc_words(uint32_t meta) { return (meta >> 5) & 0x3Fu; }

// Extract sign+mantissa nibbles of 4 e4m3 bytes into bits [3:0] of each byte (bits [7:4] = 0).
__host__ __device__ inline uint32_t fp8x_sm_nibs(uint32_t w) {
  return ((w >> 4) & 0x08080808u) | (w & 0x07070707u);
}

// Reconstruct sign+mantissa masks (0x87878787) for two words from packed nibble word sm.
__host__ __device__ inline void fp8x_unpack_sm2(uint32_t sm, uint32_t& sm_lo, uint32_t& sm_hi) {
  const uint32_t a = sm & 0x0F0F0F0Fu;
  const uint32_t b = (sm >> 4) & 0x0F0F0F0Fu;
  sm_lo = (a & 0x07070707u) | ((a & 0x08080808u) << 4);
  sm_hi = (b & 0x07070707u) | ((b & 0x08080808u) << 4);
}

// Expand 4 high-exponent bits (in low nibble) directly into bit 5 (0x20) of each of 4 bytes.
__host__ __device__ inline uint32_t fp8x_expand_hi4(uint32_t nib4) {
  return ((nib4 & 0xFu) * 0x04081020u) & 0x20202020u;
}

#ifdef __CUDACC__
__device__ __forceinline__ uint2 fp8x_ldg_ef64(const void* p, uint64_t pol) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p), "l"(pol));
  return r;
}

__device__ __forceinline__ uint32_t fp8x_ldg_ef32(const void* p, uint64_t pol) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}

__device__ __forceinline__ uint32_t fp8x_ldg_ef16(const void* p, uint64_t pol) {
  uint16_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(r) : "l"(p), "l"(pol));
  return (uint32_t)r;
}

__device__ __forceinline__ uint4 fp8x_ldg_ef128(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}

// Compact 5-register in-flight loaded state (all loads including Mode 2 escapes issued upfront in parallel!).
struct Fp8xRaw {
  uint4 d;        // Mode 3: raw 16B; Mode 0/1/2: d.x=sm0, d.y=sm1, d.z=e_lo, d.w=e_hi (Mode 1) or warp esc u32 (Mode 2)
  uint32_t meta;
};

__device__ __forceinline__ Fp8xRaw fp8x_load_raw(const uint8_t* payload_base, const uint64_t* desc_ptr, int lane,
                                                 uint64_t pol) {
  const uint64_t desc = __ldg(desc_ptr);
  const uint32_t off16 = (uint32_t)(desc & 0xFFFFFFFFull);
  const uint32_t meta = (uint32_t)(desc >> 32);
  const uint8_t* tp = payload_base + ((size_t)off16 << 4);
  const uint32_t mode = fp8x_meta_mode(meta);
  Fp8xRaw r;
  r.meta = meta;
  if (mode == kFp8xModeRaw) {
    r.d = fp8x_ldg_ef128(tp + lane * 16, pol);
  } else {
    const uint2 sm = fp8x_ldg_ef64(tp + lane * 8, pol);
    const uint32_t e2 = fp8x_ldg_ef32(tp + 256 + lane * 4, pol);
    uint32_t aux = 0u;
    if (mode == kFp8xModeE3) {
      aux = fp8x_ldg_ef16(tp + 384 + lane * 2, pol);
    } else if (mode == kFp8xModeE2Esc && (uint32_t)lane < fp8x_meta_esc_words(meta)) {
      // Single coalesced load of entire tile escape stream (<= 112 B = <= 28 u32) directly into warp registers!
      aux = fp8x_ldg_ef32(tp + 384 + lane * 4, pol);
    }
    r.d = make_uint4(sm.x, sm.y, e2, aux);
  }
  return r;
}

// Decode Fp8xRaw purely in registers (ZERO global loads, ZERO local spills!).
__device__ __forceinline__ uint4 fp8x_decode(const Fp8xRaw& r, int lane) {
  const uint32_t mode = fp8x_meta_mode(r.meta);
  if (mode == kFp8xModeRaw) return r.d;

  uint32_t sm_x, sm_y, sm_z, sm_w;
  fp8x_unpack_sm2(r.d.x, sm_x, sm_y);
  fp8x_unpack_sm2(r.d.y, sm_z, sm_w);

  const uint32_t base = fp8x_meta_base(r.meta);
  const uint32_t e2 = r.d.z;
  uint32_t ex, ey, ez, ew;

  if (mode == kFp8xModeE2) {
    const uint32_t base4 = (base << 3) * 0x01010101u;
    ex = base4 + ((e2 & 0x03030303u) << 3);
    ey = base4 + ((e2 & 0x0C0C0C0Cu) << 1);
    ez = base4 + ((e2 & 0x30303030u) >> 1);
    ew = base4 + ((e2 & 0xC0C0C0C0u) >> 3);
    return make_uint4(sm_x | ex, sm_y | ey, sm_z | ez, sm_w | ew);
  }

  if (mode == kFp8xModeE3) {
    const uint32_t base4 = (base << 3) * 0x01010101u;
    const uint32_t eh = r.d.w;
    ex = base4 + ((e2 & 0x03030303u) << 3) + fp8x_expand_hi4(eh);
    ey = base4 + ((e2 & 0x0C0C0C0Cu) << 1) + fp8x_expand_hi4(eh >> 4);
    ez = base4 + ((e2 & 0x30303030u) >> 1) + fp8x_expand_hi4(eh >> 8);
    ew = base4 + ((e2 & 0xC0C0C0C0u) >> 3) + fp8x_expand_hi4(eh >> 12);
    return make_uint4(sm_x | ex, sm_y | ey, sm_z | ez, sm_w | ew);
  }

  // Mode 2: kFp8xModeE2Esc — warp-register escape patching via __shfl_sync (ZERO global loads in decode!).
  const uint32_t fz = fp8x_meta_zero(r.meta);
  if (!fz) {
    const uint32_t base4 = (base << 3) * 0x01010101u;
    ex = base4 + ((e2 & 0x03030303u) << 3);
    ey = base4 + ((e2 & 0x0C0C0C0Cu) << 1);
    ez = base4 + ((e2 & 0x30303030u) >> 1);
    ew = base4 + ((e2 & 0xC0C0C0C0u) >> 3);
  } else {
    const uint32_t bm1_4 = ((base - 1u) << 3) * 0x01010101u;
    auto dec_z = [&](uint32_t c) -> uint32_t {
      const uint32_t nz = (c | (c >> 1)) & 0x01010101u;
      const uint32_t m = nz * 0xFFu;
      return (bm1_4 + (c << 3)) & m;
    };
    ex = dec_z(e2 & 0x03030303u);
    ey = dec_z((e2 >> 2) & 0x03030303u);
    ez = dec_z((e2 >> 4) & 0x03030303u);
    ew = dec_z((e2 >> 6) & 0x03030303u);
  }

  uint32_t esc_mask = (e2 & (e2 >> 1)) & 0x55555555u;
  const int cnt = __popc(esc_mask);
  int scan = cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, scan, off);
    if (lane >= off) scan += up;
  }
  int nib_idx = scan - cnt;
  const uint32_t my_esc_w = r.d.w;
  while (__any_sync(0xffffffffu, esc_mask != 0u)) {
    const int src_lane = esc_mask ? ((nib_idx >> 3) & 31) : 0;
    const uint32_t w32 = __shfl_sync(0xffffffffu, my_esc_w, src_lane);
    if (esc_mask) {
      const int bit = __ffs(esc_mask) - 1;
      esc_mask &= esc_mask - 1u;
      const int p = bit >> 1;
      const int wd = p & 3;
      const int by = p >> 2;
      const uint32_t real_e = (w32 >> ((nib_idx & 7) << 2)) & 0xFu;
      ++nib_idx;
      const int sh = by << 3;
      const uint32_t clr = ~(0xFFu << sh);
      const uint32_t val = (real_e << 3) << sh;
      if (wd == 0) ex = (ex & clr) | val;
      else if (wd == 1) ey = (ey & clr) | val;
      else if (wd == 2) ez = (ez & clr) | val;
      else ew = (ew & clr) | val;
    }
  }
  return make_uint4(sm_x | ex, sm_y | ey, sm_z | ez, sm_w | ew);
}
#endif

}  // namespace dsk

