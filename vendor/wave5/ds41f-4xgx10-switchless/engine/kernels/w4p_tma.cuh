#pragma once
// Wave 4P: Blackwell sm_121a TMA (cp.async.bulk / UTMALDG + mbarrier + stmatrix) primitives.
// Resolves cuTensorMapEncodeTiled dynamically via cudaGetDriverEntryPoint[ByVersion] so no
// extra -lcuda linker flag is required for any existing binary.

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dsk {
namespace w4p {

inline constexpr size_t align_smem_128(size_t n) { return (n + 127u) & ~size_t(127u); }

inline PFN_cuTensorMapEncodeTiled_v12000 resolve_tensor_map_encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 cached = nullptr;
  if (cached != nullptr) return cached;
  void* ptr = nullptr;
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 13000
  cudaError_t err = cudaGetDriverEntryPointByVersion(
      "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &status);
#else
  cudaError_t err = cudaGetDriverEntryPoint(
      "cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &status);
#endif
  if (err == cudaSuccess && status == cudaDriverEntryPointSuccess && ptr != nullptr) {
    cached = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return cached;
}

// Encode a 2D UINT8 tiled CUtensorMap with strict alignment guards.
// Note: On sm_121a, CU_TENSOR_MAP_SWIZZLE_64B XORs 16B chunk c of row r with ((r >> 1) & 3) (128B swizzle atom).
// CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE zero-fills out-of-bounds coordinates for UINT8.
inline bool encode_tma_2d_u8(
    CUtensorMap* desc,
    const void* ptr,
    uint64_t width_bytes,
    uint64_t height,
    uint64_t row_stride_bytes,
    uint32_t box_w,
    uint32_t box_h,
    bool swizzle_64b,
    CUtensorMapL2promotion l2_prom = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  if (desc == nullptr || ptr == nullptr) return false;
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0) return false;
  if (width_bytes == 0 || height == 0) return false;
  if (row_stride_bytes < width_bytes || (row_stride_bytes & 15u) != 0) return false;
  if (row_stride_bytes >= (uint64_t{1} << 40)) return false;
  if (box_w == 0 || box_w > 256u || (box_w & 15u) != 0) return false;
  if (box_h == 0 || box_h > 256u) return false;
  if (swizzle_64b && box_w > 64u) return false;

  PFN_cuTensorMapEncodeTiled_v12000 fn = resolve_tensor_map_encode_tiled();
  if (fn == nullptr) return false;

  const cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(width_bytes), static_cast<cuuint64_t>(height)};
  const cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(row_stride_bytes)};
  const cuuint32_t box_dim[2] = {static_cast<cuuint32_t>(box_w), static_cast<cuuint32_t>(box_h)};
  const cuuint32_t elem_strides[2] = {1u, 1u};
  const CUtensorMapSwizzle swz = swizzle_64b ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE;

  std::memset(desc, 0, sizeof(CUtensorMap));
  const CUresult r = fn(
      desc,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      2u,
      const_cast<void*>(ptr),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swz,
      l2_prom,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

// Small thread-local direct-mapped descriptor cache keyed by all encoding parameters.
// Avoids repeated driver-API encoding overhead on hot launch paths while remaining exact
// if a pointer is reused with different dims/strides.
inline bool encode_tma_2d_u8_cached(
    CUtensorMap* out,
    const void* ptr,
    uint64_t width_bytes,
    uint64_t height,
    uint64_t row_stride_bytes,
    uint32_t box_w,
    uint32_t box_h,
    bool swizzle_64b,
    CUtensorMapL2promotion l2_prom = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  struct CacheEntry {
    bool valid = false;
    const void* ptr = nullptr;
    uint64_t width_bytes = 0;
    uint64_t height = 0;
    uint64_t row_stride_bytes = 0;
    uint32_t box_w = 0;
    uint32_t box_h = 0;
    bool swizzle_64b = false;
    CUtensorMapL2promotion l2_prom = CU_TENSOR_MAP_L2_PROMOTION_NONE;
    alignas(128) CUtensorMap desc{};
  };
  constexpr size_t kCacheSlots = 64;
  thread_local CacheEntry cache[kCacheSlots];
  uint64_t h = reinterpret_cast<uintptr_t>(ptr);
  h ^= (h >> 17) ^ (width_bytes * 0x9e3779b97f4a7c15ULL);
  h ^= (height * 0xbf58476d1ce4e5b9ULL) ^ (row_stride_bytes * 0x94d049bb133111ebULL);
  h ^= (uint64_t{box_w} << 16) ^ (uint64_t{box_h} << 8) ^ uint64_t{swizzle_64b ? 1u : 0u};
  CacheEntry& e = cache[h & (kCacheSlots - 1)];
  if (e.valid && e.ptr == ptr && e.width_bytes == width_bytes && e.height == height &&
      e.row_stride_bytes == row_stride_bytes && e.box_w == box_w && e.box_h == box_h &&
      e.swizzle_64b == swizzle_64b && e.l2_prom == l2_prom) {
    *out = e.desc;
    return true;
  }
  CUtensorMap tmp{};
  if (!encode_tma_2d_u8(&tmp, ptr, width_bytes, height, row_stride_bytes, box_w, box_h, swizzle_64b, l2_prom)) {
    return false;
  }
  e.valid = true;
  e.ptr = ptr;
  e.width_bytes = width_bytes;
  e.height = height;
  e.row_stride_bytes = row_stride_bytes;
  e.box_w = box_w;
  e.box_h = box_h;
  e.swizzle_64b = swizzle_64b;
  e.l2_prom = l2_prom;
  e.desc = tmp;
  *out = tmp;
  return true;
}

inline bool encode_tma_3d_u8(
    CUtensorMap* desc, const void* ptr,
    uint64_t d0, uint64_t d1, uint64_t d2,
    uint64_t s1, uint64_t s2,
    uint32_t b0, uint32_t b1, uint32_t b2,
    bool swizzle_64b,
    CUtensorMapL2promotion l2_prom = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  if (!desc || !ptr || (reinterpret_cast<uintptr_t>(ptr) & 15u) != 0) return false;
  if (!d0 || !d1 || !d2 || (s1 & 15u) || (s2 & 15u)) return false;
  if (s1 < d0 || s2 < d1 * s1) return false;
  if (!b0 || b0 > 256u || (b0 & 15u) || !b1 || b1 > 256u || !b2 || b2 > 256u) return false;
  if (swizzle_64b && b0 > 64u) return false;
  PFN_cuTensorMapEncodeTiled_v12000 fn = resolve_tensor_map_encode_tiled();
  if (!fn) return false;
  const cuuint64_t gdim[3] = {d0, d1, d2};
  const cuuint64_t gstr[2] = {s1, s2};
  const cuuint32_t bdim[3] = {b0, b1, b2};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  std::memset(desc, 0, sizeof(CUtensorMap));
  return fn(desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3u, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_64b ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
            l2_prom, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline bool encode_tma_4d_u8(
    CUtensorMap* desc, const void* ptr,
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
    uint64_t s1, uint64_t s2, uint64_t s3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    bool swizzle_64b,
    CUtensorMapL2promotion l2_prom = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  if (!desc || !ptr || (reinterpret_cast<uintptr_t>(ptr) & 15u) != 0) return false;
  if (!d0 || !d1 || !d2 || !d3 || (s1 & 15u) || (s2 & 15u) || (s3 & 15u)) return false;
  if (s1 < d0 || s2 < d1 * s1 || s3 < d2 * s2) return false;
  if (!b0 || b0 > 256u || (b0 & 15u) || !b1 || b1 > 256u || !b2 || b2 > 256u || !b3 || b3 > 256u) return false;
  if (swizzle_64b && b0 > 64u) return false;
  PFN_cuTensorMapEncodeTiled_v12000 fn = resolve_tensor_map_encode_tiled();
  if (!fn) return false;
  const cuuint64_t gdim[4] = {d0, d1, d2, d3};
  const cuuint64_t gstr[3] = {s1, s2, s3};
  const cuuint32_t bdim[4] = {b0, b1, b2, b3};
  const cuuint32_t estr[4] = {1u, 1u, 1u, 1u};
  std::memset(desc, 0, sizeof(CUtensorMap));
  return fn(desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4u, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
            CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_64b ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
            l2_prom, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

inline bool encode_tma_3d_u8_cached(
    CUtensorMap* out, const void* ptr,
    uint64_t d0, uint64_t d1, uint64_t d2,
    uint64_t s1, uint64_t s2,
    uint32_t b0, uint32_t b1, uint32_t b2,
    bool swizzle_64b,
    CUtensorMapL2promotion l2_prom = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  struct E {
    bool valid = false;
    const void* ptr = nullptr;
    uint64_t d0 = 0, d1 = 0, d2 = 0, s1 = 0, s2 = 0;
    uint32_t b0 = 0, b1 = 0, b2 = 0;
    bool swz = false;
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_NONE;
    alignas(128) CUtensorMap desc{};
  };
  thread_local E cache[64];
  uint64_t h = reinterpret_cast<uintptr_t>(ptr) ^ (d2 * 0x9e3779b97f4a7c15ULL) ^ (s2 * 0xbf58476d1ce4e5b9ULL);
  E& e = cache[h & 63];
  if (e.valid && e.ptr == ptr && e.d0 == d0 && e.d1 == d1 && e.d2 == d2 && e.s1 == s1 && e.s2 == s2 &&
      e.b0 == b0 && e.b1 == b1 && e.b2 == b2 && e.swz == swizzle_64b && e.l2 == l2_prom) {
    *out = e.desc;
    return true;
  }
  CUtensorMap tmp{};
  if (!encode_tma_3d_u8(&tmp, ptr, d0, d1, d2, s1, s2, b0, b1, b2, swizzle_64b, l2_prom)) return false;
  e = {true, ptr, d0, d1, d2, s1, s2, b0, b1, b2, swizzle_64b, l2_prom, tmp};
  *out = tmp;
  return true;
}

inline bool encode_tma_4d_u8_cached(
    CUtensorMap* out, const void* ptr,
    uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3,
    uint64_t s1, uint64_t s2, uint64_t s3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    bool swizzle_64b,
    CUtensorMapL2promotion l2_prom = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  struct E {
    bool valid = false;
    const void* ptr = nullptr;
    uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    bool swz = false;
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_NONE;
    alignas(128) CUtensorMap desc{};
  };
  thread_local E cache[64];
  uint64_t h = reinterpret_cast<uintptr_t>(ptr) ^ (d3 * 0x9e3779b97f4a7c15ULL) ^ (s3 * 0xbf58476d1ce4e5b9ULL);
  E& e = cache[h & 63];
  if (e.valid && e.ptr == ptr && e.d0 == d0 && e.d1 == d1 && e.d2 == d2 && e.d3 == d3 &&
      e.s1 == s1 && e.s2 == s2 && e.s3 == s3 && e.b0 == b0 && e.b1 == b1 && e.b2 == b2 && e.b3 == b3 &&
      e.swz == swizzle_64b && e.l2 == l2_prom) {
    *out = e.desc;
    return true;
  }
  CUtensorMap tmp{};
  if (!encode_tma_4d_u8(&tmp, ptr, d0, d1, d2, d3, s1, s2, s3, b0, b1, b2, b3, swizzle_64b, l2_prom)) return false;
  e = {true, ptr, d0, d1, d2, d3, s1, s2, s3, b0, b1, b2, b3, swizzle_64b, l2_prom, tmp};
  *out = tmp;
  return true;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

__device__ __forceinline__ bool elect_one_sync() {
  uint32_t pred = 0;
  asm volatile(
      "{\n"
      "  .reg .pred p;\n"
      "  elect.sync _|p, 0xffffffff;\n"
      "  selp.b32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ void fence_proxy_async_cta() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_smem, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mbar_smem), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t mbar_smem, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(mbar_smem), "r"(tx_bytes) : "memory");
}

// Tight non-divergent polling loop on mbarrier phase parity.
__device__ __forceinline__ void mbar_wait_parity(uint32_t mbar_smem, uint32_t phase) {
  asm volatile(
      "{\n"
      "  .reg .pred P1;\n"
      "W4P_MBAR_WAIT_%=:\n"
      "  mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "  @!P1 bra W4P_MBAR_WAIT_%=;\n"
      "}\n"
      :: "r"(mbar_smem), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t smem_dst, const CUtensorMap* desc, int32_t c0, int32_t c1, uint32_t mbar_smem) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      :: "r"(smem_dst), "l"(reinterpret_cast<uint64_t>(desc)), "r"(c0), "r"(c1), "r"(mbar_smem)
      : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    uint32_t smem_dst, const CUtensorMap* desc, int32_t c0, int32_t c1, int32_t c2, uint32_t mbar_smem) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];\n"
      :: "r"(smem_dst), "l"(reinterpret_cast<uint64_t>(desc)), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_smem)
      : "memory");
}

__device__ __forceinline__ void tma_load_4d(
    uint32_t smem_dst, const CUtensorMap* desc, int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint32_t mbar_smem) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];\n"
      :: "r"(smem_dst), "l"(reinterpret_cast<uint64_t>(desc)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(mbar_smem)
      : "memory");
}

__device__ __forceinline__ void tma_load_1d(
    uint32_t smem_dst, const void* gmem_src, uint32_t bytes, uint32_t mbar_smem) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];\n"
      :: "r"(smem_dst), "l"(gmem_src), "r"(bytes), "r"(mbar_smem)
      : "memory");
}

__device__ __forceinline__ void stmatrix_x4_b16(
    uint32_t smem_dst, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
      :: "r"(smem_dst), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
      : "memory");
}

#else

__device__ __forceinline__ bool elect_one_sync() { return (threadIdx.x & 31) == 0; }
__device__ __forceinline__ void fence_proxy_async_cta() {}
__device__ __forceinline__ void mbar_init(uint32_t, uint32_t) {}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t, uint32_t) {}
__device__ __forceinline__ void mbar_wait_parity(uint32_t, uint32_t) {}
__device__ __forceinline__ void tma_load_2d(uint32_t, const CUtensorMap*, int32_t, int32_t, uint32_t) {}
__device__ __forceinline__ void tma_load_3d(uint32_t, const CUtensorMap*, int32_t, int32_t, int32_t, uint32_t) {}
__device__ __forceinline__ void tma_load_4d(uint32_t, const CUtensorMap*, int32_t, int32_t, int32_t, int32_t, uint32_t) {}
__device__ __forceinline__ void tma_load_1d(uint32_t, const void*, uint32_t, uint32_t) {}
__device__ __forceinline__ void stmatrix_x4_b16(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}

#endif

}  // namespace w4p
}  // namespace dsk
