#pragma once
#include <cstdint>

namespace dsk::native_unpack {
// MXFP4 weights are already packed in checkpoint order. Place each nibble in
// bits 2..5 of its own byte, without converting, rounding or reordering K.
#ifdef __CUDACC__
#define DS_UNPACK_INLINE __device__ __forceinline__
#else
#define DS_UNPACK_INLINE inline
#endif
DS_UNPACK_INLINE void expand8(uint32_t word, uint32_t& first, uint32_t& second) {
  const uint32_t even = (word << 2) & 0x3c3c3c3cu;
  const uint32_t odd = (word >> 2) & 0x3c3c3c3cu;
#ifdef __CUDACC__
  first = __byte_perm(even, odd, 0x5140);
  second = __byte_perm(even, odd, 0x7362);
#else
  // Host emulation of the two PRMT selectors, for systems without a GPU.
  auto perm = [&](unsigned sel) {
    const uint64_t bytes = (uint64_t(odd) << 32) | even;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i, sel >>= 4)
      out |= uint32_t((bytes >> (8 * (sel & 7))) & 255) << (8 * i);
    return out;
  };
  first = perm(0x5140);
  second = perm(0x7362);
#endif
}
#undef DS_UNPACK_INLINE
}  // namespace dsk::native_unpack
