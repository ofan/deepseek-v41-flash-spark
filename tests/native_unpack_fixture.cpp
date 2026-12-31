// Build with c++ for host PRMT emulation or nvcc -x cu for the actual intrinsic.
#include "kernels/native_unpack.h"
#include <cstdio>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define ON_DEVICE __device__
#else
#define ON_DEVICE
#endif

ON_DEVICE bool matches(uint32_t word) {
  uint32_t a, b;
  dsk::native_unpack::expand8(word, a, b);
  for (int i = 0; i < 8; ++i) {
    const unsigned expected = ((word >> (4 * i)) & 15) << 2;
    if ((((i < 4 ? a : b) >> (8 * (i % 4))) & 255) != expected) return false;
  }
  return true;
}
// Sweep every two-byte pattern at both half-word positions, with differing
// neighbours to catch cross-half leakage, sign-bit and endianness mistakes.
ON_DEVICE bool check(unsigned i) {
  return matches((i << 16) | (i ^ 0xffffu)) && matches(i) && matches(i << 16) &&
         matches(i * 2654435761u);
}
#ifdef __CUDACC__
__global__ void test(int* failures) {
  if (!check(blockIdx.x * blockDim.x + threadIdx.x)) atomicAdd(failures, 1);
}
#endif
int main() {
#ifdef __CUDACC__
  int* errors = nullptr;
  int failed = -1;
  if (cudaMalloc(&errors, sizeof(int)) != cudaSuccess || cudaMemset(errors, 0, sizeof(int)) != cudaSuccess) return 2;
  test<<<256, 256>>>(errors);
  if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(&failed, errors, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(errors) != cudaSuccess) return 2;
  if (failed != 0) return 1;
  std::puts("device unpack: 262144 words matched");
#else
  for (unsigned i = 0; i < 65536; ++i) if (!check(i)) return 1;
  std::puts("host unpack: 262144 words matched");
#endif
}
