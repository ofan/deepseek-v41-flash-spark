// Wave 4 Track Q: Reusable Blackwell (sm_121a) Thread Block Cluster launch, DSMEM (mapa),
// mbarrier, and TMA multicast primitives. Self-contained header with zero external wave deps.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace w4q {

// ---------------------------------------------------------------------------
// Host helpers: cluster capability query, cached occupancy check, and launch
// ---------------------------------------------------------------------------

inline bool cluster_launch_supported(int dev = 0) {
  static int cached[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  if (dev >= 0 && dev < 8 && cached[dev] >= 0) return cached[dev] == 1;
  int v = 0;
  cudaError_t err = cudaDeviceGetAttribute(&v, cudaDevAttrClusterLaunch, dev);
  int ok = (err == cudaSuccess && v == 1) ? 1 : 0;
  if (dev >= 0 && dev < 8) cached[dev] = ok;
  return ok == 1;
}

template <class Kernel>
inline int max_potential_cluster_size(Kernel kernel, dim3 grid, dim3 block, size_t smem,
                                      int cluster_x, int cluster_y) {
  struct CacheEntry {
    const void* fn;
    uint32_t threads;
    size_t smem;
    int cx, cy;
    int max_cs;
  };
  static CacheEntry cache[32]{};
  static int next_slot = 0;
  const void* fn = reinterpret_cast<const void*>(kernel);
  const uint32_t threads = block.x * block.y * block.z;
  for (int i = 0; i < 32; ++i) {
    if (cache[i].fn == fn && cache[i].threads == threads && cache[i].smem == smem &&
        cache[i].cx == cluster_x && cache[i].cy == cluster_y) {
      return cache[i].max_cs;
    }
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned int>(cluster_x);
  attr[0].val.clusterDim.y = static_cast<unsigned int>(cluster_y);
  attr[0].val.clusterDim.z = 1u;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  int max_cs = 0;
  cudaError_t err = cudaOccupancyMaxPotentialClusterSize(&max_cs, kernel, &cfg);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    max_cs = 0;
  }
  cache[next_slot & 31] = CacheEntry{fn, threads, smem, cluster_x, cluster_y, max_cs};
  ++next_slot;
  return max_cs;
}

template <class Kernel>
inline bool can_launch_cluster(Kernel kernel, dim3 grid, dim3 block, size_t smem,
                               int cluster_x, int cluster_y) {
  const int cs = cluster_x * cluster_y;
  if (cs <= 1 || cluster_x <= 0 || cluster_y <= 0) return false;
  if (!cluster_launch_supported(0)) return false;
  if ((grid.x % static_cast<unsigned int>(cluster_x)) != 0u) return false;
  if ((grid.y % static_cast<unsigned int>(cluster_y)) != 0u) return false;
  return max_potential_cluster_size(kernel, grid, block, smem, cluster_x, cluster_y) >= cs;
}

template <class... KArgs, class... Args>
inline cudaError_t launch_cluster_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                                      cudaStream_t stream, int cluster_x, int cluster_y, bool pdl,
                                      Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;

  cudaLaunchAttribute attrs[2]{};
  int num_attrs = 0;
  const bool use_cluster = can_launch_cluster(kernel, grid, block, smem, cluster_x, cluster_y);
  if (use_cluster) {
    attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
    attrs[num_attrs].val.clusterDim.x = static_cast<unsigned int>(cluster_x);
    attrs[num_attrs].val.clusterDim.y = static_cast<unsigned int>(cluster_y);
    attrs[num_attrs].val.clusterDim.z = 1u;
    ++num_attrs;
  }
  if (pdl) {
    attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++num_attrs;
  }
  cfg.attrs = num_attrs > 0 ? attrs : nullptr;
  cfg.numAttrs = num_attrs;
  return cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

// ---------------------------------------------------------------------------
// Host helper: dynamic cuTensorMapEncodeTiled lookup (no link dep on -lcuda)
// ---------------------------------------------------------------------------

using PfnCuTensorMapEncodeTiled = CUresult(CUDAAPI*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline PfnCuTensorMapEncodeTiled get_cuTensorMapEncodeTiled() {
  static PfnCuTensorMapEncodeTiled fn = nullptr;
  static bool resolved = false;
  if (!resolved) {
    resolved = true;
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult st = cudaDriverEntryPointSymbolNotFound;
    cudaError_t err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000,
                                                       cudaEnableDefault, &st);
    if (err == cudaSuccess && st == cudaDriverEntryPointSuccess && sym != nullptr) {
      fn = reinterpret_cast<PfnCuTensorMapEncodeTiled>(sym);
    } else {
      (void)cudaGetLastError();
    }
  }
  return fn;
}

inline bool encode_tma_2d_u8(CUtensorMap* out, const void* base, uint64_t dim0, uint64_t dim1,
                             uint64_t stride1_bytes, uint32_t box0, uint32_t box1,
                             CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE,
                             CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  auto fn = get_cuTensorMapEncodeTiled();
  if (!fn || !out || !base) return false;
  if ((reinterpret_cast<uintptr_t>(base) & 15u) != 0u) return false;
  if ((stride1_bytes & 15u) != 0u) return false;
  cuuint64_t gdim[2] = {dim0, dim1};
  cuuint64_t gstr[1] = {stride1_bytes};
  cuuint32_t bdim[2] = {box0, box1};
  cuuint32_t estr[2] = {1u, 1u};
  CUresult r = fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), gdim, gstr, bdim,
                  estr, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2p,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

inline bool encode_tma_4d_u8(CUtensorMap* out, const void* base,
                             uint64_t dim0, uint64_t dim1, uint64_t dim2, uint64_t dim3,
                             uint64_t stride1_bytes, uint64_t stride2_bytes, uint64_t stride3_bytes,
                             uint32_t box0, uint32_t box1, uint32_t box2, uint32_t box3,
                             CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE,
                             CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  auto fn = get_cuTensorMapEncodeTiled();
  if (!fn || !out || !base) return false;
  if ((reinterpret_cast<uintptr_t>(base) & 15u) != 0u) return false;
  if (((stride1_bytes | stride2_bytes | stride3_bytes) & 15u) != 0u) return false;
  cuuint64_t gdim[4] = {dim0, dim1, dim2, dim3};
  cuuint64_t gstr[3] = {stride1_bytes, stride2_bytes, stride3_bytes};
  cuuint32_t bdim[4] = {box0, box1, box2, box3};
  cuuint32_t estr[4] = {1u, 1u, 1u, 1u};
  CUresult r = fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, const_cast<void*>(base), gdim, gstr, bdim,
                  estr, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2p,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

// ---------------------------------------------------------------------------
// Device inline PTX primitives (Hopper/Blackwell sm_90+ / sm_121a)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t cluster_ctarank() {
#if __CUDA_ARCH__ >= 900
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
#else
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t cluster_nctarank() {
#if __CUDA_ARCH__ >= 900
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r));
  return r;
#else
  return 1u;
#endif
}

__device__ __forceinline__ void cluster_arrive() {
#if __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
#if __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ void cluster_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ uint32_t dsmem_map(uint32_t smem_addr, uint32_t peer_rank) {
#if __CUDA_ARCH__ >= 900
  uint32_t mapped;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(smem_addr), "r"(peer_rank));
  return mapped;
#else
  (void)peer_rank;
  return smem_addr;
#endif
}

__device__ __forceinline__ float dsmem_ld_f32(uint32_t peer_addr) {
#if __CUDA_ARCH__ >= 900
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(peer_addr));
  return v;
#else
  return *reinterpret_cast<const float*>(__cvta_shared_to_generic(peer_addr));
#endif
}

__device__ __forceinline__ float2 dsmem_ld_v2_f32(uint32_t peer_addr) {
#if __CUDA_ARCH__ >= 900
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(peer_addr));
  return v;
#else
  return *reinterpret_cast<const float2*>(__cvta_shared_to_generic(peer_addr));
#endif
}

__device__ __forceinline__ float4 dsmem_ld_v4_f32(uint32_t peer_addr) {
#if __CUDA_ARCH__ >= 900
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(peer_addr));
  return v;
#else
  return *reinterpret_cast<const float4*>(__cvta_shared_to_generic(peer_addr));
#endif
}

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
#if __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_cta_addr, uint32_t count) {
#if __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mbar_cta_addr), "r"(count) : "memory");
#else
  (void)mbar_cta_addr;
  (void)count;
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx_cta(uint32_t mbar_cta_addr, uint32_t tx_bytes) {
#if __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               ::"r"(mbar_cta_addr), "r"(tx_bytes)
               : "memory");
#else
  (void)mbar_cta_addr;
  (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbar_arrive_expect_tx_cluster(uint32_t mbar_cluster_addr, uint32_t tx_bytes) {
#if __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
               ::"r"(mbar_cluster_addr), "r"(tx_bytes)
               : "memory");
#else
  (void)mbar_cluster_addr;
  (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbar_arrive_cluster(uint32_t mbar_cluster_addr) {
#if __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(mbar_cluster_addr) : "memory");
#else
  (void)mbar_cluster_addr;
#endif
}

__device__ __forceinline__ void mbar_wait_parity(uint32_t mbar_cta_addr, uint32_t phase) {
#if __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n"
      ".reg .pred P_W4Q;\n"
      "W4Q_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P_W4Q, [%0], %1;\n"
      "@P_W4Q bra.uni W4Q_DONE_%=;\n"
      "bra.uni W4Q_WAIT_%=;\n"
      "W4Q_DONE_%=:\n"
      "}\n"
      ::"r"(mbar_cta_addr), "r"(phase)
      : "memory");
#else
  (void)mbar_cta_addr;
  (void)phase;
#endif
}

// Single-CTA 2D TMA load (for non-multicast comparison or fallback)
__device__ __forceinline__ void tma_load_2d(uint32_t smem_dst, const CUtensorMap* tmap,
                                            int32_t c0, int32_t c1, uint32_t mbar_cta_addr) {
#if __CUDA_ARCH__ >= 900
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%2, %3}], [%4];\n"
      ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_cta_addr)
      : "memory");
#else
  (void)smem_dst;
  (void)tmap;
  (void)c0;
  (void)c1;
  (void)mbar_cta_addr;
#endif
}

// Cluster multicast 2D TMA load: broadcasts tile to all CTAs selected by cta_mask.
// Caller invariant:
//   1. After mbar_init, call fence_proxy_async_shared_cta() and cluster sync.
//   2. ALL CTAs in cta_mask MUST call mbar_arrive_expect_tx_cta on their local mbarrier
//      at the same shared-memory offset as mbar_cta_addr.
//   3. Issue cp.async.bulk.tensor.2d...multicast::cluster from ONE elected CTA/thread.
__device__ __forceinline__ void tma_load_2d_mcast(uint32_t smem_dst, const CUtensorMap* tmap,
                                                  int32_t c0, int32_t c1, uint32_t mbar_cta_addr,
                                                  uint16_t cta_mask) {
#if __CUDA_ARCH__ >= 900
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
      " [%0], [%1, {%2, %3}], [%4], %5;\n"
      ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(mbar_cta_addr), "h"(cta_mask)
      : "memory");
#else
  (void)smem_dst;
  (void)tmap;
  (void)c0;
  (void)c1;
  (void)mbar_cta_addr;
  (void)cta_mask;
#endif
}

// Cluster multicast 4D TMA load (used for tiled [N/8][KT][8][64] FP8 weights).
__device__ __forceinline__ void tma_load_4d_mcast(uint32_t smem_dst, const CUtensorMap* tmap,
                                                  int32_t c0, int32_t c1, int32_t c2, int32_t c3,
                                                  uint32_t mbar_cta_addr, uint16_t cta_mask) {
#if __CUDA_ARCH__ >= 900
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
      " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
      ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(mbar_cta_addr), "h"(cta_mask)
      : "memory");
#else
  (void)smem_dst;
  (void)tmap;
  (void)c0;
  (void)c1;
  (void)c2;
  (void)c3;
  (void)mbar_cta_addr;
  (void)cta_mask;
#endif
}

}  // namespace w4q
