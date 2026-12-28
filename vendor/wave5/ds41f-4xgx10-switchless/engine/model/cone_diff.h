// Diagnostic build only. Synchronous host reads perturb timing. Never emit tensor
// values or prompts; retain the SHA-256 receipts privately with the trial data.
#pragma once
#include <algorithm>
#include <cstdio>
#include <vector>
#include "attn/attn.h"
#include "common/check.h"
#include "dspark/dspark.h"
#include "model/decoder_cone.h"

namespace model::cone {
struct Diff {
  int rank, start, rows;
  cudaStream_t stream;

  void host(const char* name, int layer, const void* data, size_t bytes) const {
    uint8_t hash[32];
    dspark::dsdo_sha256(data, bytes, hash);
    char hex[65];
    for (int i = 0; i < 32; ++i) std::snprintf(hex + i * 2, 3, "%02x", unsigned(hash[i]));
    std::fprintf(stderr, "cone-diff-v1 rank=%d start=%d rows=%d layer=%d tensor=%s bytes=%zu sha256=%s\n",
                 rank, start, rows, layer, name, bytes, hex);
  }

  void device(const char* name, int layer, const void* src, size_t bytes) const {
    std::vector<uint8_t> data(bytes);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), src, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    host(name, layer, data.data(), bytes);
  }

  // The last 128 inputs in chronological order, never stale physical slots.
  void ring(const char* name, int layer, const uint8_t* src, size_t stride) const {
    constexpr int physical = attn::kRing;
    static_assert(physical == 256 && window == 128);
    const int slot = (start + rows - window) % physical;
    const int first_rows = std::min(window, physical - slot);
    std::vector<uint8_t> data(window * stride);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), src + slot * stride, first_rows * stride, cudaMemcpyDeviceToHost, stream));
    if (first_rows < window)
      CUDA_CHECK(cudaMemcpyAsync(data.data() + first_rows * stride, src, (window - first_rows) * stride,
                                 cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    host(name, layer, data.data(), data.size());
  }
};
}  // namespace model::cone
