#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "common/check.h"
#include "model/loop.h"

static void write_bin(const std::string& p, const void* data, size_t nbytes) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data), (std::streamsize)nbytes);
}

static std::vector<__nv_bfloat16> read_bf16(const std::string& p, size_t n) {
  std::vector<__nv_bfloat16> v(n);
  std::ifstream f(p, std::ios::binary);
  f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * 2));
  return v;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <adapter_dir> <in_dir> <out_dir>\n", argv[0]);
    return 1;
  }
  const std::string adir = argv[1], idir = argv[2], odir = argv[3];
  constexpr int R = 3, kHc = 4, kDim = 5120;

  // Load rank 0..3 and test entry_apply, loop_cd, wq_a, wq_b (sharded), wo_a (grouped), wo_b (row-reduced), sh_w1/w3/w2
  model::loop::State st[4];
  for (int rk = 0; rk < 4; ++rk) {
    model::loop::load(st[rk], adir.c_str(), rk, 4);
    model::loop::ensure_scratch(st[rk], R);
  }

  auto h_anc = read_bf16(idir + "/anchor.bf16", R * kHc * kDim);
  auto h_s = read_bf16(idir + "/s.bf16", R * kHc * kDim);
  auto h_x = read_bf16(idir + "/x.bf16", R * kDim);
  auto h_qr = read_bf16(idir + "/qr.bf16", R * 1280);
  auto h_o = read_bf16(idir + "/o.bf16", R * 8 * 4096);
  auto h_z = read_bf16(idir + "/z.bf16", R * 8192);

  __nv_bfloat16 *d_anc, *d_s, *d_out, *d_x, *d_y;
  CUDA_CHECK(cudaMalloc(&d_anc, h_anc.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_out, h_anc.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_y, R * 32768 * 2));
  CUDA_CHECK(cudaMemcpy(d_anc, h_anc.data(), h_anc.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

  // 1. entry_apply (p1)
  model::loop::entry_apply(d_out, d_anc, d_s, st[0].entry_for_pass(1), st[0], R, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> h_entry(h_anc.size());
  CUDA_CHECK(cudaMemcpy(h_entry.data(), d_out, h_entry.size() * 2, cudaMemcpyDeviceToHost));
  write_bin(odir + "/entry_p1.bf16", h_entry.data(), h_entry.size() * 2);

  // 2. loop_cd (omega = 0.3)
  model::loop::loop_cd(d_out, d_s, d_anc, 0.3f, R, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> h_cd(h_anc.size());
  CUDA_CHECK(cudaMemcpy(h_cd.data(), d_out, h_cd.size() * 2, cudaMemcpyDeviceToHost));
  write_bin(odir + "/loop_cd.bf16", h_cd.data(), h_cd.size() * 2);

  // 3. wq_a (replicated, L=24)
  CUDA_CHECK(cudaMemset(d_y, 0, R * 1280 * 2));
  model::loop::lora_add_bf16(d_y, d_x, st[0].core[0].wq_a, st[0].lora_mid, R, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> h_wqa(R * 1280);
  CUDA_CHECK(cudaMemcpy(h_wqa.data(), d_y, h_wqa.size() * 2, cudaMemcpyDeviceToHost));
  write_bin(odir + "/wq_a.bf16", h_wqa.data(), h_wqa.size() * 2);

  // 4. wq_b (ColumnParallel across 4 ranks, L=24)
  __nv_bfloat16* d_qr;
  CUDA_CHECK(cudaMalloc(&d_qr, h_qr.size() * 2));
  CUDA_CHECK(cudaMemcpy(d_qr, h_qr.data(), h_qr.size() * 2, cudaMemcpyHostToDevice));
  std::vector<__nv_bfloat16> h_wqb_full(R * 32768);
  for (int rk = 0; rk < 4; ++rk) {
    CUDA_CHECK(cudaMemset(d_y, 0, R * 8192 * 2));
    model::loop::lora_add_bf16(d_y, d_qr, st[rk].core[0].wq_b, st[rk].lora_mid, R, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> part(R * 8192);
    CUDA_CHECK(cudaMemcpy(part.data(), d_y, part.size() * 2, cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r)
      std::memcpy(&h_wqb_full[(size_t)r * 32768 + rk * 8192], &part[(size_t)r * 8192], 8192 * 2);
  }
  write_bin(odir + "/wq_b.bf16", h_wqb_full.data(), h_wqb_full.size() * 2);

  // 5. wo_a (2 groups per rank, L=24)
  __nv_bfloat16* d_oloc;
  CUDA_CHECK(cudaMalloc(&d_oloc, R * 2 * 4096 * 2));
  std::vector<__nv_bfloat16> h_woa_full(R * 8192);
  for (int rk = 0; rk < 4; ++rk) {
    std::vector<__nv_bfloat16> oloc(R * 8192);
    for (int r = 0; r < R; ++r)
      std::memcpy(&oloc[(size_t)r * 8192], &h_o[(size_t)r * 32768 + rk * 8192], 8192 * 2);
    CUDA_CHECK(cudaMemcpy(d_oloc, oloc.data(), oloc.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0, R * 2048 * 2));
    model::loop::grouped_woa_lora_add(d_y, d_oloc, st[rk].core[0].wo_a, st[rk].lora_mid, R, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> part(R * 2048);
    CUDA_CHECK(cudaMemcpy(part.data(), d_y, part.size() * 2, cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r)
      std::memcpy(&h_woa_full[(size_t)r * 8192 + rk * 2048], &part[(size_t)r * 2048], 2048 * 2);
  }
  write_bin(odir + "/wo_a.bf16", h_woa_full.data(), h_woa_full.size() * 2);

  // 6. wo_b (RowParallel summed across 4 ranks, L=24)
  __nv_bfloat16* d_zloc;
  CUDA_CHECK(cudaMalloc(&d_zloc, R * 2048 * 2));
  std::vector<float> h_wob_sum(R * kDim, 0.f);
  for (int rk = 0; rk < 4; ++rk) {
    std::vector<__nv_bfloat16> zloc(R * 2048);
    for (int r = 0; r < R; ++r)
      std::memcpy(&zloc[(size_t)r * 2048], &h_z[(size_t)r * 8192 + rk * 2048], 2048 * 2);
    CUDA_CHECK(cudaMemcpy(d_zloc, zloc.data(), zloc.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0, R * kDim * 2));
    model::loop::lora_add_bf16(d_y, d_zloc, st[rk].core[0].wo_b, st[rk].lora_mid, R, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> part(R * kDim);
    CUDA_CHECK(cudaMemcpy(part.data(), d_y, part.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < part.size(); ++i) h_wob_sum[i] += __bfloat162float(part[i]);
  }
  std::vector<__nv_bfloat16> h_wob_bf(R * kDim);
  for (size_t i = 0; i < h_wob_bf.size(); ++i) h_wob_bf[i] = __float2bfloat16(h_wob_sum[i]);
  write_bin(odir + "/wo_b.bf16", h_wob_bf.data(), h_wob_bf.size() * 2);

  for (int rk = 0; rk < 4; ++rk) model::loop::free_state(st[rk]);
  std::printf("LOOP_PARITY_DUMP_OK\n");
  return 0;
}
