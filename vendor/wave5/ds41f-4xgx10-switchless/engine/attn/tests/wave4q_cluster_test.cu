// Wave 4 Track Q verification & microbenchmark suite for sm_121a Blackwell Thread Block Clusters:
//   (a) cudaLaunchKernelEx cluster launch + CUDA Graph capture & replay (10 replays, PDL=0/1)
//   (b) DSMEM split-KV sparse_attn parity (BF16 + FP8 out_q/out_s) + timing (R=1,2,4,8, topk=2048)
//   (c) native single-CTA 4D TMA (UTMALDG.4D, DSGB10_CLUSTER_GEMM=2) gemm_fp8_cert_coarse parity + timing
//   (d) 2-CTA DSMEM split-K FP8 GEMV probe vs baseline k_gemv_fp8 (N=256, K=6144)
// Keeps peak GPU allocation well under 1.5 GiB (~400 MiB max).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w4q_cluster.cuh"

namespace {

// ---------------------------------------------------------------------------
// (a) Simple cluster DSMEM kernel for launch & CUDA Graph capture test
// ---------------------------------------------------------------------------
__global__ void k_w4q_graph_probe(const float* in, float* out) {
  extern __shared__ __align__(128) uint8_t smem[];
  float* s = reinterpret_cast<float*>(smem);
  const uint32_t rank = w4q::cluster_ctarank();
  const uint32_t nrank = w4q::cluster_nctarank();
  const uint32_t cid = blockIdx.x / nrank;
  if (threadIdx.x < 16) {
    s[threadIdx.x] = in[(cid * nrank + rank) * 16 + threadIdx.x];
  }
  w4q::cluster_arrive();
  w4q::cluster_wait();
  if (rank == 0 && threadIdx.x < 16) {
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(s) + (uint32_t)threadIdx.x * 4u;
    float sum = 0.f;
    for (uint32_t r = 0; r < nrank; ++r) {
      sum += w4q::dsmem_ld_f32(w4q::dsmem_map(base, r));
    }
    out[cid * 16 + threadIdx.x] = sum;
  }
  w4q::cluster_arrive();
  w4q::cluster_wait();
}

// ---------------------------------------------------------------------------
// (d) 2-CTA DSMEM split-K FP8 GEMV probe (matches k_gemv_fp8 tiled MMA math)
// ---------------------------------------------------------------------------
template <int WN, int WK>
__global__ void __launch_bounds__(WN * WK * 32, 1)
    k_gemv_fp8_dsmem_splitk(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                            const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int N, int K,
                            __nv_bfloat16* __restrict__ y) {
  constexpr int kRB = 8;
  constexpr int kRowsCta = WN * 8;
  extern __shared__ float red[];  // [WK][kRB][kRowsCta]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int rank = (int)w4q::cluster_ctarank();
  const int nrank = (int)w4q::cluster_nctarank();
  const int cluster_x = (int)blockIdx.x / nrank;
  const int n_cta = cluster_x * kRowsCta;
  const int n0 = n_cta + wi_n * 8;
  const int KB = K / 32;
  const int P = K / 64;
  const int gwk = WK * nrank;
  const int gwi_k = rank * WK + wi_k;
  const int p0 = (P * gwi_k) / gwk;
  const int p1 = (P * (gwi_k + 1)) / gwk;

  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const int n = n0 < N ? n0 : 0;
  const uint8_t* wrow = W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t;
  const uint8_t* srow = S + (size_t)(n / 32) * KB;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M;
  const uint8_t* arow = xq + (size_t)(arow_live ? g : 0) * K + off;
  const uint8_t* srowa = xs + (size_t)(arow_live ? g : 0) * KB;
  const bool odd = lane & 1, lo = t < 2;

  constexpr int KU = 4;
  uint4 ba[KU], bb[KU];
  auto load_w = [&](uint4 (&b)[KU], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1) b[u] = dsk::ldg_stream128(wrow + (p + u) * 512);
  };
  auto comp = [&](const uint4 (&b)[KU], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int kb = 2 * (p + u);
      const uint2 a0 = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
      const uint2 a1 = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + (kb + 1) * 32)) : make_uint2(0, 0);
      const uint32_t sfa16 = (odd || !arow_live) ? 0x7F7Fu : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srowa + kb));
      const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow + kb));
      const uint4 w = b[u];
      const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
      const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2);
      const uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
      dsk::mma_e4m3_e4m3_b<0>(c, a0.x, 0u, a0.y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
      dsk::mma_e4m3_e4m3_b<1>(c, a1.x, 0u, a1.y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
    }
  };
  load_w(ba, p0);
  for (int p = p0; p < p1; p += 2 * KU) {
    if (p + KU < p1) load_w(bb, p + KU);
    comp(ba, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
    comp(bb, p + KU);
  }
  const int rcol = wi_n * 8 + 2 * t;
  *reinterpret_cast<float2*>(&red[(wi_k * kRB + g) * kRowsCta + rcol]) = make_float2(c[0], c[1]);
  __syncthreads();
  constexpr int kPairs = kRowsCta >> 1;
  float* local_out = red;
  float lv0 = 0.f, lv1 = 0.f;
  const bool active = threadIdx.x < M * kPairs;
  int lm = 0, lr2 = 0;
  if (active) {
    lm = threadIdx.x / kPairs;
    lr2 = (threadIdx.x - lm * kPairs) << 1;
    for (int j = 0; j < WK; ++j) {
      const float2 pv = *reinterpret_cast<const float2*>(&red[(j * kRB + lm) * kRowsCta + lr2]);
      lv0 += pv.x;
      lv1 += pv.y;
    }
  }
  __syncthreads();
  if (active) {
    *reinterpret_cast<float2*>(&local_out[lm * kRowsCta + lr2]) = make_float2(lv0, lv1);
  }
  w4q::cluster_arrive();
  w4q::cluster_wait();
  if (rank == 0 && active && n_cta + lr2 < N) {
    const uint32_t peer_base = w4q::dsmem_map((uint32_t)__cvta_generic_to_shared(local_out), 1u);
    const float2 p1v = w4q::dsmem_ld_v2_f32(peer_base + (uint32_t)((lm * kRowsCta + lr2) * 4));
    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)lm * N + n_cta + lr2) =
        __floats2bfloat162_rn(lv0 + p1v.x, lv1 + p1v.y);
  }
  w4q::cluster_arrive();
  w4q::cluster_wait();
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------
static float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

template <class T>
static bool save_vec(const std::string& path, const std::vector<T>& v) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) return false;
  ofs.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(T)));
  return ofs.good();
}

template <class T>
static bool load_vec(const std::string& path, std::vector<T>& v) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  std::streamsize n = ifs.tellg();
  if (n < 0 || (size_t)n % sizeof(T) != 0) return false;
  v.resize((size_t)n / sizeof(T));
  ifs.seekg(0);
  ifs.read(reinterpret_cast<char*>(v.data()), n);
  return ifs.good();
}

static float median_ms(std::vector<float>& ms) {
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

static std::vector<float2> make_rope_table(int max_pos) {
  std::vector<float2> tab((size_t)max_pos * 32);
  for (int p = 0; p < max_pos; ++p) {
    for (int i = 0; i < 32; ++i) {
      float inv_freq = std::pow(10000.0f, -2.0f * (float)i / 64.0f);
      float ang = (float)p * inv_freq;
      tab[(size_t)p * 32 + i] = make_float2(std::cos(ang), std::sin(ang));
    }
  }
  return tab;
}

static uint16_t f32_to_bf16(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

static uint8_t f32_to_e4m3(float f) {
  return (uint8_t)__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
}

static uint8_t f32_to_e2m1(float f) {
  static const float vals[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  uint8_t sign = f < 0.f ? 8u : 0u;
  float a = std::fabs(f);
  int best = 0;
  float bd = std::fabs(a - vals[0]);
  for (int i = 1; i < 8; ++i) {
    float d = std::fabs(a - vals[i]);
    if (d < bd) bd = d, best = i;
  }
  return (uint8_t)(sign | best);
}

// ---------------------------------------------------------------------------
// Test (a): Cluster launch + CUDA Graph capture & replay (10 replays)
// ---------------------------------------------------------------------------
static int test_graph_capture(cudaStream_t st) {
  int dev = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int cl_attr = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&cl_attr, cudaDevAttrClusterLaunch, dev));
  printf("[A] Device: %s (sm_%d%d), SMs=%d, cudaDevAttrClusterLaunch=%d\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, cl_attr);

  constexpr int kClusters = 4;
  int fails = 0;
  for (int cs : {2, 4}) {
    const int ncta = kClusters * cs;
    std::vector<float> hin((size_t)ncta * 16);
    for (size_t i = 0; i < hin.size(); ++i) hin[i] = (float)((int)(i % 97) - 48) * 0.25f;
    float *din = nullptr, *dout = nullptr;
    CUDA_CHECK(cudaMalloc(&din, hin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dout, (size_t)kClusters * 16 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(din, hin.data(), hin.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (int pdl : {0, 1}) {
      cudaGraph_t g = nullptr;
      cudaGraphExec_t ge = nullptr;
      cudaError_t e_beg = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
      cudaError_t e_k = w4q::launch_cluster_pdl(k_w4q_graph_probe, dim3(ncta, 1), dim3(128), 128, st, cs, 1,
                                                pdl != 0, din, dout);
      cudaError_t e_end = cudaStreamEndCapture(st, &g);
      cudaError_t e_inst = (e_end == cudaSuccess && g) ? cudaGraphInstantiate(&ge, g, 0) : e_end;
      int bad = 0;
      if (e_beg == cudaSuccess && e_k == cudaSuccess && e_end == cudaSuccess && e_inst == cudaSuccess) {
        std::vector<float> hout((size_t)kClusters * 16);
        for (int rep = 0; rep < 10; ++rep) {
          CUDA_CHECK(cudaMemsetAsync(dout, 0, (size_t)kClusters * 16 * sizeof(float), st));
          CUDA_CHECK(cudaGraphLaunch(ge, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          CUDA_CHECK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
          for (int c = 0; c < kClusters; ++c) {
            for (int j = 0; j < 16; ++j) {
              float exp = 0.f;
              for (int r = 0; r < cs; ++r) exp += hin[(c * cs + r) * 16 + j];
              if (hout[c * 16 + j] != exp) ++bad;
            }
          }
        }
      } else {
        ++bad;
      }
      printf("[A] Graph cs=%dx1 pdl=%d: beg=%s launch=%s end=%s inst=%s replays=10 mismatches=%d\n",
             cs, pdl, cudaGetErrorString(e_beg), cudaGetErrorString(e_k), cudaGetErrorString(e_end),
             cudaGetErrorString(e_inst), bad);
      if (bad) ++fails;
      if (ge) CUDA_CHECK(cudaGraphExecDestroy(ge));
      if (g) CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaFree(din));
    CUDA_CHECK(cudaFree(dout));
  }
  return fails;
}

// ---------------------------------------------------------------------------
// Test (b): sparse_attn cluster DSMEM split-KV parity & timing
// ---------------------------------------------------------------------------
static int test_sparse_attn(cudaStream_t st, bool sanitize, const std::string& save_dir,
                            const std::string& check_dir, int attn_splits_req, int attn_cap_req,
                            int attn_topk_req, float attn_tol, const char* tag) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int kMaxR = sanitize ? 4 : 8;
  const int kTopk = attn_topk_req > 0 ? attn_topk_req : (sanitize ? 256 : 2048);
  const int kCap = attn_cap_req > 0 ? attn_cap_req : (sanitize ? 1024 : 4096);
  const char* cl_env = std::getenv("DSGB10_CLUSTER_ATTN");
  const int cl_mode = (cl_env && *cl_env) ? std::atoi(cl_env) : 0;
  const int kMaxPos = 256;
  const int kMaxSplits = 16;

  auto h_tab = make_rope_table(kMaxPos);
  std::vector<uint16_t> h_q((size_t)kMaxR * attn::kHeads * attn::kHead);
  for (auto& x : h_q) x = f32_to_bf16(dist(rng) * 0.5f);
  std::vector<int> h_pos(kMaxR);
  for (int r = 0; r < kMaxR; ++r) h_pos[r] = 150 + r * 3;
  std::vector<float> h_sink(attn::kHeads);
  for (int h = 0; h < attn::kHeads; ++h) h_sink[h] = -1.0f + 0.1f * h;

  std::vector<uint8_t> h_wkv((size_t)attn::kRing * attn::kHead);
  std::vector<uint8_t> h_wsc((size_t)attn::kRing * 16);
  for (auto& x : h_wkv) x = f32_to_e4m3(dist(rng));
  for (auto& x : h_wsc) x = 126 + (rng() & 3);

  std::vector<uint8_t> h_ckv((size_t)kCap * (attn::kHead / 2));
  std::vector<uint8_t> h_csc((size_t)kCap * 32);
  for (size_t i = 0; i < h_ckv.size(); ++i) {
    uint8_t lo = f32_to_e2m1(dist(rng) * 2.0f);
    uint8_t hi = f32_to_e2m1(dist(rng) * 2.0f);
    h_ckv[i] = (uint8_t)(lo | (hi << 4));
  }
  for (auto& x : h_csc) x = f32_to_e4m3(0.125f + std::fabs(dist(rng)) * 0.5f);

  std::vector<int> h_topk((size_t)kMaxR * kTopk);
  for (int r = 0; r < kMaxR; ++r) {
    for (int i = 0; i < kTopk; ++i) {
      h_topk[(size_t)r * kTopk + i] = (r == kMaxR - 1 && i >= kTopk - 17) ? -1 : (int)((r * 131 + i * 7) % kCap);
    }
  }

  float2* d_tab = nullptr;
  uint16_t *d_q = nullptr, *d_out = nullptr;
  uint8_t *d_wkv = nullptr, *d_wsc = nullptr, *d_ckv = nullptr, *d_csc = nullptr, *d_oq = nullptr, *d_os = nullptr;
  int *d_pos = nullptr, *d_topk = nullptr;
  float *d_sink = nullptr, *d_po = nullptr, *d_pml = nullptr;
  uint8_t* d_flush = nullptr;

  const size_t flush_bytes = sanitize ? 0 : (64ull << 20);
  CUDA_CHECK(cudaMalloc(&d_tab, h_tab.size() * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(uint16_t)));
  CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(uint16_t)));
  CUDA_CHECK(cudaMalloc(&d_oq, h_q.size()));
  CUDA_CHECK(cudaMalloc(&d_os, (size_t)kMaxR * attn::kHeads * (attn::kHead / 32)));
  CUDA_CHECK(cudaMalloc(&d_wkv, h_wkv.size()));
  CUDA_CHECK(cudaMalloc(&d_wsc, h_wsc.size()));
  CUDA_CHECK(cudaMalloc(&d_ckv, h_ckv.size()));
  CUDA_CHECK(cudaMalloc(&d_csc, h_csc.size()));
  CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_topk, h_topk.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_po, (size_t)kMaxR * kMaxSplits * attn::kHeads * attn::kHead * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_pml, (size_t)kMaxR * kMaxSplits * attn::kHeads * 2 * sizeof(float)));
  if (flush_bytes) CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));

  CUDA_CHECK(cudaMemcpy(d_tab, h_tab.data(), h_tab.size() * sizeof(float2), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), h_csc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

  attn::Window win{d_wkv, d_wsc, attn::kRing - 1, 0, nullptr, 0, 0};
  attn::Compressed ckv{d_ckv, d_csc, kCap, nullptr, 0, 0};
  attn::AttnScratch scratch{d_po, d_pml, kMaxSplits};

  int fails = 0;
  std::vector<int> rs = sanitize ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  for (int R : rs) {
    int sp = attn_splits_req;
    if (sp < 0) {
      int nblocks = 2 + kTopk / 64;
      int per = (R * nblocks + 47) / 48;
      sp = std::min(kMaxSplits, (nblocks + per - 1) / per);
    }
    CUDA_CHECK(cudaMemsetAsync(d_out, 0, (size_t)R * attn::kHeads * attn::kHead * sizeof(uint16_t), st));
    CUDA_CHECK(cudaMemsetAsync(d_oq, 0, (size_t)R * attn::kHeads * attn::kHead, st));
    CUDA_CHECK(cudaMemsetAsync(d_os, 0, (size_t)R * attn::kHeads * (attn::kHead / 32), st));
    attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_topk, kTopk, d_sink, d_out, sp, scratch, st, true,
                      d_oq, d_os);
    CUDA_CHECK(cudaStreamSynchronize(st));

    const size_t n_el = (size_t)R * attn::kHeads * attn::kHead;
    const size_t n_sc = (size_t)R * attn::kHeads * (attn::kHead / 32);
    std::vector<uint16_t> h_out(n_el);
    std::vector<uint8_t> h_oq(n_el), h_os(n_sc);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n_el * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_oq.data(), d_oq, n_el, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_os.data(), d_os, n_sc, cudaMemcpyDeviceToHost));

    if (!save_dir.empty()) {
      save_vec(save_dir + "/attn_r" + std::to_string(R) + ".bf16", h_out);
      save_vec(save_dir + "/attn_r" + std::to_string(R) + ".oq", h_oq);
      save_vec(save_dir + "/attn_r" + std::to_string(R) + ".os", h_os);
    }
    if (!check_dir.empty()) {
      std::vector<uint16_t> ref;
      std::vector<uint8_t> ref_q, ref_s;
      if (load_vec(check_dir + "/attn_r" + std::to_string(R) + ".bf16", ref) &&
          load_vec(check_dir + "/attn_r" + std::to_string(R) + ".oq", ref_q) &&
          load_vec(check_dir + "/attn_r" + std::to_string(R) + ".os", ref_s)) {
        float max_abs = 0.f;
        int bf16_diff = 0, fp8_diff = 0, sc_diff = 0;
        for (size_t i = 0; i < n_el; ++i) {
          float d = std::fabs(bf16_to_f32(h_out[i]) - bf16_to_f32(ref[i]));
          if (d > max_abs) max_abs = d;
          if (h_out[i] != ref[i]) ++bf16_diff;
          if (h_oq[i] != ref_q[i]) ++fp8_diff;
        }
        for (size_t i = 0; i < n_sc; ++i) if (h_os[i] != ref_s[i]) ++sc_diff;
        printf("[B:%s] R=%d cap=%d topk=%d parity: max_abs=%.6e (tol=%.1e) bf16_diff=%d/%zu fp8_diff=%d sc_diff=%d\n",
               tag, R, kCap, kTopk, max_abs, attn_tol, bf16_diff, n_el, fp8_diff, sc_diff);
        if (max_abs > attn_tol) ++fails;
      }
    }

    if (!sanitize) {
      cudaGraph_t g = nullptr;
      cudaGraphExec_t ge = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      attn::sparse_attn(d_q, d_pos, {}, R, d_tab, win, ckv, d_topk, kTopk, d_sink, d_out, sp, scratch, st, true,
                        nullptr, nullptr);
      CUDA_CHECK(cudaStreamEndCapture(st, &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));

      size_t n_nodes = 0;
      CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n_nodes));
      std::vector<cudaGraphNode_t> nodes(n_nodes);
      if (n_nodes > 0) CUDA_CHECK(cudaGraphGetNodes(g, nodes.data(), &n_nodes));
      cudaKernelNodeParams kp{};
      cudaKernelNodeAttrValue av{};
      if (n_nodes >= 1) {
        CUDA_CHECK(cudaGraphKernelNodeGetParams(nodes[0], &kp));
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[0], cudaKernelNodeAttributeClusterDimension, &av));
      }
      const int nblocks = 2 + kTopk / 64;
      const bool got_cl4 = (n_nodes == 1 && kp.gridDim.x == 4 && kp.gridDim.y == (unsigned)R &&
                            av.clusterDim.x == 4);
      bool route_ok = true;
      if (cl_mode == 3) {
        const bool expect_cl4 = (R >= 4 && R <= 8 && kCap >= 16384 && nblocks >= 16);
        route_ok = (got_cl4 == expect_cl4);
        if (!route_ok) ++fails;
      }

      std::vector<float> t_warm, t_cold;
      for (int i = 0; i < 3; ++i) CUDA_CHECK(cudaGraphLaunch(ge, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int i = 0; i < 30; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ge, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_warm.push_back(ms);
      }
      for (int i = 0; i < 20; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_flush, i & 0xFF, flush_bytes, st));
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ge, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_cold.push_back(ms);
      }
      printf("[B:%s] R=%d cap=%d topk=%d nblocks=%d splits=%d nodes=%zu grid=(%u,%u) cdim=%u cl4=%d route=%s warm=%.2f us cold=%.2f us graph=OK\n",
             tag, R, kCap, kTopk, nblocks, sp, n_nodes, kp.gridDim.x, kp.gridDim.y, av.clusterDim.x,
             got_cl4 ? 1 : 0, route_ok ? "OK" : "FAIL", median_ms(t_warm) * 1000.f, median_ms(t_cold) * 1000.f);
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(g));
    }
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  if (d_flush) CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_pml));
  CUDA_CHECK(cudaFree(d_po));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_topk));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_csc));
  CUDA_CHECK(cudaFree(d_ckv));
  CUDA_CHECK(cudaFree(d_wsc));
  CUDA_CHECK(cudaFree(d_wkv));
  CUDA_CHECK(cudaFree(d_os));
  CUDA_CHECK(cudaFree(d_oq));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_tab));
  return fails;
}

// ---------------------------------------------------------------------------
// Test (c): native single-CTA 4D TMA (UTMALDG.4D) k_gemm_fp8_cert_coarse parity & timing
// ---------------------------------------------------------------------------
static int test_cert_gemm(cudaStream_t st, bool sanitize, bool cert_small, const std::string& save_dir,
                          const std::string& check_dir, const char* tag) {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> f_d(0.01f, 0.5f);

  const bool small = sanitize || cert_small;
  const int N = small ? 2048 : 32768;
  const int K = small ? 512 : 5120;
  const int maxM = small ? 256 : 1024;
  const int n_tiles = N >> 3;

  auto rand_e4m3 = [&]() -> uint8_t { return f32_to_e4m3((f_d(rng) - 0.25f) * 4.0f); };
  std::vector<uint8_t> h_xq((size_t)maxM * K);
  std::vector<uint8_t> h_xs((size_t)maxM * (K / 32));
  std::vector<uint8_t> h_w8((size_t)N * K);
  std::vector<uint8_t> h_s8((size_t)(N / 32) * (K / 32));
  std::vector<float> h_bw(N), h_bw8(N);
  std::vector<dsk::CertWideRow> h_meta(maxM);
  for (auto& v : h_xq) v = rand_e4m3();
  for (auto& v : h_xs) v = 124 + (rng() & 3);
  for (auto& v : h_w8) v = rand_e4m3();
  for (auto& v : h_s8) v = 124 + (rng() & 3);
  for (int i = 0; i < N; ++i) {
    h_bw[i] = f_d(rng) * 0.1f;
    h_bw8[i] = f_d(rng) * 0.05f;
  }
  for (int r = 0; r < maxM; ++r) {
    dsk::CertWideRow rm{};
    rm.xn = 1.0f + 0.01f * (r & 15);
    rm.xd = 0.05f;
    rm.invT = (r & 1) ? 1.25f : 1.0f;
    rm.eps = 1e-3f;
    rm.base = 0x123456789abcdef0ull + (uint64_t)r * 997ull;
    rm.flags = (r & 1) ? 1u : 0u;
    h_meta[r] = rm;
  }

  uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_w8 = nullptr, *d_s8 = nullptr;
  float *d_bw = nullptr, *d_bw8 = nullptr, *d_htile = nullptr, *d_clog = nullptr;
  dsk::CertWideRow* d_meta = nullptr;
  uint64_t* d_cand = nullptr;
  uint8_t* d_flush = nullptr;

  const int clogM = small ? 256 : 512;
  const size_t flush_bytes = small ? 0 : (64ull << 20);
  CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
  CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size()));
  CUDA_CHECK(cudaMalloc(&d_w8, h_w8.size()));
  CUDA_CHECK(cudaMalloc(&d_s8, h_s8.size()));
  CUDA_CHECK(cudaMalloc(&d_bw, (size_t)N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_bw8, (size_t)N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_meta, (size_t)maxM * sizeof(dsk::CertWideRow)));
  CUDA_CHECK(cudaMalloc(&d_cand, (size_t)maxM * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_htile, (size_t)maxM * n_tiles * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_clog, (size_t)clogM * N * sizeof(float)));
  if (flush_bytes) CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));

  CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w8, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_s8, h_s8.data(), h_s8.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bw, h_bw.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bw8, h_bw8.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_meta, h_meta.data(), (size_t)maxM * sizeof(dsk::CertWideRow), cudaMemcpyHostToDevice));

  std::vector<int> ms_list = small ? std::vector<int>{256} : std::vector<int>{128, 256, 512, 768, 896, 1024};
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  int fails = 0;

  for (int M : ms_list) {
    const bool dump_clog = (M == clogM);
    CUDA_CHECK(cudaMemsetAsync(d_cand, 0, (size_t)M * sizeof(uint64_t), st));
    CUDA_CHECK(cudaMemsetAsync(d_htile, 0, (size_t)M * n_tiles * sizeof(float), st));
    if (dump_clog) CUDA_CHECK(cudaMemsetAsync(d_clog, 0, (size_t)M * N * sizeof(float), st));
    dsk::gemm_fp8_cert_coarse(d_xq, d_xs, M, d_w8, d_s8, N, K, 0, d_bw, d_bw8, d_meta, d_cand, d_htile,
                              dump_clog ? d_clog : nullptr, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    if (!save_dir.empty() || !check_dir.empty()) {
      std::vector<uint64_t> hc(M);
      std::vector<float> hh((size_t)M * n_tiles);
      std::vector<float> hcl(dump_clog ? (size_t)M * N : 0);
      CUDA_CHECK(cudaMemcpy(hc.data(), d_cand, (size_t)M * sizeof(uint64_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hh.data(), d_htile, (size_t)M * n_tiles * sizeof(float), cudaMemcpyDeviceToHost));
      if (dump_clog) CUDA_CHECK(cudaMemcpy(hcl.data(), d_clog, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

      if (!save_dir.empty()) {
        save_vec(save_dir + "/cert_m" + std::to_string(M) + ".cand", hc);
        save_vec(save_dir + "/cert_m" + std::to_string(M) + ".htile", hh);
        if (dump_clog) save_vec(save_dir + "/cert_m" + std::to_string(M) + ".clog", hcl);
      }
      if (!check_dir.empty()) {
        std::vector<uint64_t> rc;
        std::vector<float> rh, rcl;
        if (load_vec(check_dir + "/cert_m" + std::to_string(M) + ".cand", rc) &&
            load_vec(check_dir + "/cert_m" + std::to_string(M) + ".htile", rh)) {
          int cand_diff = 0, ht_diff = 0, cl_diff = 0;
          float ht_max = 0.f, cl_max = 0.f;
          for (int i = 0; i < M; ++i) if (hc[i] != rc[i]) ++cand_diff;
          for (size_t i = 0; i < hh.size(); ++i) {
            float d = std::fabs(hh[i] - rh[i]);
            if (d > ht_max) ht_max = d;
            if (std::memcmp(&hh[i], &rh[i], 4) != 0) ++ht_diff;
          }
          if (dump_clog && load_vec(check_dir + "/cert_m" + std::to_string(M) + ".clog", rcl)) {
            for (size_t i = 0; i < hcl.size(); ++i) {
              float d = std::fabs(hcl[i] - rcl[i]);
              if (d > cl_max) cl_max = d;
              if (std::memcmp(&hcl[i], &rcl[i], 4) != 0) ++cl_diff;
            }
          }
          printf("[C:%s] M=%d N=%d K=%d parity: cand_diff=%d htile_max=%.6e (bit_diff=%d) clog_max=%.6e (bit_diff=%d)\n",
                 tag, M, N, K, cand_diff, ht_max, ht_diff, cl_max, cl_diff);
          if (cand_diff || ht_diff || cl_diff) ++fails;
        }
      }
    }

    if (!small) {
      std::vector<float> t_warm, t_cold;
      for (int i = 0; i < 3; ++i)
        dsk::gemm_fp8_cert_coarse(d_xq, d_xs, M, d_w8, d_s8, N, K, 0, d_bw, d_bw8, d_meta, d_cand, d_htile,
                                  nullptr, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int i = 0; i < 20; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        dsk::gemm_fp8_cert_coarse(d_xq, d_xs, M, d_w8, d_s8, N, K, 0, d_bw, d_bw8, d_meta, d_cand, d_htile,
                                  nullptr, st);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_warm.push_back(ms);
      }
      for (int i = 0; i < 15; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_flush, i & 0xFF, flush_bytes, st));
        CUDA_CHECK(cudaEventRecord(ev0, st));
        dsk::gemm_fp8_cert_coarse(d_xq, d_xs, M, d_w8, d_s8, N, K, 0, d_bw, d_bw8, d_meta, d_cand, d_htile,
                                  nullptr, st);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        t_cold.push_back(ms);
      }
      const double flops = 2.0 * (double)M * (double)N * (double)K;
      const double w_ms = median_ms(t_warm), c_ms = median_ms(t_cold);
      printf("[C:%s] M=%d m_tiles=%d N=%d K=%d warm=%.2f us (%.1f TF) cold=%.2f us (%.1f TF)\n",
             tag, M, (M + 127) / 128, N, K, w_ms * 1000.0, flops / (w_ms * 1e9),
             c_ms * 1000.0, flops / (c_ms * 1e9));
    }
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  if (d_flush) CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_clog));
  CUDA_CHECK(cudaFree(d_htile));
  CUDA_CHECK(cudaFree(d_cand));
  CUDA_CHECK(cudaFree(d_meta));
  CUDA_CHECK(cudaFree(d_bw8));
  CUDA_CHECK(cudaFree(d_bw));
  CUDA_CHECK(cudaFree(d_s8));
  CUDA_CHECK(cudaFree(d_w8));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_xq));
  return fails;
}

// ---------------------------------------------------------------------------
// Test (d): 2-CTA DSMEM split-K GEMV probe (N=256, K=6144 router gate_8)
// ---------------------------------------------------------------------------
static int test_gemv_splitk(cudaStream_t st, bool sanitize) {
  constexpr int N = 256, K = 6144, maxM = 8;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> f_d(-0.5f, 0.5f);
  std::vector<uint8_t> h_xq((size_t)maxM * K);
  std::vector<uint8_t> h_xs((size_t)maxM * (K / 32));
  std::vector<uint8_t> h_wn((size_t)N * K);
  std::vector<uint8_t> h_s((size_t)(N / 32) * (K / 32));
  for (auto& v : h_xq) v = f32_to_e4m3(f_d(rng));
  for (auto& v : h_xs) v = 125 + (rng() & 3);
  for (auto& v : h_wn) v = f32_to_e4m3(f_d(rng));
  for (auto& v : h_s) v = 125 + (rng() & 3);

  uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_wn = nullptr, *d_wt = nullptr, *d_s = nullptr;
  __nv_bfloat16 *d_ref = nullptr, *d_out = nullptr;
  uint8_t* d_flush = nullptr;
  const size_t flush_bytes = sanitize ? 0 : (64ull << 20);
  CUDA_CHECK(cudaMalloc(&d_xq, h_xq.size()));
  CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size()));
  CUDA_CHECK(cudaMalloc(&d_wn, h_wn.size()));
  CUDA_CHECK(cudaMalloc(&d_wt, h_wn.size()));
  CUDA_CHECK(cudaMalloc(&d_s, h_s.size()));
  CUDA_CHECK(cudaMalloc(&d_ref, (size_t)maxM * N * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)maxM * N * sizeof(__nv_bfloat16)));
  if (flush_bytes) CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));

  CUDA_CHECK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wn, h_wn.data(), h_wn.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
  dsk::tile_fp8(d_wn, d_wt, N, K, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  std::vector<int> ms_list = sanitize ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 4, 8};

  auto bench = [&](const char* label, auto launch_fn, int M, bool check_parity) {
    CUDA_CHECK(cudaMemsetAsync(d_out, 0, (size_t)M * N * sizeof(__nv_bfloat16), st));
    launch_fn();
    CUDA_CHECK(cudaStreamSynchronize(st));
    float max_abs = 0.f;
    int bf_diff = 0;
    if (check_parity) {
      std::vector<uint16_t> hr((size_t)M * N), ho((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(hr.data(), d_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ho.data(), d_out, ho.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < hr.size(); ++i) {
        float d = std::fabs(bf16_to_f32(ho[i]) - bf16_to_f32(hr[i]));
        if (d > max_abs) max_abs = d;
        if (ho[i] != hr[i]) ++bf_diff;
      }
    }
    if (sanitize) {
      printf("[D] %-27s M=%d parity: max_abs=%.4e bf_diff=%d/%d\n", label, M, max_abs, bf_diff, M * N);
      return;
    }
    std::vector<float> tw, tc;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch_fn();
    CUDA_CHECK(cudaStreamEndCapture(st, &g));
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(ge, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int i = 0; i < 40; ++i) {
      CUDA_CHECK(cudaEventRecord(ev0, st));
      CUDA_CHECK(cudaGraphLaunch(ge, st));
      CUDA_CHECK(cudaEventRecord(ev1, st));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      tw.push_back(ms);
    }
    for (int i = 0; i < 25; ++i) {
      CUDA_CHECK(cudaMemsetAsync(d_flush, i & 0xFF, flush_bytes, st));
      CUDA_CHECK(cudaEventRecord(ev0, st));
      CUDA_CHECK(cudaGraphLaunch(ge, st));
      CUDA_CHECK(cudaEventRecord(ev1, st));
      CUDA_CHECK(cudaEventSynchronize(ev1));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
      tc.push_back(ms);
    }
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(g));
    printf("[D] %-27s M=%d warm=%.2f us cold=%.2f us max_abs=%.4e bf_diff=%d/%d\n",
           label, M, median_ms(tw) * 1000.f, median_ms(tc) * 1000.f, max_abs, bf_diff, M * N);
  };

  for (int M : ms_list) {
    dsk::GemvCfg c_1_8{1, 1, 8, true, true};
    dsk::GemvCfg c_2_8{1, 2, 8, true, true};
    dsk::GemvCfg c_1_4{1, 1, 4, true, true};
    dsk::gemv_fp8(d_xq, d_xs, M, d_wt, d_s, N, K, d_ref, c_1_8, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    bench("base gemv_fp8 (wn=1,wk=8)", [&] {
      dsk::gemv_fp8(d_xq, d_xs, M, d_wt, d_s, N, K, d_out, c_1_8, st);
    }, M, true);
    bench("base gemv_fp8 (wn=2,wk=8)", [&] {
      dsk::gemv_fp8(d_xq, d_xs, M, d_wt, d_s, N, K, d_out, c_2_8, st);
    }, M, true);
    bench("base gemv_fp8 (wn=1,wk=4)", [&] {
      dsk::gemv_fp8(d_xq, d_xs, M, d_wt, d_s, N, K, d_out, c_1_4, st);
    }, M, true);
    bench("dsmem_splitk (wn=1,wk=8,C2)", [&] {
      CUDA_CHECK(w4q::launch_cluster_pdl(k_gemv_fp8_dsmem_splitk<1, 8>, dim3((N / 8) * 2, 1), dim3(256),
                                         8 * 8 * 8 * 4, st, 2, 1, true, d_xq, d_xs, M, d_wt, d_s, N, K, d_out));
    }, M, true);
    bench("dsmem_splitk (wn=2,wk=8,C2)", [&] {
      CUDA_CHECK(w4q::launch_cluster_pdl(k_gemv_fp8_dsmem_splitk<2, 8>, dim3((N / 16) * 2, 1), dim3(512),
                                         8 * 8 * 16 * 4, st, 2, 1, true, d_xq, d_xs, M, d_wt, d_s, N, K, d_out));
    }, M, true);
    bench("dsmem_splitk (wn=1,wk=4,C2)", [&] {
      CUDA_CHECK(w4q::launch_cluster_pdl(k_gemv_fp8_dsmem_splitk<1, 4>, dim3((N / 8) * 2, 1), dim3(128),
                                         4 * 8 * 8 * 4, st, 2, 1, true, d_xq, d_xs, M, d_wt, d_s, N, K, d_out));
    }, M, true);
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  if (d_flush) CUDA_CHECK(cudaFree(d_flush));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_ref));
  CUDA_CHECK(cudaFree(d_s));
  CUDA_CHECK(cudaFree(d_wt));
  CUDA_CHECK(cudaFree(d_wn));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_xq));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string section = "all";
  std::string save_dir, check_dir;
  int attn_splits = 10;
  int attn_cap = 0;
  int attn_topk = 0;
  float attn_tol = 1e-2f;
  bool sanitize = false, cert_small = false;
  const char* tag = "run";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--sanitize") sanitize = true;
    else if (a == "--cert-small") cert_small = true;
    else if (a.rfind("--section=", 0) == 0) section = a.substr(10);
    else if (a.rfind("--save-ref=", 0) == 0) save_dir = a.substr(11);
    else if (a.rfind("--check-ref=", 0) == 0) check_dir = a.substr(12);
    else if (a.rfind("--attn-splits=", 0) == 0) attn_splits = std::atoi(a.substr(14).c_str());
    else if (a.rfind("--attn-cap=", 0) == 0) attn_cap = std::atoi(a.substr(11).c_str());
    else if (a.rfind("--attn-topk=", 0) == 0) attn_topk = std::atoi(a.substr(12).c_str());
    else if (a.rfind("--attn-tol=", 0) == 0) attn_tol = std::strtof(a.substr(11).c_str(), nullptr);
    else if (a.rfind("--tag=", 0) == 0) tag = argv[i] + 6;
  }

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  int fails = 0;
  if (section == "all" || section == "graph") fails += test_graph_capture(st);
  if (section == "all" || section == "attn")
    fails += test_sparse_attn(st, sanitize, save_dir, check_dir, attn_splits, attn_cap, attn_topk, attn_tol, tag);
  if (section == "all" || section == "cert") fails += test_cert_gemm(st, sanitize, cert_small, save_dir, check_dir, tag);
  if (section == "all" || section == "gemv") fails += test_gemv_splitk(st, sanitize);
  CUDA_CHECK(cudaStreamDestroy(st));
  printf("DONE section=%s tag=%s fails=%d\n", section.c_str(), tag, fails);
  return fails ? 1 : 0;
}
