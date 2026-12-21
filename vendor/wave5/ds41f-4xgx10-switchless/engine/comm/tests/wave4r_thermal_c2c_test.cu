// Wave 4 Track R: Thermal-First Low-Heat CPU/SoC Hygiene, Single Copy-Engine C2C Cleanup,
// and Persisting L2 (12 vs 14 vs 16 MiB) Microbenchmark on GB10.
//
// Safety:
// - Keeps GPU allocations well below 1.5 GiB (~90 MiB peak).
// - Uses proxy_cpu = 7 for Ring loopback (never core 5 / 9 / 15).
// - Supports --quick for fast compute-sanitizer memcheck runs while exercising all code paths.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "comm/collectives.h"
#include "comm/ring.h"
#include "dspark/dspark.h"
#include "engram/engram.h"
#include "kernels/w5b_fidelity.cuh"
#include "kernels/w5g_fused_ring.cuh"

#define CUDA_OK(x)                                                                         \
  do {                                                                                     \
    cudaError_t err_ = (x);                                                                \
    if (err_ != cudaSuccess) {                                                             \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s -> %s\n", __FILE__, __LINE__, #x,         \
                   cudaGetErrorString(err_));                                              \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    g_fail++;
  } else {
    std::printf("PASS: %s\n", msg);
  }
}

uint64_t mono_ns() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

double proc_cpu_ms() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  const double u = (double)ru.ru_utime.tv_sec * 1e3 + (double)ru.ru_utime.tv_usec * 1e-3;
  const double s = (double)ru.ru_stime.tv_sec * 1e3 + (double)ru.ru_stime.tv_usec * 1e-3;
  return u + s;
}

void print_thermals(const char* tag) {
  std::printf("=== THERMALS (%s) ===\n", tag);
  for (int i = 0; i <= 6; ++i) {
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/class/thermal/thermal_zone%d/temp", i);
    FILE* f = std::fopen(path, "r");
    if (!f) continue;
    long mc = 0;
    if (std::fscanf(f, "%ld", &mc) == 1) std::printf("  thermal_zone%d: %.1f C\n", i, mc / 1000.0);
    std::fclose(f);
  }
  FILE* p = popen(
      "nvidia-smi --query-gpu=name,temperature.gpu,power.draw,clocks.sm --format=csv,noheader 2>/dev/null", "r");
  if (p) {
    char buf[256];
    while (std::fgets(buf, sizeof(buf), p)) std::printf("  gpu: %s", buf);
    pclose(p);
  }
}

// Mirror of kernels in engine/dspark/dspark.cu for standalone bit-exact validation across m=1..896.
__global__ void k_fill_empty_cf_grec_ref(float* __restrict__ dst, size_t n_recs) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_recs) reinterpret_cast<float4*>(dst)[i] = make_float4(-INFINITY, -INFINITY, 0.f, 0.f);
}

__global__ void k_transpose_cand_ids_ref(const dspark::Cand* __restrict__ d_cand, int* __restrict__ d_out_ids,
                                         int m, int ndb, int stride) {
  const int idx = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
  const int total = m * ndb;
  if (idx < total) {
    const int q = idx / ndb;
    const int j = idx - q * ndb;
    d_out_ids[idx] = d_cand[(size_t)j * stride + q].id;
  }
}

__global__ void k_init_pattern(uint4* dst, size_t n_vec, uint32_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n_vec) {
    const uint32_t x = seed ^ (uint32_t)(i * 2654435761u);
    dst[i] = make_uint4(x, x + 1u, x ^ 0x9e3779b9u, x + 0x517cc1b7u);
  }
}

// Cold linear streaming scan over 64 MiB (16B vectorized loads, simulates streaming weights).
__global__ void k_stream_scan(const uint4* __restrict__ src, size_t n_vec, uint32_t* __restrict__ sink) {
  uint32_t acc = 0;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
    const uint4 v = src[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (threadIdx.x == 0 && blockIdx.x == 0 && acc == 0xdeadbeefu) *sink = acc;
}

// Pseudo-random 128B cache-line access over hot_lines (stride 4099 coprime to 12/14/16 MiB line counts).
__global__ void k_hot_gather(const uint4* __restrict__ hot, size_t hot_lines, int repeats,
                             uint32_t* __restrict__ sink) {
  constexpr size_t kCoprime = 4099u;
  uint32_t acc = 0;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t threads = (size_t)gridDim.x * blockDim.x;
  for (int r = 0; r < repeats; ++r) {
    for (size_t k = tid; k < hot_lines; k += threads) {
      const size_t line = (k * kCoprime) % hot_lines;
      const uint4 v = hot[line * 8u];  // 128 B cache line = 8 x uint4
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (threadIdx.x == 0 && blockIdx.x == 0 && acc == 0xbadcaffe) *sink = acc;
}

void test_ring_backoff(bool quick) {
  std::printf("\n[1/4] Ring 3-tier progressive idle backoff + kLoopProxy sleep/wake (proxy_cpu=7)\n");
  constexpr uint64_t ms = 1000000ull;

  // Env resolution checks.
  unsetenv("DSGB10_RING_IDLE_MS");
  bool env_ok = true;
  env_ok &= comm::resolve_idle_backoff_ms(-1) == 250;
  env_ok &= comm::resolve_idle_backoff_ms(0) == 0;
  env_ok &= comm::resolve_idle_backoff_ms(750) == 750;
  setenv("DSGB10_RING_IDLE_MS", "0", 1);
  env_ok &= comm::resolve_idle_backoff_ms(-1) == 0;
  env_ok &= comm::resolve_idle_backoff_ms(125) == 125;
  setenv("DSGB10_RING_IDLE_MS", "-10", 1);
  env_ok &= comm::resolve_idle_backoff_ms(-1) == 0;
  setenv("DSGB10_RING_IDLE_MS", "120", 1);
  env_ok &= comm::resolve_idle_backoff_ms(-1) == 120;
  unsetenv("DSGB10_RING_IDLE_MS");
  comm::Options def_opt;
  env_ok &= def_opt.idle_backoff_ms == -1;
  check(env_ok, "Ring resolve_idle_backoff_ms & default=-1 (DSGB10_RING_IDLE_MS default 250 ms)");

  // 3-tier transition checks.
  bool tier_ok = true;
  tier_ok &= comm::ring_idle_sleep_us(0, 0, 50) == 0;
  tier_ok &= comm::ring_idle_sleep_us(60000 * ms, 0, 50) == 0;  // explicit 0 = always spin
  tier_ok &= comm::ring_idle_sleep_us(0, 250 * ms, 50) == 0;
  tier_ok &= comm::ring_idle_sleep_us(249 * ms, 250 * ms, 50) == 0;
  tier_ok &= comm::ring_idle_sleep_us(250 * ms, 250 * ms, 50) == 50;     // Tier 1
  tier_ok &= comm::ring_idle_sleep_us(1999 * ms, 250 * ms, 50) == 50;    // Tier 1
  tier_ok &= comm::ring_idle_sleep_us(2000 * ms, 250 * ms, 50) == 250;   // Tier 2
  tier_ok &= comm::ring_idle_sleep_us(9999 * ms, 250 * ms, 50) == 250;   // Tier 2
  tier_ok &= comm::ring_idle_sleep_us(10000 * ms, 250 * ms, 50) == 1000; // Tier 3
  tier_ok &= comm::ring_idle_sleep_us(60000 * ms, 250 * ms, 50) == 1000; // Tier 3
  tier_ok &= comm::ring_idle_sleep_us(500 * ms, 250 * ms, 80) == 80;     // custom Tier 1
  tier_ok &= comm::ring_idle_sleep_us(3000 * ms, 5000 * ms, 50) == 0;    // active burst > 2s
  tier_ok &= comm::ring_idle_sleep_us(5000 * ms, 5000 * ms, 50) == 250;  // Tier 2 once past backoff
  tier_ok &= comm::ring_idle_sleep_us(10000 * ms, 5000 * ms, 50) == 1000;
  check(tier_ok, "Ring ring_idle_sleep_us 3-tier transitions (0 -> 50 us -> 250 us -> 1000 us)");

  // Live kLoopProxy sleep/wake check on proxy_cpu = 7 (never core 5!).
  comm::Options opt;
  opt.mode = comm::Options::kLoopProxy;
  opt.rank = 0;
  opt.proxy_cpu = 7;
  opt.cap = 64u << 10;
  opt.idle_backoff_ms = 50;
  opt.idle_poll_us = 50;
  comm::Ring ring(opt);

  cudaStream_t st = nullptr;
  CUDA_OK(cudaStreamCreate(&st));
  constexpr size_t n = 256;
  float *d_in = nullptr, *d_out = nullptr;
  CUDA_OK(cudaMalloc(&d_in, n * sizeof(float)));
  CUDA_OK(cudaMalloc(&d_out, n * sizeof(float)));
  std::vector<float> h_in(n), h_out(n);

  auto run_ar = [&](float scale, bool& exact) -> double {
    for (size_t i = 0; i < n; ++i) h_in[i] = scale * (float)(i + 1) * 0.25f;
    CUDA_OK(cudaMemcpyAsync(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_OK(cudaStreamSynchronize(st));
    const uint64_t t0 = mono_ns();
    comm::allreduce_f32(ring.dev(), d_in, d_out, n, st);
    CUDA_OK(cudaStreamSynchronize(st));
    const double us = (double)(mono_ns() - t0) / 1e3;
    CUDA_OK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
      // kLoopProxy sets wait flags without writing remote peer slots (which remain zero): sum = in[i] + 0 + 0 + 0.
      const float ref = h_in[i];
      uint32_t a = 0, b = 0;
      std::memcpy(&a, &h_out[i], 4);
      std::memcpy(&b, &ref, 4);
      if (a != b) exact = false;
    }
    return us;
  };

  bool warm_ok = true;
  for (int i = 0; i < 4; ++i) run_ar((float)(i + 1), warm_ok);
  warm_ok &= (ring.stats().posted == 4);
  check(warm_ok, "Ring kLoopProxy warm allreduce_f32 exact IEEE-754 parity & posted==4");

  const int sleep_ms = quick ? 400 : 1500;
  const uint64_t w0 = mono_ns();
  const double c0 = proc_cpu_ms();
  usleep((useconds_t)sleep_ms * 1000u);
  const double cpu_used_ms = proc_cpu_ms() - c0;
  const double wall_ms = (double)(mono_ns() - w0) / 1e6;
  const double pct_core = 100.0 * cpu_used_ms / wall_ms;
  std::printf("  kLoopProxy idle (%d ms, proxy_cpu=7): wall=%.1f ms, proc_cpu=%.2f ms (%.2f%% of 1 core)\n",
              sleep_ms, wall_ms, cpu_used_ms, pct_core);
  // Busy spin would consume ~100% of 1 core (~1500 ms CPU time); backed-off poll stays tiny.
  check(pct_core < 15.0, "Ring kLoopProxy idle backoff keeps CPU usage < 15% of 1 core");

  bool wake_ok = true;
  double first_us = 0.0, burst_sum_us = 0.0;
  for (int i = 0; i < 8; ++i) {
    const double us = run_ar((float)(10 + i), wake_ok);
    if (i == 0) first_us = us;
    else burst_sum_us += us;
  }
  wake_ok &= (ring.stats().posted == 12);
  std::printf("  kLoopProxy wake latency: first=%.1f us, burst_avg(7)=%.1f us\n", first_us, burst_sum_us / 7.0);
  check(wake_ok, "Ring kLoopProxy post-sleep wake allreduce_f32 exact IEEE-754 parity & posted==12");

  CUDA_OK(cudaFree(d_in));
  CUDA_OK(cudaFree(d_out));
  CUDA_OK(cudaStreamDestroy(st));
}

void test_engram_backoff() {
  std::printf("\n[2/4] Engram progressive spin & idle keep-alive helpers\n");
  constexpr uint64_t ms = 1000000ull;
  engram::StoreConfig cfg;
  bool ok = true;
  ok &= cfg.spin_us == -2;
  ok &= cfg.keepalive_ms == 5;
  ok &= cfg.idle_keepalive_ms == -1;

  // Spin resolution.
  ok &= engram::resolve_engram_spin_ns(-2, nullptr) == 200000ull * 1000ull;
  ok &= engram::resolve_engram_spin_ns(-2, "") == 200000ull * 1000ull;
  ok &= engram::resolve_engram_spin_ns(-2, "150000") == 150000ull * 1000ull;
  ok &= engram::resolve_engram_spin_ns(-2, "-1") == ~uint64_t(0);
  ok &= engram::resolve_engram_spin_ns(-2, "0") == 0;
  ok &= engram::resolve_engram_spin_ns(-1, "100") == ~uint64_t(0);
  ok &= engram::resolve_engram_spin_ns(0, "100") == 0;
  ok &= engram::resolve_engram_spin_ns(50000, "100") == 50000ull * 1000ull;

  // Progressive keep-alive (5 ms active <= 5 s, 50 ms idle > 5 s = 10x fewer wakeups).
  ok &= engram::engram_keepalive_ns(0, 0, -1, nullptr) == 0;
  ok &= engram::engram_keepalive_ns(20000 * ms, 0, -1, "50") == 0;
  ok &= engram::engram_keepalive_ns(0, 5, -1, nullptr) == 5 * ms;
  ok &= engram::engram_keepalive_ns(5000 * ms, 5, -1, nullptr) == 5 * ms;
  ok &= engram::engram_keepalive_ns(5001 * ms, 5, -1, nullptr) == 50 * ms;
  ok &= engram::engram_keepalive_ns(60000 * ms, 5, -1, nullptr) == 50 * ms;
  ok &= engram::engram_keepalive_ns(6000 * ms, 5, -1, "100") == 100 * ms;
  ok &= engram::engram_keepalive_ns(6000 * ms, 5, -1, "0") == 0;
  ok &= engram::engram_keepalive_ns(6000 * ms, 5, 25, "100") == 25 * ms;
  ok &= engram::engram_keepalive_ns(6000 * ms, 50, 20, nullptr) == 50 * ms;
  ok &= engram::engram_keepalive_ns(6000 * ms, 100, -1, nullptr) == 100 * ms;
  check(ok, "Engram StoreConfig defaults, resolve_engram_spin_ns, and 5ms->50ms engram_keepalive_ns");
}

void test_dspark_gpu_c2c() {
  std::printf("\n[3/4] dspark GPU transpose & h_empty fill (no GPU->CPU->GPU bounce)\n");
  cudaStream_t st = nullptr;
  CUDA_OK(cudaStreamCreate(&st));

  // 3A: k_fill_empty_cf_grec exact IEEE-754 bits (-INFINITY, -INFINITY, +0.f, +0.f).
  constexpr size_t n_recs = 224 * 5 * 3;
  float* d_empty = nullptr;
  CUDA_OK(cudaMalloc(&d_empty, n_recs * 4 * sizeof(float)));
  k_fill_empty_cf_grec_ref<<<(int)((n_recs + 127) / 128), 128, 0, st>>>(d_empty, n_recs);
  std::vector<uint32_t> h_bits(n_recs * 4);
  CUDA_OK(cudaMemcpyAsync(h_bits.data(), d_empty, h_bits.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_OK(cudaStreamSynchronize(st));
  bool fill_ok = true;
  for (size_t i = 0; i < n_recs; ++i) {
    if (h_bits[4 * i + 0] != 0xff800000u || h_bits[4 * i + 1] != 0xff800000u ||
        h_bits[4 * i + 2] != 0x00000000u || h_bits[4 * i + 3] != 0x00000000u)
      fill_ok = false;
  }
  CUDA_OK(cudaFree(d_empty));
  check(fill_ok, "k_fill_empty_cf_grec exact IEEE-754 (-inf, -inf, +0, +0) bits");

  // 3B: k_transpose_cand_ids across m in {1, 7, 64, 128, 896}, ndb in {1..7}.
  const int Ms[] = {1, 7, 64, 128, 896};
  bool tr_ok = true;
  for (int m : Ms) {
    const int stride = m <= dspark::kCandStride ? dspark::kCandStride : m;
    for (int ndb = 1; ndb <= 7; ++ndb) {
      std::vector<dspark::Cand> h_cand((size_t)ndb * stride);
      for (int j = 0; j < ndb; ++j)
        for (int q = 0; q < stride; ++q)
          h_cand[(size_t)j * stride + q] = {0.1f * (float)(j + 1) + 0.001f * (float)q,
                                            (j * 100003 + q * 7919) ^ 0x12345};
      std::vector<int> h_ref((size_t)m * ndb), h_got((size_t)m * ndb, -1);
      for (int q = 0; q < m; ++q)
        for (int j = 0; j < ndb; ++j) h_ref[(size_t)q * ndb + j] = h_cand[(size_t)j * stride + q].id;

      dspark::Cand* d_cand = nullptr;
      int* d_out = nullptr;
      CUDA_OK(cudaMalloc(&d_cand, h_cand.size() * sizeof(dspark::Cand)));
      CUDA_OK(cudaMalloc(&d_out, h_got.size() * sizeof(int)));
      CUDA_OK(cudaMemcpyAsync(d_cand, h_cand.data(), h_cand.size() * sizeof(dspark::Cand), cudaMemcpyHostToDevice, st));
      const int total = m * ndb;
      k_transpose_cand_ids_ref<<<(total + 127) / 128, 128, 0, st>>>(d_cand, d_out, m, ndb, stride);
      CUDA_OK(cudaMemcpyAsync(h_got.data(), d_out, h_got.size() * sizeof(int), cudaMemcpyDeviceToHost, st));
      CUDA_OK(cudaStreamSynchronize(st));
      if (std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * sizeof(int)) != 0) tr_ok = false;
      CUDA_OK(cudaFree(d_cand));
      CUDA_OK(cudaFree(d_out));
    }
  }
  check(tr_ok, "k_transpose_cand_ids exact bit match vs CPU ref (m in {1,7,64,128,896}, ndb in 1..7)");

  // 3C: End-to-end call into edited dspark::run_cf_mlp_batch_test (m=7, ndb=5, vrows=64).
  constexpr int m = 7, ndb = 5, vrows = 64;
  std::vector<uint16_t> h_membed((size_t)vrows * dspark::kMarkov, 0x3c00u);  // bf16 ~1.0 (harmless pattern)
  std::vector<uint8_t> h_mhead((size_t)vrows * dspark::kMarkov, 0x38u);      // e4m3 1.0
  std::vector<uint8_t> h_mscale((size_t)(vrows / 32) * (dspark::kMarkov / 32), 127u);
  std::vector<float> h_cf_w(dspark::kCfWords, 0.f);
  for (int i = 0; i < dspark::kCfIn; ++i) h_cf_w[dspark::kCfIn + i] = 1.0f;
  std::vector<int> h_ent(m), h_ids((size_t)dspark::kMaxEnts * 8, 0), h_out_ids((size_t)m * ndb, -1);
  std::vector<float> h_bconf((size_t)dspark::kMaxEnts * 16, 0.f);
  std::vector<float> h_logits((size_t)m * ndb * dspark::kVocabRank, -10.f);
  for (int q = 0; q < m; ++q) {
    h_ent[q] = q;
    h_ids[8 * q] = q % vrows;
    for (int j = 0; j < ndb; ++j) {
      h_logits[(size_t)(q * ndb + j) * dspark::kVocabRank + ((q * 7 + j * 11) % vrows)] = 5.0f;
    }
  }
  uint16_t* d_membed = nullptr;
  uint8_t *d_mhead = nullptr, *d_mscale = nullptr;
  float *d_cf_w = nullptr, *d_logits = nullptr, *d_bconf = nullptr;
  int *d_ent = nullptr, *d_ids = nullptr, *d_out_ids = nullptr;
  CUDA_OK(cudaMalloc(&d_membed, h_membed.size() * 2));
  CUDA_OK(cudaMalloc(&d_mhead, h_mhead.size()));
  CUDA_OK(cudaMalloc(&d_mscale, h_mscale.size()));
  CUDA_OK(cudaMalloc(&d_cf_w, h_cf_w.size() * 4));
  CUDA_OK(cudaMalloc(&d_logits, h_logits.size() * 4));
  CUDA_OK(cudaMalloc(&d_bconf, h_bconf.size() * 4));
  CUDA_OK(cudaMalloc(&d_ent, h_ent.size() * 4));
  CUDA_OK(cudaMalloc(&d_ids, h_ids.size() * 4));
  CUDA_OK(cudaMalloc(&d_out_ids, h_out_ids.size() * 4));
  CUDA_OK(cudaMemcpy(d_membed, h_membed.data(), h_membed.size() * 2, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_mhead, h_mhead.data(), h_mhead.size(), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_mscale, h_mscale.data(), h_mscale.size(), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_cf_w, h_cf_w.data(), h_cf_w.size() * 4, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_bconf, h_bconf.data(), h_bconf.size() * 4, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_ent, h_ent.data(), h_ent.size() * 4, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));

  dspark::run_cf_mlp_batch_test(m, ndb, vrows, d_ids, d_ent, d_membed, d_mhead, d_mscale, d_logits, d_cf_w,
                                d_bconf, d_out_ids, st);

  CUDA_OK(cudaMemcpy(h_bconf.data(), d_bconf, h_bconf.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(h_out_ids.data(), d_out_ids, h_out_ids.size() * 4, cudaMemcpyDeviceToHost));
  bool e2e_ok = true;
  for (int q = 0; q < m; ++q) {
    for (int j = 0; j < ndb; ++j) {
      const float lg = h_bconf[16 * q + j];
      const float sv = h_bconf[16 * q + 8 + j];
      const int id = h_out_ids[(size_t)q * ndb + j];
      if (!std::isfinite(lg) || !std::isfinite(sv) || sv < 0.f || sv > 1.0001f || id < 0 || id >= vrows)
        e2e_ok = false;
    }
  }
  CUDA_OK(cudaFree(d_membed));
  CUDA_OK(cudaFree(d_mhead));
  CUDA_OK(cudaFree(d_mscale));
  CUDA_OK(cudaFree(d_cf_w));
  CUDA_OK(cudaFree(d_logits));
  CUDA_OK(cudaFree(d_bconf));
  CUDA_OK(cudaFree(d_ent));
  CUDA_OK(cudaFree(d_ids));
  CUDA_OK(cudaFree(d_out_ids));
  CUDA_OK(cudaStreamDestroy(st));
  check(e2e_ok, "dspark::run_cf_mlp_batch_test end-to-end GPU-only fill + transpose (m=7, ndb=5, vrows=64)");
}

void test_l2_persistence(bool quick) {
  std::printf("\n[4/4] GB10 Persisting L2 Cache (12 vs 14 vs 16 MiB) Microbenchmark\n");
  const dsk::L2PinCaps caps = dsk::l2_pin_query();
  std::printf("  caps: supported=%d l2=%.2f MiB persist_max=%.2f MiB max_win=%.2f MiB\n",
              caps.supported ? 1 : 0, caps.l2_bytes / 1048576.0, caps.persist_max / 1048576.0,
              caps.max_win / 1048576.0);
  bool budget_ok = caps.supported;
  for (int mib : {12, 14, 16, 18}) {
    const size_t got = model::ops::l2_pin_budget_bytes((size_t)mib << 20, caps.persist_max, caps.max_win, 4096ull << 20);
    std::printf("  l2_pin_budget_bytes(%d MiB) -> %.2f MiB\n", mib, got / 1048576.0);
    if (mib <= 16) budget_ok &= (got == ((size_t)mib << 20));
  }
  check(budget_ok, "GB10 l2_pin_budget_bytes permits 12, 14, and 16 MiB unclamped");

  constexpr size_t kStreamBytes = 64u << 20;
  constexpr size_t kHotMaxBytes = 16u << 20;
  uint4 *d_stream = nullptr, *d_hot = nullptr;
  uint32_t* d_sink = nullptr;
  CUDA_OK(cudaMalloc(&d_stream, kStreamBytes));
  CUDA_OK(cudaMalloc(&d_hot, kHotMaxBytes));
  CUDA_OK(cudaMalloc(&d_sink, sizeof(uint32_t)));
  CUDA_OK(cudaMemset(d_sink, 0, sizeof(uint32_t)));

  cudaStream_t st = nullptr;
  CUDA_OK(cudaStreamCreate(&st));
  k_init_pattern<<<(int)((kStreamBytes / 16 + 255) / 256), 256, 0, st>>>(d_stream, kStreamBytes / 16, 0x1111u);
  k_init_pattern<<<(int)((kHotMaxBytes / 16 + 255) / 256), 256, 0, st>>>(d_hot, kHotMaxBytes / 16, 0x2222u);
  CUDA_OK(cudaStreamSynchronize(st));

  cudaEvent_t e0, e1, e2;
  CUDA_OK(cudaEventCreate(&e0));
  CUDA_OK(cudaEventCreate(&e1));
  CUDA_OK(cudaEventCreate(&e2));

  struct Cfg {
    int hot_mib;
    int pin_mib;
  };
  const std::vector<Cfg> cfgs = quick ? std::vector<Cfg>{{12, 12}, {16, 16}}
                                      : std::vector<Cfg>{
                                            {12, 0}, {12, 12}, {12, 14}, {12, 16},
                                            {14, 0}, {14, 12}, {14, 14}, {14, 16},
                                            {16, 0}, {16, 12}, {16, 14}, {16, 16},
                                        };
  const int warm = quick ? 0 : 4;
  const int iters = quick ? 1 : 15;
  const int hot_repeats = quick ? 1 : 8;
  constexpr int kStreamGrid = 128, kHotGrid = 128, kBlk = 256;

  std::printf("  %-7s %-7s %-10s %-10s %-10s %-11s %-11s %-10s\n",
              "hot_MiB", "pin_MiB", "lim_MiB", "stream_ms", "hot_ms", "total_ms", "stream_GB/s", "hot_GB/s");
  for (const auto& c : cfgs) {
    dsk::l2_pin_reset(st);
    CUDA_OK(cudaCtxResetPersistingL2Cache());
    const size_t req_lim = (size_t)c.pin_mib << 20;
    CUDA_OK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, req_lim));
    size_t actual_lim = 0;
    CUDA_OK(cudaDeviceGetLimit(&actual_lim, cudaLimitPersistingL2CacheSize));
    if (c.pin_mib > 0) {
      const float hr = std::min(1.0f, (float)c.pin_mib / (float)c.hot_mib);
      const bool win_ok = dsk::l2_pin_window(st, d_hot, (size_t)c.hot_mib << 20, hr, cudaAccessPropertyStreaming);
      if (!win_ok) {
        std::fprintf(stderr, "FAIL: l2_pin_window failed for hot=%d pin=%d\n", c.hot_mib, c.pin_mib);
        g_fail++;
      }
    }
    const size_t hot_lines = ((size_t)c.hot_mib << 20) / 128u;
    const size_t hot_bytes_pass = (size_t)hot_lines * 16u * (size_t)hot_repeats;  // 16B per 128B line read

    // Prime hot set once.
    k_hot_gather<<<kHotGrid, kBlk, 0, st>>>(d_hot, hot_lines, 1, d_sink);
    for (int i = 0; i < warm; ++i) {
      k_stream_scan<<<kStreamGrid, kBlk, 0, st>>>(d_stream, kStreamBytes / 16, d_sink);
      k_hot_gather<<<kHotGrid, kBlk, 0, st>>>(d_hot, hot_lines, hot_repeats, d_sink);
    }
    CUDA_OK(cudaStreamSynchronize(st));

    std::vector<float> t_stream, t_hot, t_tot;
    for (int i = 0; i < iters; ++i) {
      CUDA_OK(cudaEventRecord(e0, st));
      k_stream_scan<<<kStreamGrid, kBlk, 0, st>>>(d_stream, kStreamBytes / 16, d_sink);
      CUDA_OK(cudaEventRecord(e1, st));
      k_hot_gather<<<kHotGrid, kBlk, 0, st>>>(d_hot, hot_lines, hot_repeats, d_sink);
      CUDA_OK(cudaEventRecord(e2, st));
      CUDA_OK(cudaEventSynchronize(e2));
      float ms_s = 0.f, ms_h = 0.f;
      CUDA_OK(cudaEventElapsedTime(&ms_s, e0, e1));
      CUDA_OK(cudaEventElapsedTime(&ms_h, e1, e2));
      t_stream.push_back(ms_s);
      t_hot.push_back(ms_h);
      t_tot.push_back(ms_s + ms_h);
    }
    auto med = [](std::vector<float>& v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    const float ms_s = med(t_stream);
    const float ms_h = med(t_hot);
    const float ms_t = med(t_tot);
    const double s_gbs = (double)kStreamBytes / ((double)ms_s * 1e6);
    const double h_gbs = (double)hot_bytes_pass / ((double)ms_h * 1e6);
    std::printf("  %-7d %-7d %-10.2f %-10.3f %-10.3f %-11.3f %-11.1f %-10.1f\n",
                c.hot_mib, c.pin_mib, actual_lim / 1048576.0, ms_s, ms_h, ms_t, s_gbs, h_gbs);
  }

  dsk::l2_pin_reset(st);
  CUDA_OK(cudaCtxResetPersistingL2Cache());
  CUDA_OK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
  CUDA_OK(cudaEventDestroy(e0));
  CUDA_OK(cudaEventDestroy(e1));
  CUDA_OK(cudaEventDestroy(e2));
  CUDA_OK(cudaStreamDestroy(st));
  CUDA_OK(cudaFree(d_stream));
  CUDA_OK(cudaFree(d_hot));
  CUDA_OK(cudaFree(d_sink));
}

}  // namespace

int main(int argc, char** argv) {
  bool quick = false;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--quick") quick = true;
  print_thermals("start");
  test_ring_backoff(quick);
  test_engram_backoff();
  test_dspark_gpu_c2c();
  test_l2_persistence(quick);
  print_thermals("end");
  if (g_fail) {
    std::fprintf(stderr, "\nWAVE4R TEST FAILED (%d failures)\n", g_fail);
    return 1;
  }
  std::printf("\nWAVE4R TEST ALL PASSED\n");
  return 0;
}
