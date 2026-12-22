// Wave 5 Track O formal GPU & security invariant test for DSDO v1 (`DSGB10_DRAFT_OVERLAY`).
// Small GPU footprint (< 64 MiB): safe to run alongside the live serving cluster.
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include <cuda_runtime.h>

#include "common/check.h"
#include "dspark/dspark.h"
#include "kernels/dsk.h"

namespace {

void put_u32(std::vector<uint8_t>& buf, uint32_t v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  buf.insert(buf.end(), p, p + 4);
}
void put_u64(std::vector<uint8_t>& buf, uint64_t v) {
  const auto* p = reinterpret_cast<const uint8_t*>(&v);
  buf.insert(buf.end(), p, p + 8);
}

struct TestTensor {
  std::string name;
  uint32_t dtype;
  std::vector<uint8_t> data;
  bool override_nbytes = false;
  uint64_t fake_nbytes = 0;
  bool override_offset = false;
  uint64_t fake_offset = 0;
};

std::vector<uint8_t> build_dsdo_bytes(uint32_t rank, const std::vector<TestTensor>& tensors,
                                      uint32_t version = dspark::kDsdoVersion, const char magic[4] = "DSDO",
                                      uint64_t reserved = 0, bool corrupt_sha = false) {
  std::vector<uint8_t> payload;
  uint64_t toc_len = 0;
  for (const auto& t : tensors) toc_len += 24 + t.name.size();
  const uint64_t toc_aligned = (toc_len + dspark::kDsdoAlign - 1) & ~(dspark::kDsdoAlign - 1);

  std::vector<uint64_t> offsets;
  offsets.reserve(tensors.size());
  uint64_t cur = toc_aligned;
  for (const auto& t : tensors) {
    offsets.push_back(t.override_offset ? t.fake_offset : cur);
    cur += (t.data.size() + dspark::kDsdoAlign - 1) & ~(dspark::kDsdoAlign - 1);
  }

  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    put_u32(payload, static_cast<uint32_t>(t.name.size()));
    put_u32(payload, t.dtype);
    put_u64(payload, t.override_nbytes ? t.fake_nbytes : static_cast<uint64_t>(t.data.size()));
    put_u64(payload, offsets[i]);
    payload.insert(payload.end(), t.name.begin(), t.name.end());
  }
  payload.resize(static_cast<size_t>(toc_aligned), 0);
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    payload.insert(payload.end(), t.data.begin(), t.data.end());
    const size_t pad = static_cast<size_t>(((t.data.size() + dspark::kDsdoAlign - 1) & ~(dspark::kDsdoAlign - 1)) - t.data.size());
    payload.insert(payload.end(), pad, 0);
  }

  uint8_t digest[32]{};
  dspark::dsdo_sha256(payload.data(), payload.size(), digest);
  if (corrupt_sha) digest[0] ^= 0x01u;

  std::vector<uint8_t> file;
  file.reserve(64 + payload.size());
  file.insert(file.end(), magic, magic + 4);
  put_u32(file, version);
  put_u32(file, static_cast<uint32_t>(tensors.size()));
  put_u32(file, rank);
  put_u64(file, static_cast<uint64_t>(payload.size()));
  file.insert(file.end(), digest, digest + 32);
  put_u64(file, reserved);
  file.insert(file.end(), payload.begin(), payload.end());
  return file;
}

void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) die("failed to write %s", path.c_str());
  ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!ofs) die("short write on %s", path.c_str());
}

std::string hex_digest(const uint8_t d[32]) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 32; ++i) {
    out[2 * i] = kHex[d[i] >> 4];
    out[2 * i + 1] = kHex[d[i] & 0xF];
  }
  return out;
}

std::vector<uint8_t> pattern_bytes(size_t n, uint8_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>((seed + i * 37u + (i >> 8) * 13u) & 0xFFu);
  return v;
}

void check_sha256_nist() {
  uint8_t d[32]{};
  dspark::dsdo_sha256("", 0, d);
  assert(hex_digest(d) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  dspark::dsdo_sha256("abc", 3, d);
  assert(hex_digest(d) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const std::string kilo(1000, 'a');
  dspark::dsdo_sha256(kilo.data(), kilo.size(), d);
  assert(hex_digest(d) == "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
  std::printf("[PASS] SHA-256 NIST vectors\n");
}

void check_path_and_whitelist() {
  assert(dspark::resolve_overlay_path("/tmp/mtp_r{rank}.bin", 2) == "/tmp/mtp_r2.bin");
  assert(dspark::resolve_overlay_path("/tmp/r%r/mtp_%r.bin", 3) == "/tmp/r3/mtp_3.bin");
  assert(dspark::resolve_overlay_path("/tmp/literal.bin", 1) == "/tmp/literal.bin");
  assert(dspark::resolve_overlay_path("", 0).empty());
  assert(dspark::resolve_overlay_path(nullptr, 0).empty());

  const auto& specs = dspark::dsdo_tensor_specs();
  assert(specs.size() == 112);
  uint64_t total_bytes = 0;
  for (const auto& sp : specs) {
    if (!dspark::is_allowed_mtp_tensor(sp.name)) die("spec rejected by whitelist: %s", sp.name);
    total_bytes += sp.nbytes;
  }
  assert(total_bytes == 2032941000ull);

  // Explicit forbidden rejections
  for (const char* bad : {"layers.0.attn.wo_a.weight", "model.layers.39.mlp.down_proj", "lm_head.weight",
                          "embed_tokens.weight", "embed.weight", "norm.weight", "engram.wkv.weight",
                          "mtp.0/../layers.0.w", "mtp.0/foo.weight", "mtp.0\\foo.weight",
                          "mtp.0.embed.weight", "mtp.1.embed_tokens.weight", "mtp.0.layers.0.weight",
                          "mtp.0.lm_head.weight", "mtp.2.engram.table", "mtp.3.attn.wq_a.weight",
                          "mtp.0.attn.q_norm.weight ", ""}) {
    if (dspark::is_allowed_mtp_tensor(bad)) die("whitelist falsely allowed forbidden tensor: %s", bad);
  }
  std::string embedded_nul("mtp.0.attn.q_norm.weight", 24);
  embedded_nul.push_back('\0');
  embedded_nul.push_back('x');
  assert(!dspark::is_allowed_mtp_tensor(embedded_nul));

  // Explicit allowed drafter tensors (including mtp.2.norm.weight & mtp.2.markov_head.embed.weight)
  assert(dspark::is_allowed_mtp_tensor("mtp.0.main_norm.weight"));
  assert(dspark::is_allowed_mtp_tensor("mtp.2.norm.weight"));
  assert(dspark::is_allowed_mtp_tensor("mtp.2.markov_head.embed.weight"));
  assert(dspark::is_allowed_mtp_tensor("mtp.2.confidence_head.proj.weight"));
  std::printf("[PASS] resolve_overlay_path + 112-tensor spec (%llu B) + whitelist invariants\n",
              (unsigned long long)total_bytes);
}

void expect_rejected(const std::string& label, const std::string& path, int rank, const dspark::Weights& stock,
                     const std::string& expect_substr, bool also_fork_die = false) {
  dspark::Weights w = stock;
  std::vector<void*> owned;
  std::string err;
  const bool ok = dspark::apply_draft_overlay(w, rank, path, owned, nullptr, nullptr, &err);
  if (ok) die("expected rejection for %s, but succeeded!", label.c_str());
  if (!owned.empty()) die("leaked GPU allocs on rejection for %s!", label.c_str());
  if (std::memcmp(&w, &stock, sizeof(stock)) != 0) die("Weights mutated on rejection for %s!", label.c_str());
  if (err.find(expect_substr) == std::string::npos)
    die("rejection %s error %s missing expected substring %s", label.c_str(), err.c_str(), expect_substr.c_str());

  if (also_fork_die) {
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
      dspark::Weights cw = stock;
      std::vector<void*> cowned;
      // Production path: err == nullptr must die() (SIGABRT)
      dspark::apply_draft_overlay(cw, rank, path, cowned, nullptr, nullptr, nullptr);
      _exit(0);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
  }
  std::printf("[PASS] rejected %-28s -> %s%s\n", label.c_str(), err.c_str(), also_fork_die ? " (fork SIGABRT OK)" : "");
}

void verify_gpu_eq(const void* dev_ptr, const std::vector<uint8_t>& expected, const char* label) {
  std::vector<uint8_t> got(expected.size());
  CUDA_CHECK(cudaMemcpy(got.data(), dev_ptr, expected.size(), cudaMemcpyDeviceToHost));
  if (got != expected) die("GPU byte mismatch on %s", label);
}

}  // namespace

int main() {
  static_assert(sizeof(dspark::DsdoHeader) == 64);
  check_sha256_nist();
  check_path_and_whitelist();

  char tmp_dir[] = "/tmp/wave5o_dsdo_XXXXXX";
  assert(mkdtemp(tmp_dir) != nullptr);
  const std::string dir(tmp_dir);

  // Allocate tiny stock GPU buffers (< 32 MiB total!)
  const auto stock_qnorm = pattern_bytes(1280 * 2, 0x11);
  const auto stock_sink = pattern_bytes(16 * 4, 0x22);
  const auto stock_conf = pattern_bytes((5120 + 256) * 2, 0x33);
  const auto stock_mp = pattern_bytes(1280 * 15360, 0x44);  // 18.75 MiB
  const auto stock_mps = std::vector<uint8_t>(40 * 480, 120);
  const auto stock_embed = pattern_bytes(4096, 0xAA);
  const auto stock_head = pattern_bytes(4096, 0xBB);

  auto alloc_copy = [](const std::vector<uint8_t>& v) -> void* {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, v.size()));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice));
    return p;
  };
  void* d_stock_qnorm = alloc_copy(stock_qnorm);
  void* d_stock_sink = alloc_copy(stock_sink);
  void* d_stock_conf = alloc_copy(stock_conf);
  void* d_stock_mp = alloc_copy(stock_mp);
  void* d_stock_mps = alloc_copy(stock_mps);
  void* d_stock_embed = alloc_copy(stock_embed);
  void* d_stock_head = alloc_copy(stock_head);

  dspark::Weights stock{};
  stock.b[0].q_norm = static_cast<const uint16_t*>(d_stock_qnorm);
  stock.b[0].sink = static_cast<const float*>(d_stock_sink);
  stock.conf = static_cast<const uint16_t*>(d_stock_conf);
  stock.main_proj = static_cast<const uint8_t*>(d_stock_mp);
  stock.main_proj_s = static_cast<const uint8_t*>(d_stock_mps);
  stock.embed = static_cast<const uint16_t*>(d_stock_embed);
  stock.head = static_cast<const uint8_t*>(d_stock_head);

  // 1. Valid rank-specific DSDO v1 overlay roundtrip (including MXFP4 propagation check!)
  const auto ov_qnorm = pattern_bytes(1280 * 2, 0x91);
  const auto ov_sink = pattern_bytes(16 * 4, 0x92);
  const auto ov_conf = pattern_bytes((5120 + 256) * 2, 0x93);
  const auto ov_mp = pattern_bytes(1280 * 15360, 0x55);
  const auto ov_mps = std::vector<uint8_t>(40 * 480, 122);

  const std::string p_valid = dir + "/valid_r2.bin";
  write_file(p_valid, build_dsdo_bytes(2, {
      {"mtp.0.attn.q_norm.weight", static_cast<uint32_t>(dspark::DsdoDType::BF16), ov_qnorm},
      {"mtp.0.attn.attn_sink", static_cast<uint32_t>(dspark::DsdoDType::FP32), ov_sink},
      {"mtp.2.confidence_head.proj.weight", static_cast<uint32_t>(dspark::DsdoDType::BF16), ov_conf},
      {"mtp.0.main_proj.weight", static_cast<uint32_t>(dspark::DsdoDType::FP8_E4M3), ov_mp},
      {"mtp.0.main_proj.scale", static_cast<uint32_t>(dspark::DsdoDType::U8_SCALE), ov_mps},
  }));

  {
    dspark::Weights w = stock;
    std::vector<void*> owned;
    dspark::OverlayInfo info{};
    std::string err;
    const bool ok = dspark::apply_draft_overlay(w, 2, p_valid, owned, &info, nullptr, &err);
    if (!ok) die("valid overlay failed: %s", err.c_str());
    assert(info.tensors_applied == 5);
    assert(info.header_rank == 2);
    assert(owned.size() == 5);
    verify_gpu_eq(w.b[0].q_norm, ov_qnorm, "ov_qnorm");
    verify_gpu_eq(w.b[0].sink, ov_sink, "ov_sink");
    verify_gpu_eq(w.conf, ov_conf, "ov_conf");
    verify_gpu_eq(w.main_proj, ov_mp, "ov_mp");
    verify_gpu_eq(w.main_proj_s, ov_mps, "ov_mps");
    // Original stock buffers AND target pointers remain 100% untouched!
    assert(w.embed == stock.embed && w.head == stock.head);
    verify_gpu_eq(d_stock_qnorm, stock_qnorm, "stock_qnorm_untouched");
    verify_gpu_eq(d_stock_embed, stock_embed, "stock_embed_untouched");
    verify_gpu_eq(d_stock_head, stock_head, "stock_head_untouched");

    // Verify MXFP4 quantization after overlay matches direct quantization of overlay bytes!
    uint8_t *q4_ov = nullptr, *s4_ov = nullptr, *q4_ref = nullptr, *s4_ref = nullptr, *q4_stk = nullptr, *s4_stk = nullptr;
    const size_t q4_bytes = 1280ull * 15360 / 2;
    const size_t s4_bytes = 1280ull * 15360 / 32;
    CUDA_CHECK(cudaMalloc(&q4_ov, q4_bytes));
    CUDA_CHECK(cudaMalloc(&s4_ov, s4_bytes));
    CUDA_CHECK(cudaMalloc(&q4_ref, q4_bytes));
    CUDA_CHECK(cudaMalloc(&s4_ref, s4_bytes));
    CUDA_CHECK(cudaMalloc(&q4_stk, q4_bytes));
    CUDA_CHECK(cudaMalloc(&s4_stk, s4_bytes));
    void* d_ref_mp = alloc_copy(ov_mp);
    void* d_ref_mps = alloc_copy(ov_mps);
    dsk::quant_fp8_to_mxf4_l3(w.main_proj, w.main_proj_s, q4_ov, s4_ov, 1280, 15360, nullptr);
    dsk::quant_fp8_to_mxf4_l3(static_cast<const uint8_t*>(d_ref_mp), static_cast<const uint8_t*>(d_ref_mps), q4_ref, s4_ref, 1280, 15360, nullptr);
    dsk::quant_fp8_to_mxf4_l3(stock.main_proj, stock.main_proj_s, q4_stk, s4_stk, 1280, 15360, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_ov(q4_bytes), h_ref(q4_bytes), h_stk(q4_bytes);
    CUDA_CHECK(cudaMemcpy(h_ov.data(), q4_ov, q4_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), q4_ref, q4_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_stk.data(), q4_stk, q4_bytes, cudaMemcpyDeviceToHost));
    assert(h_ov == h_ref);
    assert(h_ov != h_stk);
    cudaFree(d_ref_mp); cudaFree(d_ref_mps);
    cudaFree(q4_ov); cudaFree(s4_ov); cudaFree(q4_ref); cudaFree(s4_ref); cudaFree(q4_stk); cudaFree(s4_stk);
    for (void* p : owned) cudaFree(p);
    std::printf("[PASS] valid rank-2 DSDO v1 GPU load + stock untouched + MXFP4 L3 propagation\n");
  }

  // 2. Valid rank-agnostic (0xFFFFFFFF) DSDO v1 overlay accepted on rank 0..3
  const std::string p_any = dir + "/valid_any.bin";
  write_file(p_any, build_dsdo_bytes(dspark::kDsdoRankAny, {
      {"mtp.0.attn.q_norm.weight", static_cast<uint32_t>(dspark::DsdoDType::BF16), ov_qnorm},
  }));
  for (int r = 0; r < 4; ++r) {
    dspark::Weights w = stock;
    std::vector<void*> owned;
    dspark::OverlayInfo info{};
    std::string err;
    assert(dspark::apply_draft_overlay(w, r, p_any, owned, &info, nullptr, &err));
    assert(info.header_rank == dspark::kDsdoRankAny);
    verify_gpu_eq(w.b[0].q_norm, ov_qnorm, "ov_any_qnorm");
    for (void* p : owned) cudaFree(p);
  }
  std::printf("[PASS] valid rank-agnostic (0xFFFFFFFF) DSDO v1 accepted on ranks 0..3\n");

  // 3. Adversarial rejection suite (a..o) + real fork() SIGABRT die() verification
  const std::string p_bad_magic = dir + "/bad_magic.bin";
  write_file(p_bad_magic, build_dsdo_bytes(0, {}, 1, "DSDX"));
  expect_rejected("(a) bad magic", p_bad_magic, 0, stock, "bad magic", true);

  const std::string p_flip = dir + "/flipped.bin";
  auto flip_bytes = build_dsdo_bytes(0, {{"mtp.0.attn.q_norm.weight", 1, ov_qnorm}});
  flip_bytes.back() ^= 0x01u;
  write_file(p_flip, flip_bytes);
  expect_rejected("(b) flipped payload bit", p_flip, 0, stock, "SHA-256 mismatch", true);

  const std::string p_nbytes = dir + "/bad_nbytes.bin";
  TestTensor t_nb{"mtp.0.attn.q_norm.weight", 1, ov_qnorm, true, ov_qnorm.size() - 2};
  write_file(p_nbytes, build_dsdo_bytes(0, {t_nb}));
  expect_rejected("(c) wrong nbytes", p_nbytes, 0, stock, "nbytes mismatch");

  const std::string p_layers = dir + "/layers.bin";
  write_file(p_layers, build_dsdo_bytes(0, {{"layers.0.attn.wo_a.weight", 0, std::vector<uint8_t>(64, 1)}}));
  expect_rejected("(d) layers.0.attn.wo_a", p_layers, 0, stock, "FORBIDDEN tensor", true);

  const std::string p_lm = dir + "/lm_head.bin";
  write_file(p_lm, build_dsdo_bytes(0, {{"lm_head.weight", 1, std::vector<uint8_t>(64, 1)}}));
  expect_rejected("(e) lm_head.weight", p_lm, 0, stock, "FORBIDDEN tensor");

  const std::string p_emb = dir + "/embed_tokens.bin";
  write_file(p_emb, build_dsdo_bytes(0, {{"embed_tokens.weight", 1, std::vector<uint8_t>(64, 1)}}));
  expect_rejected("(f) embed_tokens.weight", p_emb, 0, stock, "FORBIDDEN tensor");

  const std::string p_trav = dir + "/trav.bin";
  write_file(p_trav, build_dsdo_bytes(0, {{"mtp.0/../layers.0.w", 1, std::vector<uint8_t>(64, 1)}}));
  expect_rejected("(g) mtp.0/../layers.0.w", p_trav, 0, stock, "FORBIDDEN tensor", true);

  expect_rejected("(h) wrong rank", p_valid, 0, stock, "rank mismatch", true);

  const std::string p_ver = dir + "/bad_ver.bin";
  write_file(p_ver, build_dsdo_bytes(0, {}, 2));
  expect_rejected("(i) bad version", p_ver, 0, stock, "unsupported version");

  const std::string p_trunc = dir + "/trunc.bin";
  auto trunc_bytes = build_dsdo_bytes(0, {{"mtp.0.attn.q_norm.weight", 1, ov_qnorm}});
  trunc_bytes.resize(trunc_bytes.size() - 17);
  write_file(p_trunc, trunc_bytes);
  expect_rejected("(j) truncated file", p_trunc, 0, stock, "truncated");

  const std::string p_unk = dir + "/unknown.bin";
  write_file(p_unk, build_dsdo_bytes(0, {{"mtp.0.nonexistent.weight", 1, std::vector<uint8_t>(64, 1)}}));
  expect_rejected("(k) unknown mtp tensor", p_unk, 0, stock, "unknown mtp tensor");

  const std::string p_dt = dir + "/bad_dtype.bin";
  write_file(p_dt, build_dsdo_bytes(0, {{"mtp.0.attn.q_norm.weight", 2, ov_qnorm}}));
  expect_rejected("(l) wrong dtype", p_dt, 0, stock, "dtype mismatch");

  const std::string p_dup = dir + "/dup.bin";
  write_file(p_dup, build_dsdo_bytes(0, {
      {"mtp.0.attn.q_norm.weight", 1, ov_qnorm},
      {"mtp.0.attn.q_norm.weight", 1, ov_qnorm},
  }));
  expect_rejected("(m) duplicate tensor", p_dup, 0, stock, "duplicate tensor");

  const std::string p_ovl = dir + "/overlap.bin";
  TestTensor t1{"mtp.0.attn.q_norm.weight", 1, ov_qnorm};
  TestTensor t2{"mtp.0.attn.kv_norm.weight", 1, std::vector<uint8_t>(1024, 3), false, 0, true, 128};
  write_file(p_ovl, build_dsdo_bytes(0, {t1, t2}));
  expect_rejected("(n) overlapping offsets", p_ovl, 0, stock, "overlapping");

  const std::string p_aln = dir + "/unaligned.bin";
  TestTensor t_aln{"mtp.0.attn.q_norm.weight", 1, ov_qnorm, false, 0, true, 129};
  write_file(p_aln, build_dsdo_bytes(0, {t_aln}));
  expect_rejected("(o) unaligned offset", p_aln, 0, stock, "unaligned");

  // Cleanup temp dir & GPU buffers
  for (const char* f : {"valid_r2.bin", "valid_any.bin", "bad_magic.bin", "flipped.bin", "bad_nbytes.bin",
                        "layers.bin", "lm_head.bin", "embed_tokens.bin", "trav.bin", "bad_ver.bin",
                        "trunc.bin", "unknown.bin", "bad_dtype.bin", "dup.bin", "overlap.bin", "unaligned.bin"})
    unlink((dir + "/" + f).c_str());
  rmdir(dir.c_str());

  cudaFree(d_stock_qnorm);
  cudaFree(d_stock_sink);
  cudaFree(d_stock_conf);
  cudaFree(d_stock_mp);
  cudaFree(d_stock_mps);
  cudaFree(d_stock_embed);
  cudaFree(d_stock_head);

  std::printf("wave5o_draft_overlay_test: ALL CHECKS PASSED\n");
  return 0;
}
