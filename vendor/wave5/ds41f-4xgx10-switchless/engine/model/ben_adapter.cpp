#include "model/ben_adapter.h"
#include "weights/layout.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace model::detail {
namespace {
constexpr const char* kParts[] = {
  "6b7a4173e550e49006a3de90b2c880651d9d9552d649fa005e18bcee84a9fe72",
  "5d5161725dd5fb7a13f236911d3f82195ddaf10509e95ea6f1104e43d2ef5fec",
  "9e5125c6cf5aacdb32b3ccb839aa90a357b7e8729e89c7ae6bfaec6a0149ed9f",
  "9d3d4e09649ca051539b0ac8ee90cfd3366344a929f55a56debf95b1f5a348b1"};
// Concatenated TP-local L2 results, in bind order, verified by reassembling all
// 160 tensors against MANIFEST.json at afcf905916fad4c5d1562438c862ba06a68af461.
constexpr const char* kMerged[] = {
  "e182d60b533e923f485d754947d41b6dde49fbc8ed8ea05db9ad4c88c41e1962",
  "d35c444ede9329a7e49607c80e7b416e143428b4f4fd16cb7cf2d81b3de818a9",
  "213e9555898e3e46ff4ee0abd909ae4349556d86d8d53948cb022f6a30c222fc",
  "85ac368aa9bc4ca4063cbc69b764da054216d968b4169348e00008c4082c5843"};
struct Projection { const char* name; int n, k; };
constexpr Projection kProj[] = {{"wkv",128,5120}, {"wq_a",320,5120}, {"wo_b",5120,2048}, {"wq_b",8192,1280}};
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
}  // namespace

bool ben_enabled() {
  const char* path = std::getenv("DSGB10_BEN_ADAPTER");
  if (!path) return false;
  require(*path, "empty DSGB10_BEN_ADAPTER");
  for (auto key : {"WEIGHTLESS_STEER_PATH", "WEIGHTLESS_STEER_ALPHA", "WEIGHTLESS_STEER_LAYERS",
                   "DSGB10_LOOP_ADAPTER", "DSGB10_AWQ_DUMP"})
    require(!std::getenv(key), "BF16 adapter requires GLP, loop adapter and calibration unset");
  return true;
}
void check_ben_cache(const std::string& tag, double disk, double keep) {
  // Production spill is private to this adapter, never a retained KV source.
  // Keep the original diskless qualification namespace strictly diskless.
  const bool trial = tag == "ben-afcf9059";
  const bool live = tag == "ben-afcf9059-prod";
  require(ben_enabled() ? keep == 0 && ((trial && disk == 0) || (live && disk == 234))
                        : !trial && !live,
          "BF16 adapter requires its isolated trial (0 GiB) or prod (234 GiB) tag and zero keep");
}
void check_ben_modes(const int (&modes)[4]) {
  for (int m : modes) require(m == modes[0] && (m == 0 || m == 1), "mixed TP4 BF16 adapter modes");
}

BenAdapter::BenAdapter(const std::string& file, int rank) : rank_(rank) {
  require(rank >= 0 && rank < 4, "bad adapter rank");
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  constexpr size_t bytes = 139958480;
  require(f && f.tellg() == std::streampos(bytes), "missing or wrong-sized adapter");
  // Fixed canonical safetensors encoding. Authenticate the directory AND payload before lookup.
  constexpr size_t header_size = bytes - 40 * 3497984;
  std::string header(header_size, '\0');
  factors_.resize((bytes - header_size) / sizeof(float));
  f.seekg(0);
  f.read(header.data(), header_size);
  f.read(reinterpret_cast<char*>(factors_.data()), bytes - header_size);
  require(f.good(), "short adapter read");
  Sha256 digest;
  digest.update(header.data(), header.size());
  digest.update(factors_.data(), bytes - header_size);
  require(digest.hex() == kParts[rank], "adapter digest or rank mismatch");
  for (float v : factors_) require(std::isfinite(v), "nonfinite adapter");
  std::vector<std::pair<size_t,size_t>> spans;
  for (int i = 0; i < 160; ++i) {
    const auto& p = kProj[i % 4];
    const std::string key = "\"base_model.model.layers." + std::to_string(i / 4) + ".attn." + p.name + ".lora_";
    auto offset = [&](char side, int rows, int cols) {
      const std::string prefix = key + side + ".weight\":{\"shape\":[" + std::to_string(rows) + "," +
          std::to_string(cols) + "],\"dtype\":\"F32\",\"data_offsets\":[";
      const auto pos = header.find(prefix);
      require(pos != std::string::npos, "adapter projection missing");
      const size_t start = std::stoull(header.substr(pos + prefix.size()));
      const size_t end = start + 4 * rows * cols;
      require(start % 4 == 0 && end <= bytes - header_size &&
              header.find(prefix + std::to_string(start) + "," + std::to_string(end) + "]}") == pos,
              "adapter span mismatch");
      spans.emplace_back(start, end);
      return start / 4;
    };
    offsets_[i] = offset('A', 32, p.k);
    require(offset('B', p.n, 32) == offsets_[i] + 32 * p.k, "adapter pair not contiguous");
  }
  std::sort(spans.begin(), spans.end());
  size_t next = 0;
  for (const auto& span : spans) { require(span.first == next, "adapter gap or overlap"); next = span.second; }
  require(next == bytes - header_size, "adapter trailing bytes");
}

std::vector<uint8_t> BenAdapter::merge(int layer, const std::string& name, int n, int k,
                                      const std::vector<uint8_t>& w, const std::vector<uint8_t>& scales) {
  const auto& p = kProj[count_ % 4];
  require(count_ < 160 && layer == count_ / 4 && name == p.name && n == p.n && k == p.k &&
          w.size() == size_t(n)*k && scales.size() == w.size()/1024, "adapter bind order or geometry mismatch");
  const float* a = factors_.data() + offsets_[count_];
  const float* b = a + 32*k;
  std::vector<uint8_t> out(w.size()*2);
  std::vector<double> delta(k);
  float fp8[127];
  for (int i = 0; i < 127; ++i) {
    const int e = i >> 3;
    fp8[i] = std::ldexp(float((i & 7) + (e ? 8 : 0)), std::max(1,e)-10);
  }
  for (int i = 0; i < n; ++i) {
    std::fill(delta.begin(), delta.end(), 0.0);
    for (int h = 0; h < 32; ++h)
      for (int j = 0; j < k; ++j) delta[j] += double(b[32*i+h]) * a[h*k+j];
    for (int j = 0; j < k; ++j) {
      const unsigned q = w[dsw::l1_offset(i,j,k)], s = scales[(i/32)*(k/32)+j/32];
      require((q & 127) != 127 && s != 255, "invalid E4M3 or UE8M0");
      const float x = std::ldexp(fp8[q & 127], int(s)-127);
      // Publisher merge: ordered double dot, cast sum to float, then BF16 round-to-nearest-even.
      const float merged = float((q & 128 ? -x : x) + delta[j]);
      uint32_t bits;
      std::memcpy(&bits, &merged, sizeof(bits));
      const uint16_t bf = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
      require((bf & 0x7f80) != 0x7f80, "invalid BF16 merge");
      std::memcpy(out.data() + dsw::l1_offset(i,2*j,2*k), &bf, 2);
    }
  }
  merged_.update(out.data(), out.size());
  ++count_;
  return out;
}
std::string BenAdapter::finish() {
  require(count_ == 160, "incomplete BF16 bind");
  const auto hash = merged_.hex();
  ++count_;
  require(hash == kMerged[rank_], "BF16 output digest mismatch: check stock 1214 pack and scales");
  return hash;
}
}  // namespace model::detail
