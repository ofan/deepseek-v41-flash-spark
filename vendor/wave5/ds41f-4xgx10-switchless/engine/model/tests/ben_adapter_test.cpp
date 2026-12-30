// Host-only: no CUDA, RPC, or inference. With two arguments, stream the 160 rank-local
// L1/scale pairs on stdin in bind order and emit L2 results to stdout for independent reassembly.
#include "model/ben_adapter.h"
#include <cstdio>
#include <stdexcept>
using namespace model::detail;
static void check(bool ok) { if (!ok) throw std::runtime_error("check failed"); }
template<class F> void rejects(F f) {
  try { f(); } catch (const std::runtime_error&) { return; }
  throw std::runtime_error("accepted invalid input");
}
int main(int argc, char** argv) try {
  if (argc == 1) {
    unsetenv("DSGB10_BEN_ADAPTER");
    check(!ben_enabled());
    check_ben_cache("stock",234,1);
    rejects([]{ check_ben_cache("ben-afcf9059",0,0); });
    check_ben_modes({0,0,0,0}); check_ben_modes({1,1,1,1});
    rejects([]{ check_ben_modes({1,1,0,1}); });
    setenv("DSGB10_BEN_ADAPTER","",1); rejects(ben_enabled);
    setenv("DSGB10_BEN_ADAPTER","fixture",1);
    for (auto key : {"WEIGHTLESS_STEER_PATH","WEIGHTLESS_STEER_ALPHA","WEIGHTLESS_STEER_LAYERS",
                     "DSGB10_LOOP_ADAPTER","DSGB10_AWQ_DUMP"}) {
      setenv(key,"0",1); rejects(ben_enabled); unsetenv(key);
    }
    check(ben_enabled());
    check_ben_cache("ben-afcf9059",0,0);
    rejects([]{ check_ben_cache("stock",0,0); });
    rejects([]{ check_ben_cache("ben-afcf9059",234,0); });
    rejects([]{ check_ben_cache("ben-afcf9059",0,1); });
    rejects([]{ BenAdapter a("/dev/null",0); });
    std::puts("PASS: default off, GLP/loop/calibration exclusion, TP agreement, file and cache guards");
    return 0;
  }
  check(argc == 3 || (argc == 4 && std::string(argv[3]) == "layer0"));
  const int rank = std::stoi(argv[2]);
  BenAdapter a(argv[1],rank);
  rejects([&]{ a.finish(); });
  rejects([&]{ a.merge(0,"wq_a",320,5120,{},{}); });
  auto read = [](size_t n) {
    std::vector<uint8_t> v(n);
    check(std::fread(v.data(),1,n,stdin) == n);
    return v;
  };
  for (int l = 0; l < 40; ++l) {
    auto run = [&](const char* key, int n, int k) {
      auto w = read(n*k);
      auto s = read(n*k/1024);
      auto out = a.merge(l,key,n,k,w,s);
      check(std::fwrite(out.data(),1,out.size(),stdout) == out.size());
      std::fflush(stdout);
    };
    run("wkv",128,5120); run("wq_a",320,5120); run("wo_b",5120,2048); run("wq_b",8192,1280);
    if (argc == 4) {
      rejects([&]{ a.finish(); });
      check(std::getc(stdin) == EOF && !std::ferror(stdin));
      return 0;
    }
  }
  check(std::getc(stdin) == EOF && !std::ferror(stdin));
  std::fprintf(stderr,"rank %d %s\n",rank,a.finish().c_str());
  return 0;
} catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
