// Host-only fixture for CopyRepoSeed load-status receipts; no CUDA or engine runtime.
#include <cstdio>
#include <cstdlib>

#include "../vendor/wave5/ds41f-4xgx10-switchless/engine/server/copy.h"

int main(int argc, char** argv) {
  using srv::CopyRepoSeed;
  if (argc == 2 && std::strcmp(argv[1], "--status-names") == 0) {
    const CopyRepoSeed::LoadStatus names[] = {
        CopyRepoSeed::LoadStatus::Disabled, CopyRepoSeed::LoadStatus::Unconfigured,
        CopyRepoSeed::LoadStatus::Missing, CopyRepoSeed::LoadStatus::Unreadable,
        CopyRepoSeed::LoadStatus::IoError, CopyRepoSeed::LoadStatus::Short,
        CopyRepoSeed::LoadStatus::Oversize, CopyRepoSeed::LoadStatus::Truncated,
        CopyRepoSeed::LoadStatus::Empty, CopyRepoSeed::LoadStatus::Loaded};
    for (const auto status : names) std::printf("%s\n", CopyRepoSeed::load_status_name(status));
    return 0;
  }

  CopyRepoSeed seed;
  const char* invocation = std::getenv("INVOCATION_ID");
  std::printf("%s\n", seed.receipt_line(invocation).c_str());
  std::printf("active=%d size=%d hash=%016llx\n", seed.active() ? 1 : 0, seed.size(),
              (unsigned long long)seed.content_hash());
  return 0;
}
