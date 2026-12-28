"""Host-only matrix for the predicates used by the cone serving trial.

Run: TMPDIR=$PWD/.tmp python3 -m unittest discover -s tests -p test_cone_serving.py
No model, GPU, server, network, or cross-build is exercised here.
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "vendor/wave5/ds41f-4xgx10-switchless/engine"


class ConeServingPolicy(unittest.TestCase):
    def test_host_matrix(self):
        source = r"""
#include "server/cone_policy.h"
#include <cassert>
using namespace srv::cone_policy;
int main() {
  Config base{true, false, false, false, 0, 0, 8192, 8, 0, 1};
  assert(cone_config_ok(base) && diff_config_ok(base));
  // Each existing cone guard is exercised independently.
  for (int i=0; i<7; ++i) {
    Config c=base;
    switch(i) {
      case 0: c.serve=false; break; case 1: c.spec=true; break;
      case 2: c.graphs=true; break; case 3: c.disk_gib=1; break;
      case 4: c.keep_gib=1; break; case 5: c.prefill_rows=4096; break;
      case 6: c.small_rows=9; break;
    }
    assert(!cone_config_ok(c) && !diff_config_ok(c));
  }
  for (int no_engram=0; no_engram<2; ++no_engram)
    for (int slice : {0, 64}) for (int reuse : {0, 1, 2, -1}) {
      Config c=base; c.no_engram=no_engram; c.slice=slice; c.reuse_exact=reuse;
      assert(cone_config_ok(c));
      assert(diff_config_ok(c)==(!no_engram && slice==0 && reuse==1));
    }
  for (int loop=0; loop<2; ++loop) for (int prediction=0; prediction<2; ++prediction)
    assert(diff_request_ok(loop,prediction)==(!loop && !prediction));
  for (int active=0; active<2; ++active) assert(diff_start_ok(active)==!active);
  for (int during=0; during<2; ++during) for (int after=0; after<2; ++after)
    assert(completed_prefill(during,after)==(!during && !after));
}
"""
        # Explicit workspace-local location: Python's default temp selection is not trusted.
        scratch = ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cone-serving-", dir=scratch) as tmp:
            src = Path(tmp) / "matrix.cpp"
            exe = Path(tmp) / "matrix"
            src.write_text("#include <initializer_list>\n" + source)
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(ENGINE),
                    str(src),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
