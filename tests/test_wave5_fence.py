"""CPU regression for the actual Wave 5 reader, with simulated TP witnesses."""
import json
import os
import sys
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'vendor/wave5/ds41f-4xgx10-switchless/engine'


def compile_reader(out):
    src = (ENGINE / 'server/serve.cpp').read_text()
    (out / 'reader.inc').write_text(src[src.index('constexpr uint32_t kMaxFrame'):src.index('struct Session {')])
    subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-pthread', '-I', str(ENGINE), '-I', str(out),
                    str(ROOT / 'tests/wave5_fence_fixture.cpp'), '-o', str(out / 'reader')],
                   env={**os.environ, 'TMPDIR': str(out)}, check=True)


class Fence(unittest.TestCase):
    def test_socket_cutoff_and_durable_barrier(self):
        scratch = ROOT / '.tmp'
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            compile_reader(Path(work))
            subprocess.run(['./reader'], cwd=work, timeout=25, check=True)


def interop():
    """Use Cargo's exact artifacts, not an arbitrary lib from the target directory."""
    scratch = ROOT / '.tmp'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        out = Path(work)
        compile_reader(out)
        env = {**os.environ, 'TMPDIR': work}
        env.setdefault('CARGO_TARGET_DIR', str(out / 'target'))
        stream = subprocess.check_output(
            ['cargo', 'build', '--lib', '--offline', '--locked', '--message-format=json'],
            cwd=ENGINE.parent / 'frontend', text=True, env=env)
        libraries = {}
        for row in map(json.loads, stream.splitlines()):
            if row['reason'] == 'compiler-artifact':
                for name in row['filenames']:
                    if name.endswith('.rlib'):
                        libraries[row['target']['name']] = Path(name)
        subprocess.run(['rustc', '--edition=2021', str(ROOT / 'tests/wave5_fence_client.rs'),
                        '-L', f"dependency={libraries['tokio'].parent}",
                        '--extern', f"dsfront={libraries['dsfront']}", '--extern', f"tokio={libraries['tokio']}",
                        '-o', 'client'], env=env, cwd=work, check=True)
        with subprocess.Popen(['./reader', 'interop'], cwd=work) as reader:
            try:
                subprocess.run(['./client'], cwd=work, timeout=12, check=True)
            finally:
                (out / 'end').touch()
            if reader.wait(timeout=5):
                raise RuntimeError('reader fixture failed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--interop']:
        interop()
    else:
        unittest.main()
