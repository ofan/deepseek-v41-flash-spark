"""Offline CopyRepoSeed load-status and startup-receipt qualification."""
from pathlib import Path
import os
import re
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / 'vendor/wave5/ds41f-4xgx10-switchless/engine/server/serve.cpp'
FIXTURE = ROOT / 'tests/copy_repo_seed_status_fixture.cpp'
MAGIC = b'DSRS\x00\x00\x00\x01'
RECEIPT = re.compile(
    r'^serve: CopyRepoSeed load: status=(\S+) tokens=(\d+) hash=([0-9a-f]{16}) '
    r'bytes=(-?\d+) format=(\S+) invocation=(\S+) path=(.*)$')


def hist_hash(tokens):
    mask = (1 << 64) - 1
    h = (0x9E3779B97F4A7C15 ^ len(tokens)) & mask
    i = 0
    while i + 2 <= len(tokens):
        word = (tokens[i] & 0xffffffff) | ((tokens[i + 1] & 0xffffffff) << 32)
        h = ((h ^ word) * 0xD6E8FEB86659FD93) & mask
        h ^= h >> 32
        i += 2
    if i < len(tokens):
        h = ((h ^ (tokens[i] & 0xffffffff)) * 0xD6E8FEB86659FD93) & mask
        h ^= h >> 32
    return h


def raw_seed(tokens):
    return struct.pack('<%di' % len(tokens), *tokens)


def dsrs_seed(tokens):
    return MAGIC + struct.pack('<I', len(tokens)) + raw_seed(tokens)


class CopyRepoSeedStatusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build_dir = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.build_dir.name) / 'copy_repo_seed_status_fixture'
        subprocess.run(
            ['g++', '-std=c++20', '-O0', '-Wall', '-Wextra', '-Werror', '-pthread', str(FIXTURE), '-o', str(cls.binary)],
            cwd=ROOT, check=True, capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.build_dir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def run_seed(self, seed_enabled='1', path=None, invocation=None):
        env = {k: v for k, v in os.environ.items()
               if k not in ('DSGB10_COPY_REPO_SEED', 'DSGB10_COPY_REPO_SEED_PATH', 'INVOCATION_ID')}
        env['DSGB10_COPY_REPO_SEED'] = seed_enabled
        if path is not None:
            env['DSGB10_COPY_REPO_SEED_PATH'] = str(path)
        if invocation is not None:
            env['INVOCATION_ID'] = invocation
        run = subprocess.run([str(self.binary)], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.splitlines()
        self.assertEqual(len(lines), 2, run.stdout)
        receipt = RECEIPT.match(lines[0])
        self.assertIsNotNone(receipt, lines[0])
        state = re.match(r'^active=(\d+) size=(\d+) hash=([0-9a-f]{16})$', lines[1])
        self.assertIsNotNone(state, lines[1])
        fields = receipt.groups()
        return {
            'status': fields[0],
            'tokens': int(fields[1]),
            'hash': fields[2],
            'bytes': int(fields[3]),
            'format': fields[4],
            'invocation': fields[5],
            'path': fields[6],
            'active': int(state.group(1)),
            'size': int(state.group(2)),
            'state_hash': state.group(3),
        }

    def assert_seed(self, result, status, tokens=0, digest='0' * 16, size=-1,
                    fmt='none', invocation='unset', path='unset', active=0):
        self.assertEqual(result['status'], status)
        self.assertEqual(result['tokens'], tokens)
        self.assertEqual(result['size'], tokens)
        self.assertEqual(result['hash'], digest)
        self.assertEqual(result['state_hash'], digest)
        self.assertEqual(result['bytes'], size)
        self.assertEqual(result['format'], fmt)
        self.assertEqual(result['invocation'], invocation)
        self.assertEqual(result['path'], str(path) if path != 'unset' else 'unset')
        self.assertEqual(result['active'], active)

    def test_status_names_cover_every_state(self):
        run = subprocess.run([str(self.binary), '--status-names'],
                             capture_output=True, text=True, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), [
            'disabled', 'unconfigured', 'missing', 'unreadable', 'io_error',
            'short', 'oversize', 'truncated', 'empty', 'loaded'])

    def test_disabled_does_not_load_configured_path(self):
        path = self.dir / 'valid.bin'
        path.write_bytes(raw_seed([1, 2]))
        result = self.run_seed(seed_enabled='0', path=path, invocation='inv-disabled')
        self.assert_seed(result, 'disabled', size=-1, invocation='inv-disabled')

    def test_unconfigured_when_path_missing_or_empty(self):
        for env_path in (None, ''):
            with self.subTest(path=env_path):
                result = self.run_seed(path=env_path)
                self.assert_seed(result, 'unconfigured', size=-1)

    def test_missing_path_is_distinct_from_unreadable(self):
        path = self.dir / 'absent.bin'
        result = self.run_seed(path=path)
        self.assert_seed(result, 'missing', size=-1, path=path)

    def test_unreadable_symlink_loop(self):
        path = self.dir / 'loop.bin'
        path.symlink_to(path.name)
        result = self.run_seed(path=path)
        self.assert_seed(result, 'unreadable', size=-1, path=path)

    def test_short_files_are_rejected(self):
        for size in (0, 1, 3):
            with self.subTest(size=size):
                path = self.dir / ('short-%d.bin' % size)
                path.write_bytes(b'x' * size)
                result = self.run_seed(path=path)
                self.assert_seed(result, 'short', size=size, path=path)

    def test_oversize_file_is_rejected_without_reading(self):
        path = self.dir / 'oversize.bin'
        with path.open('wb') as f:
            f.truncate((64 << 20) + 1)
        result = self.run_seed(path=path)
        self.assert_seed(result, 'oversize', size=(64 << 20) + 1, path=path)

    def test_truncated_dsrs_is_broken_not_loaded(self):
        path = self.dir / 'truncated.dsrs'
        path.write_bytes(MAGIC + struct.pack('<I', 2) + struct.pack('<i', 7))
        result = self.run_seed(path=path)
        self.assert_seed(result, 'truncated', size=16, fmt='dsrs', path=path)

    def test_valid_empty_dsrs_seed_distinguished_from_missing(self):
        path = self.dir / 'empty.dsrs'
        path.write_bytes(dsrs_seed([]))
        result = self.run_seed(path=path, invocation='inv-empty')
        self.assert_seed(result, 'empty', size=12, fmt='dsrs', invocation='inv-empty', path=path)

    def test_loaded_raw_seed_count_hash_and_invocation(self):
        tokens = [5, 6, 7]
        path = self.dir / 'raw.bin'
        path.write_bytes(raw_seed(tokens))
        result = self.run_seed(path=path, invocation='inv-raw-42')
        self.assert_seed(result, 'loaded', tokens=3, digest='%016x' % hist_hash(tokens),
                         size=12, fmt='raw', invocation='inv-raw-42', path=path, active=1)

    def test_loaded_dsrs_seed_count_hash_and_path_with_spaces(self):
        tokens = [10, 20, 30, 40, 50]
        path = self.dir / 'seed dsrs.bin'
        path.write_bytes(dsrs_seed(tokens))
        result = self.run_seed(path=path)
        self.assert_seed(result, 'loaded', tokens=5, digest='%016x' % hist_hash(tokens),
                         size=32, fmt='dsrs', path=path, active=1)

    def test_startup_keeps_original_receipt_and_adds_status_receipt(self):
        source = SERVE.read_text()
        old = 'serve: DSGB10_COPY_REPO_SEED=1 (immutable shared repo SAM: %d tokens, hash=%016llx, zero cross-session leakage)'
        new = 'rs.receipt_line(std::getenv("INVOCATION_ID"))'
        self.assertIn(old, source)
        self.assertIn(new, source)
        self.assertLess(source.index(old), source.index(new))


if __name__ == '__main__':
    unittest.main()
