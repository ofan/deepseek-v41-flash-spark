"""Exercise the current checkpoint path without fetching weights or running Docker."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import spark

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = script('convert-assets')
vision = script('prepare-vision')


def digest(data):
    return hashlib.sha256(data).hexdigest()


class AssetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_1214_conversion_plans_local_vision_only_for_new_assets(self):
        for pin, reuse, expected in [(spark.FLASH, False, 1), (spark.FLASH, True, 0), (spark.LOCK, False, 0)]:
            args = ['convert-assets', '--checkpoint', str(self.root), '--checkpoint-revision', pin['model_revision']]
            with patch('sys.argv', args + (['--reuse'] if reuse else [])), redirect_stdout(io.StringIO()) as output:
                convert.main()
            commands = json.loads(output.getvalue())['commands']
            self.assertEqual(sum(Path(c[0]).name == 'dsw_verify' for c in commands), 4)
            plans = [c for c in commands if Path(c[1]).name == 'prepare-vision.py']
            self.assertEqual(len(plans), expected)
            if expected:
                self.assertIn(spark.FLASH['model_revision'], plans[0])
                self.assertIn('--execute', plans[0])
        self.assertFalse(list(self.root.iterdir()))

    def test_snapshot_metadata_and_all_shards_required(self):
        (self.root/'config.json').write_bytes(b'config')
        for i in range(1, 49):
            (self.root/f'model-{i:05d}-of-00048.safetensors').write_bytes(bytes([i]))
        hashes = ''.join(digest(bytes([i])) for i in range(1, 49))
        pin = dict(metadata_sha256={'config.json': digest(b'config')}, shard_hashes_sha256=digest(hashes.encode()))
        convert.verify_1214(self.root, pin)
        (self.root/'model-00048-of-00048.safetensors').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'shard mismatch'):
            convert.verify_1214(self.root, pin)
        (self.root/'config.json').write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'metadata'):
            convert.verify_1214(self.root, pin)

    def test_local_pack_order_offsets_hash_and_no_overwrite(self):
        (self.root/'model.safetensors.index.json').write_text('{}')
        (self.root/'shard').write_bytes(struct.pack('<Q', 2) + b'{}' + b'aabbcc')
        names = ['image_start', 'vision.b', 'aligner.a']
        rows = [dict(name=n, shard='shard', shape=[1], dtype='BF16', data_offsets=[2*i, 2*i+2])
                for i, n in enumerate(names)]
        self.enterContext(patch.object(vision, 'inventory', return_value=(rows, {'shard': (b'{}', {})})))
        header = {n: dict(dtype='BF16', shape=[1], data_offsets=[2*i, 2*i+2]) for i, n in enumerate(reversed(names))}
        raw = json.dumps(header, separators=(',', ':')).encode()
        raw += b' ' * (-len(raw) % 8)
        expected = struct.pack('<Q', len(raw)) + raw + b'ccbbaa'
        vision.pack_1214(self.root, self.root, digest(expected))
        self.assertEqual((self.root/'vision.safetensors').read_bytes(), expected)
        with self.assertRaisesRegex(ValueError, 'replace'):
            vision.pack_1214(self.root, self.root, digest(expected))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            vision.pack_1214(self.root, self.root/'bad', '0'*64)
        self.assertFalse((self.root/'bad/vision.safetensors').exists())


class InstallationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(spark, 'BASE', self.root))
        self.enterContext(patch.object(spark.shutil, 'disk_usage')).return_value.free = 200 * 2**30
        self.enterContext(patch('builtins.input', return_value='run'))
        (self.root/'fleet.conf').write_text(''.join(f'RANK{i}_HOSTNAME=s{i}\n' for i in range(4)))
        (self.root/'tools').mkdir()
        (self.root/'tools/ring_test').touch()
        (self.root/'spill').mkdir()
        self.model = self.root/'model-1214'
        self.model.mkdir()
        self.hostname = self.enterContext(patch.object(spark.socket, 'gethostname'))
        self.calls = []
        run = subprocess.run

        def fake_run(cmd, **kwargs):
            if cmd[0] == 'sha256sum':
                return run(cmd, **kwargs, capture_output=True)
            self.assertEqual(cmd[0], 'docker')
            self.calls.append(cmd)
            output = ''
            if cmd[1] == 'image':
                output = 'arm64'
            elif 'nvidia-smi' in cmd:
                output = 'NVIDIA GB10'
            elif '/usr/bin/python3' in cmd:
                self.assertIn(spark.IMAGE, cmd)
                self.assertIn('none', cmd)
                output = json.dumps(self.base)
            elif 'pico-ring-check' in cmd:
                output = f'rank {self.rank}: passed;'
            return subprocess.CompletedProcess(cmd, 0, output)

        self.enterContext(patch.object(spark.subprocess, 'run', side_effect=fake_run))
        self.base = dict(model_revision=spark.LOCK['model_revision'], vision_pack_sha256=spark.LOCK['vision_pack_sha256'],
                         vision_files_sha256={'vision.safetensors': spark.LOCK['vision_pack_sha256'], 'vision_encoder.py': 'code'},
                         engine_sha256='engine', frontend_sha256='front', glp39_sha256='vector')
        self.enterContext(patch.dict(spark.FLASH, vision_pack_sha256=digest(b'vision.safetensors'),
                                     metadata_sha256={n: digest(n.encode()) for n in ('config.json', 'tokenizer.json')}))
        names = ['config.json', 'tokenizer.json', 'vision.safetensors', 'engram_hashmap.bin']
        for rank in range(4):
            names += [f'rank{rank}.dsw', f'engram-l1-r{rank}of4.bin', f'engram-l14-r{rank}of4.bin']
        receipt = dict(model=spark.FLASH['model_repository'], revision=spark.FLASH['model_revision'],
                       verification_engine_commit=spark.LOCK['engine_commit'], all_conversion_commands_exit_zero=True,
                       all_verification_commands_exit_zero=True, sha256={n: digest(n.encode()) for n in names})
        bundle = self.root/'bundle/model'
        bundle.mkdir(parents=True)
        (bundle/'asset-hashes.json').write_text(json.dumps(receipt))
        for n in names:
            (bundle/n).write_bytes(n.encode())
        self.deploy = self.root/'work/deploy'
        self.deploy.mkdir(parents=True)
        setup = (ROOT/'docs/setup-spark.md').read_text()
        lists = re.search(r"<<'LISTS'\n(.*?)\nLISTS\n", setup, re.S).group(1)
        run([sys.executable, '-B', '-c', lists], cwd=self.root, capture_output=True, check=True)
        (self.model/'asset-hashes.json').write_text(json.dumps(receipt))

    def stage(self, rank):
        self.rank = rank
        self.hostname.return_value = f's{rank}'
        files = (self.deploy/f'rank{rank}.files').read_text().splitlines()
        self.assertEqual('vision.safetensors' in files, rank == 0)
        for n in files:
            (self.model/n).write_bytes(n.encode())
        (self.model/'SHA256SUMS').write_bytes((self.deploy/f'rank{rank}.sha256').read_bytes())

    def cli(self, action):
        with patch('sys.argv', ['spark.py', action]):
            spark.main()

    def test_deployment_lists_to_pull_and_launch_all_four_ranks(self):
        profiles = set()
        for rank in (1, 2, 3, 0):
            self.stage(rank)
            self.cli('pull')
            self.cli('run')
            launch = self.calls[-1]
            self.assertIn(f'type=bind,src={self.model},dst=/opt/package/model,readonly', launch)
            profile = self.root/'profile-1214.json'
            self.assertIn(f'type=bind,src={profile},dst=/opt/package/profile.json,readonly', launch)
            self.assertEqual(f'type=bind,src={self.model}/vision.safetensors,dst=/opt/package/vision/vision.safetensors,readonly' in launch, rank == 0)
            self.assertEqual(launch[-7:], [spark.IMAGE, '--rank', str(rank), '--fleet', spark.FLEET, '--steering', 'glp39'])
            profiles.add(profile.read_text())
        self.assertEqual(len(profiles), 1)
        profile = json.loads(profiles.pop())
        for key in ('engine_sha256', 'frontend_sha256', 'glp39_sha256'):
            self.assertEqual(profile[key], self.base[key])
        self.assertEqual(profile['vision_files_sha256']['vision_encoder.py'], 'code')
        self.assertEqual(profile['vision_files_sha256']['vision.safetensors'], spark.FLASH['vision_pack_sha256'])
        for key in ('model_repository', 'model_revision', 'vision_pack_sha256'):
            self.assertEqual(profile[key], spark.FLASH[key])

    def test_no_fallback_on_missing_vision_mixed_receipt_or_changed_profile(self):
        self.stage(0)
        (self.model/'vision.safetensors').unlink()
        with self.assertRaisesRegex(SystemExit, 'missing vision'):
            self.cli('pull')
        self.stage(0)
        sums = self.model/'SHA256SUMS'
        sums.write_text(sums.read_text().replace(digest(b'rank0.dsw'), '0'*64))
        with self.assertRaisesRegex(SystemExit, 'local checksums'):
            self.cli('pull')
        self.assertFalse(any(cmd[1] == 'pull' for cmd in self.calls))
        self.stage(0)
        self.cli('pull')
        (self.root/'profile-1214.json').write_text('{}')
        with self.assertRaisesRegex(SystemExit, 'profile or conversion changed'):
            self.cli('run')
        self.assertFalse(any('pico-ring-check' in cmd for cmd in self.calls))
