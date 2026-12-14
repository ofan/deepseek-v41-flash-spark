"""First-install CLI checks with small local weights and no Docker daemon."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import spark


class SparkTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(spark, 'BASE', self.root))
        self.enterContext(patch.object(spark.socket, 'gethostname', return_value='node2'))
        self.enterContext(patch.object(spark.shutil, 'disk_usage')).return_value.free = 192 * 2**30
        self.enterContext(redirect_stdout(io.StringIO()))
        (self.root / 'fleet.conf').write_text(''.join(f'RANK{n}_HOSTNAME=node{n}\n' for n in range(4)))
        (self.root / 'spill').mkdir()
        (self.root / 'tools').mkdir()
        (self.root / 'tools/ring_test').touch()
        model = self.root / 'model'
        model.mkdir()
        hashes = []
        for name in ['rank2.dsw', 'engram-l1-r2of4.bin', 'engram-l14-r2of4.bin',
                     'engram_hashmap.bin', 'tokenizer.json', 'config.json']:
            (model / name).write_bytes(b'test')
            hashes.append(hashlib.sha256(b'test').hexdigest() + '  ' + name + '\n')
        (model / 'SHA256SUMS').write_text(''.join(hashes))
        self.containers = ''
        self.ring = 'rank 2: passed; proxy posted 123'
        self.calls = []
        real_run = subprocess.run

        def fake_run(argv, **kwargs):
            if argv[0] == 'sha256sum':
                return real_run(argv, **kwargs, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(argv[0], 'docker')
            self.calls.append(argv)
            if argv[1] == 'ps':
                output = self.containers
            elif argv[1] == 'image':
                output = 'arm64'
            elif 'nvidia-smi' in argv:
                output = 'NVIDIA GB10'
            elif 'pico-ring-check' in argv:
                self.assertEqual(kwargs['timeout'], 300)
                output = self.ring
            else:
                output = 'container-id'
            return subprocess.CompletedProcess(argv, 0, output)

        self.enterContext(patch.object(spark.subprocess, 'run', side_effect=fake_run))

    def cli(self, *args, answer='run'):
        with patch('sys.argv', ['spark.py', *args]), patch('builtins.input', return_value=answer):
            spark.main()

    def test_pull_then_run(self):
        self.cli('pull')
        self.assertIn(['docker', 'pull', '--platform', 'linux/arm64', spark.IMAGE], self.calls)
        self.assertEqual((self.root / 'rank').read_text(), '2\n')
        self.cli('run')
        ring, launch = self.calls[-2:]
        self.assertEqual(ring[-6:], [spark.IMAGE, '--fleet', spark.FLEET, '--rank', '2', 'correct'])
        self.assertEqual(launch[-7:], [spark.IMAGE, '--rank', '2', '--fleet', spark.FLEET, '--steering', 'glp39'])
        self.assertIn('--pull=never', launch)
        self.assertIn('/dev/infiniband', launch)
        self.assertIn(f'type=bind,src={self.root}/model,dst=/opt/package/model,readonly', launch)
        self.cli('run', '--steering', 'off')
        self.assertEqual(self.calls[-1][-2:], ['--steering', 'off'])

    def test_bad_weights_stop_before_download(self):
        (self.root / 'model/rank2.dsw').write_bytes(b'wrong')
        with self.assertRaises(subprocess.CalledProcessError):
            self.cli('pull')
        self.assertFalse(any('pull' in argv for argv in self.calls))

    def test_incomplete_manifest_does_not_verify_an_unlisted_rank(self):
        manifest = self.root / 'model/SHA256SUMS'
        manifest.write_text(manifest.read_text().split('\n', 1)[1])
        with self.assertRaisesRegex(SystemExit, 'rank2.dsw or its checksum'):
            self.cli('pull')
        self.assertFalse(any('pull' in argv for argv in self.calls))

    def test_missing_ring_pass_or_confirmation_never_starts_server(self):
        self.cli('pull')
        self.ring = 'rank 1: passed;'
        with self.assertRaisesRegex(SystemExit, 'missing ring pass'):
            self.cli('run')
        self.ring = 'rank 2: passed;'
        with self.assertRaisesRegex(SystemExit, 'before launch'):
            self.cli('run', answer='')
        self.assertFalse(any('-d' in argv for argv in self.calls))

    def test_refuse_existing_container_sessions_or_insufficient_space(self):
        self.containers = 'pico'
        with self.assertRaisesRegex(SystemExit, 'existing pico'):
            self.cli('pull')
        self.containers = ''
        spark.shutil.disk_usage.return_value.free -= 1
        with self.assertRaisesRegex(SystemExit, '192 GiB'):
            self.cli('pull')
        (self.root / 'spill/session').touch()
        with self.assertRaisesRegex(SystemExit, 'saved sessions'):
            self.cli('pull')
        self.assertTrue(all(argv[1] == 'ps' for argv in self.calls))

    def test_do_not_guess_a_rank_or_use_a_different_image(self):
        self.cli('pull')
        (self.root / 'image.ref').write_text('other')
        with self.assertRaisesRegex(SystemExit, 'image or rank changed'):
            self.cli('run')
        (self.root / 'fleet.conf').write_text('RANK0_HOSTNAME=node2\nRANK1_HOSTNAME=node2\n')
        with self.assertRaisesRegex(SystemExit, 'four distinct hostnames'):
            self.cli('run')
        self.assertFalse(any('pico-ring-check' in argv for argv in self.calls))
