"""The packaged entrypoint applies an opt-in cap without changing defaults."""
import contextlib
import io
import unittest
from unittest.mock import patch
import test_scaffold as scaffold

entry = scaffold.entry


class SsdCapacityConfigTests(unittest.TestCase):
    def test_cap_passes_from_launcher_to_all_ranks_only(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                driver = scaffold.ScaffoldTests()
                _, default = driver.launch(rank)
                _, larger = driver.launch(rank, ('--disk-gib', '200'))
                before, env = default.call_args.args
                after, actual_env = larger.call_args.args
                cap = before[0].index('--disk-gib') + 1
                self.assertEqual(before[0][cap], '160')
                self.assertEqual(after[0], before[0][:cap] + ['200'] + before[0][cap + 1:])
                self.assertEqual(after[1:], before[1:])
                self.assertEqual(actual_env, env)

    def test_invalid_cap_is_rejected_before_launch(self):
        for invalid in ('0', '-1', '1.5', 'nan', str(1 << 33)):
            with self.subTest(cap=invalid), contextlib.redirect_stderr(io.StringIO()), \
                    patch.object(entry, 'supervise') as run:
                with self.assertRaises(SystemExit):
                    scaffold.ScaffoldTests().launch(0, ('--disk-gib', invalid))
                run.assert_not_called()
