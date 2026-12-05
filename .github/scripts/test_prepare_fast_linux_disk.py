"""Cleanup boundary checks; never remove a real SDK in tests."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('disk', Path(__file__).with_name('prepare_fast_linux_disk.py'))
disk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(disk)
HOSTED = {'GITHUB_ACTIONS': 'true', 'RUNNER_OS': 'Linux', 'RUNNER_ENVIRONMENT': 'github-hosted'}


class DiskPreparation(unittest.TestCase):
    def test_default_is_non_destructive_even_off_runner(self):
        with patch('sys.argv', ['cleanup']), patch.dict(os.environ, {}, clear=True), patch.object(disk.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            disk.main()
        run.assert_not_called()

    def test_apply_refuses_other_environments(self):
        for key in HOSTED:
            env = dict(HOSTED)
            del env[key]
            with self.subTest(key=key), patch.dict(os.environ, env, clear=True), patch.object(disk.platform, 'system', return_value='Linux'), self.assertRaisesRegex(RuntimeError, 'github-hosted Linux'):
                disk.validate_environment()
        with patch.dict(os.environ, HOSTED, clear=True), patch.object(disk.platform, 'system', return_value='Darwin'), self.assertRaises(RuntimeError):
            disk.validate_environment()

    def test_apply_refuses_symlink_alias(self):
        with patch.dict(os.environ, HOSTED, clear=True), patch.object(disk.platform, 'system', return_value='Linux'), patch.object(Path, 'resolve', return_value=Path('/home/user')), self.assertRaisesRegex(RuntimeError, 'symlink'):
            disk.validate_environment()

    def test_hosted_apply_uses_only_fixed_unused_sdks(self):
        with patch('sys.argv', ['cleanup', '--apply']), patch.dict(os.environ, HOSTED, clear=True), patch.object(disk.platform, 'system', return_value='Linux'), patch.object(Path, 'resolve', autospec=True, side_effect=lambda p: p), patch.object(disk.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            disk.main()
        run.assert_called_once_with(['sudo', '-n', 'rm', '-rf', '--', '/usr/local/lib/android', '/usr/share/dotnet'], check=True)


if __name__ == '__main__':
    unittest.main()
