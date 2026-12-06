"""Source/build-pipeline contract tests. No network, Node, npm or asset build."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import update_llama_chat as update

class UpdateChatTests(unittest.TestCase):
    def test_removed_prebuilt_mode_is_rejected_before_running_any_tool(self):
        with mock.patch('sys.argv', ['update_llama_chat.py', '--built-source', '/untrusted/dist']), mock.patch.object(update, 'run') as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                update.main()
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_fresh_checkout_tests_before_build_and_overrides_agentic_environment(self):
        for unit_failure in [False, True]:
            with self.subTest(unit_failure=unit_failure), tempfile.TemporaryDirectory() as directory:
                source = Path(directory)
                unit_args = ('npm', 'run', 'test:unit', '--', '--run',
                    'tests/unit/chat-service-server-config.test.ts',
                    'tests/unit/model-load-progress.test.ts')
                def checked_run(*args, **kwargs):
                    if unit_failure and args == unit_args:
                        raise update.subprocess.CalledProcessError(1, list(args))
                with mock.patch('sys.argv', ['update_llama_chat.py']), mock.patch.dict(update.os.environ, {'VITE_PUBLIC_AGENTIC': 'true'}), mock.patch.object(update.tempfile, 'TemporaryDirectory') as temporary, mock.patch.object(update, 'run', side_effect=checked_run) as run, mock.patch.object(update, 'install_build') as install:
                    temporary.return_value.__enter__.return_value = directory
                    if unit_failure:
                        with self.assertRaises(update.subprocess.CalledProcessError):
                            update.main()
                    else:
                        update.main()
                self.assertEqual(run.call_args_list[2], mock.call('git', 'fetch', '--depth', '1', 'origin', update.COMMIT, cwd=source))
                unit_index = next(i for i, call in enumerate(run.call_args_list) if call.args == unit_args)
                self.assertEqual(run.call_args_list[unit_index - 1], mock.call('npm', 'ci', '--no-audit', '--no-fund', cwd=source/'ui/apps/chat'))
                unit_call = run.call_args_list[unit_index]
                self.assertEqual(unit_call.kwargs['cwd'], source/'ui/apps/chat')
                self.assertEqual(unit_call.kwargs['env']['VITE_PUBLIC_AGENTIC'], 'false')
                if unit_failure:
                    self.assertEqual(unit_index, len(run.call_args_list) - 1)
                    install.assert_not_called()
                else:
                    build = run.call_args_list[unit_index + 1]
                    self.assertEqual(build.args, ('npm', 'run', 'build'))
                    self.assertEqual(build.kwargs['cwd'], source/'ui/apps/chat')
                    self.assertEqual(build.kwargs['env']['VITE_PUBLIC_AGENTIC'], 'false')
                    install.assert_called_once_with(source, update.DESTINATION)

    def test_wrong_source_revision_refuses_before_changing_vendor_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'source'
            destination = Path(directory)/'vendor'
            destination.mkdir()
            sentinel = destination/'operator-data.txt'
            sentinel.write_text('preserve')
            with mock.patch.object(update.subprocess, 'check_output', return_value='wrong-head\n'), mock.patch.object(update, 'run') as run:
                with self.assertRaisesRegex(SystemExit, 'Expected pinned UI source.*wrong-head.*rebuild'):
                    update.install_build(source, destination)
            self.assertEqual(sentinel.read_text(), 'preserve')
            self.assertEqual(list(destination.iterdir()), [sentinel])
            run.assert_not_called()

if __name__ == '__main__':
    unittest.main()
