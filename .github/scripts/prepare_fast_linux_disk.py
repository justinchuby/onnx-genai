#!/usr/bin/env python3
"""Reclaim unused SDKs on the disposable Fast Linux hosted runner only."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess

# Fast Linux uses Rust, Python and the system C/C++ toolchain, not these SDKs.
UNUSED_SDKS = (Path('/usr/local/lib/android'), Path('/usr/share/dotnet'))


def validate_environment():
    required = {'GITHUB_ACTIONS': 'true', 'RUNNER_OS': 'Linux',
                'RUNNER_ENVIRONMENT': 'github-hosted'}
    if platform.system() != 'Linux' or any(os.environ.get(k) != v for k, v in required.items()):
        raise RuntimeError('SDK cleanup requires GitHub Actions on a github-hosted Linux runner; use --dry-run elsewhere')
    for path in UNUSED_SDKS:
        # Refuse aliases into another location, including symlinked ancestors.
        if path.resolve() != path:
            raise RuntimeError(f'refusing SDK cleanup through a symlink: {path}; inspect the runner image')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--apply', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    print('Unused Fast Linux SDK paths:', *(str(p) for p in UNUSED_SDKS), flush=True)
    if not args.apply:
        print('Dry run: no files removed')
        return
    validate_environment()
    print('Filesystem before SDK cleanup:', shutil.disk_usage('/'), flush=True)
    # No caller-supplied path, shell expansion, package manager or user directory.
    subprocess.run(['sudo', '-n', 'rm', '-rf', '--', *(str(p) for p in UNUSED_SDKS)], check=True)
    print('Filesystem after SDK cleanup:', shutil.disk_usage('/'), flush=True)


if __name__ == '__main__':
    main()
