#!/usr/bin/env python3
"""Prepared only. Run with host GPU access under the inherited validation lock after Session inventory.
No Cargo, restore, cleanup, private lock, profiler or performance claim.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import time

ROOT = Path('/tmp/nxrt-dynamic-expert-selection-20261204')
ROOT_PROOF = Path('/tmp/nxrt-dynamic-expert-selection-full-proof-20261204-r1.json')
PRIVATE_COMMIT = '8111071edcf43a25c1bf7b2aceab08ee93ace120'
PRIVATE_TREE = '566526cf5d1a45cd08a6e540648764bb3731d887'
R7_SHA = 'eb0063ca15dd6952b3eb962815d11f4188af9ea6f18fd964f8a4985c409cbc51'
FLOOR = int(3.5 * 1024**3)
GROWTH = 256 * 1024**2
LOG_LIMIT = 64 * 1024**2
CASES = [
    ('cpu', 'executor::native_graph_tests::expert_dispatch_fixture::dynamic_selection::funded_mlx_dynamic_costs_choose_cpu_without_body_compute'),
    ('target', 'executor::native_graph_tests::expert_dispatch_fixture::dynamic_selection::funded_mlx_dynamic_costs_choose_target_and_match_source'),
    ('crossing', 'executor::native_graph_tests::expert_dispatch_fixture::dynamic_selection::funded_mlx_dynamic_costs_cross_at_group_rows'),
]

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def git(path, *args):
    return subprocess.check_output(['git', *args], cwd=path)

def verify_tree(path, proof, root_style=False):
    assert git(path, 'rev-parse', 'HEAD').decode().strip() == proof['head'], str(path)
    staged = digest(git(path, 'diff', '--cached', '--binary'))
    unstaged = digest(git(path, 'diff', '--binary'))
    whole = digest(git(path, 'diff', '--binary', 'HEAD'))
    if root_style:
        assert staged == proof['staged_diff_sha256']
        assert unstaged == proof['unstaged_diff_sha256']
        assert whole == proof['tracked_diff_sha256']
    else:
        assert staged == proof['staged_sha256']
        assert unstaged == proof['unstaged_sha256']
        assert whole == proof['diff_sha256']
        assert git(path, 'status', '--porcelain').decode() == proof['status']
    names = [os.fsdecode(n) for n in git(path, 'ls-files', '--others', '--exclude-standard', '-z').split(b'\0') if n]
    current = {}
    links = {}
    for name in names:
        file = path / name
        mode = file.lstat().st_mode
        assert stat.S_ISREG(mode) or stat.S_ISLNK(mode), name
        current[name] = {'mode': mode, 'sha256': sha(file)}
        if file.is_symlink():
            links[name] = os.readlink(file)
    assert current == proof['untracked'], f'{path} untracked mismatch'
    return links

def verify_private_commit(path, proof):
    # Canonical PR177 committed exactly the pre-build frozen patch. Do not
    # require the old dirty HEAD, or silently accept an arbitrary current tree.
    assert git(path, 'rev-parse', 'HEAD').decode().strip() == PRIVATE_COMMIT
    assert git(path, 'rev-parse', 'HEAD^{tree}').decode().strip() == PRIVATE_TREE
    assert not git(path, 'status', '--porcelain')
    assert not proof['untracked']
    assert digest(git(path, 'diff', '--binary', proof['head'], PRIVATE_COMMIT)) == proof['diff_sha256']
    return {'commit': PRIVATE_COMMIT, 'tree': PRIVATE_TREE, 'build_base': proof['head'], 'build_patch_identical': True}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, default=Path('/tmp/nxrt-mlx-initializer-context-sources-production-20261204-r7/candidate.dylib'))
    # Required until the immutable R7 image and exact published SHA exist.
    parser.add_argument('--library-sha256', default=R7_SHA)
    parser.add_argument('--output', type=Path, required=True, help='Fresh result directory, must not exist')
    parser.add_argument('--timeout', type=float, default=240)
    parser.add_argument('--session-receipt', type=Path, required=True, help='Passed new Session MLX inventory phase receipt, with its preserved EXE hashes')
    args = parser.parse_args()
    assert args.library_sha256 == R7_SHA, 'only the exact published R7 image is admitted'
    assert args.timeout > 0
    fd = int(os.environ['NXRT_VALIDATION_LOCK_FD'])
    generation = json.loads(Path('/tmp/onnx-genai-hostlock-darwin.generation.json').read_text())
    def check_lock():
        a, b = os.fstat(fd), os.stat(generation['path'])
        assert a.st_ino == b.st_ino == generation['inode'] and a.st_dev == b.st_dev
    check_lock()
    initial_free = os.statvfs('/tmp')
    initial_free = initial_free.f_bavail * initial_free.f_frsize
    def disk_guard():
        st = os.statvfs('/tmp')
        free = st.f_bavail * st.f_frsize
        assert free >= FLOOR, '3.5 GiB disk floor'
        assert initial_free - free <= GROWTH, '256 MiB total replay growth'
        return free
    disk_guard()
    assert not args.output.exists(), 'result directory must be new'
    assert not args.library.is_symlink(), 'run the immutable R7 artifact itself'
    artifact_path = args.library.with_name('provenance.json')
    artifact = json.loads(artifact_path.read_text())
    assert Path(artifact['artifact']).resolve() == args.library.resolve()
    assert artifact['resource_enabled'] and not artifact['completion_test_probe']
    assert sha(args.library) == artifact['sha256'] == args.library_sha256
    root_proof = json.loads(ROOT_PROOF.read_text())
    session_receipt = json.loads(args.session_receipt.read_text())
    assert session_receipt['status'] == 'passed' and session_receipt['phase'] == 'session-mlx-inventory'
    assert session_receipt['source_proof'] == root_proof
    inventories = [row for row in session_receipt['steps'] if row['kind'] == 'inventory']
    assert len(inventories) == 3
    assert {row['inventory'][0] for row in inventories if len(row['inventory']) == 1} == {name for _, name in CASES}
    assert all(row['exit_code'] == 0 and len(row['executables']) == 1 for row in inventories)
    images = [row['executables'][0] for row in inventories]
    assert len({image['sha256'] for image in images}) == 1
    assert all(Path(image['path']).name.endswith(Path(image['build_origin']).name) and Path(image['build_origin']).name.startswith('onnx_runtime_session-') for image in images)
    assert all(sha(image['path']) == image['sha256'] for image in images)
    exe = Path(images[0]['path']); exe_sha = images[0]['sha256']
    assert not exe.is_symlink() and os.access(exe, os.X_OK)
    assert not (exe.stat().st_mode & 0o222), 'preserved Session executable must be read-only'
    assert not (args.library.stat().st_mode & 0o222), 'R7 artifact must be read-only'
    private = Path(artifact['source'])
    root_links = verify_tree(ROOT, root_proof, True)
    private_relation = verify_private_commit(private, artifact['source_proof'])
    proof_files = {str(ROOT_PROOF): sha(ROOT_PROOF), str(args.session_receipt): sha(args.session_receipt), str(artifact_path): sha(artifact_path)}
    headers = {}
    for kind in ['resource_headers', 'ort_headers', 'sdk']:
        assert artifact['source_proof'][kind], f'missing {kind} proof'
        headers.update(artifact['source_proof'][kind])
    def verify_all():
        check_lock(); disk_guard()
        assert verify_tree(ROOT, root_proof, True) == root_links
        assert verify_private_commit(private, artifact['source_proof']) == private_relation
        for path, expected in proof_files.items():
            assert sha(path) == expected, path
        for path, expected in headers.items():
            assert sha(path) == expected, path
        assert sha(exe) == exe_sha and sha(args.library) == args.library_sha256
    verify_all()
    args.output.mkdir()
    missing = args.output / 'deliberately-missing-ort'
    assert not missing.exists()
    env = os.environ.copy()
    env.update(NXRT_MLX_PLUGIN_PATH=str(args.library.resolve()), DYLD_LIBRARY_PATH='/tmp/nxrt-mlx-storage-owner-prefix-v1/lib', DYLD_PRINT_LIBRARIES='1', TOOLCHAINS='/tmp/nxrt-metal-toolchain-mount/Metal.xctoolchain', NXRT_ORT_LIB_DIR=str(missing), ORT_DYLIB_PATH=str(missing / 'libonnxruntime.dylib'), ONNX_GENAI_ORT_LIB=str(missing / 'libonnxruntime.dylib'), ONNX_GENAI_ORT_LIB_DIR=str(missing), RAYON_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    for key in list(env):
        if key.startswith('ONNXRUNTIME_EP_MLX_NO_') or key.startswith('ONNXRUNTIME_EP_MLX_EXPERIMENTAL_') or key in ['NXRT_REQUIRE_ORT_TESTS', 'ONNXRUNTIME_EP_MLX_TRACE', 'DYLD_INSERT_LIBRARIES', 'DYLD_FALLBACK_LIBRARY_PATH']:
            env.pop(key, None)
    receipt = {'status': 'starting', 'scope': 'functional, dispatch, provenance and source reuse; no latency or RSS claim', 'root_source_proof': root_proof, 'private_commit_relation': private_relation, 'session_inventory_receipt': str(args.session_receipt), 'candidate': artifact, 'executable': {'path': str(exe), 'sha256': exe_sha}, 'proof_file_hashes': proof_files, 'lock': generation, 'initial_free_bytes': initial_free, 'helper_sha256': sha(__file__), 'prior_r5_parser_fix': 'actual dyld records may follow a libtest status prefix on the same line', 'environment': {k:v for k,v in env.items() if k.startswith(('NXRT_', 'ORT_', 'ONNX_', 'ONNXRUNTIME_EP_MLX_', 'DYLD_', 'TOOLCHAINS', 'RAYON_', 'OMP_', 'OPENBLAS_', 'VECLIB_'))}, 'steps': []}
    def save():
        (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    save()
    def run(command, step_env, log):
        verify_all()
        assert not log.exists()
        row = {'command': command, 'log': str(log), 'start_free_bytes': disk_guard(), 'terminal': False}
        receipt['steps'].append(row); save()
        child = None
        try:
            started = time.monotonic()
            with log.open('x') as stream:
                child = subprocess.Popen(command, cwd=ROOT, env=step_env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(fd,))
                row['pid'] = child.pid; save()
                while child.poll() is None:
                    disk_guard()
                    assert log.stat().st_size <= LOG_LIMIT, '64 MiB stdout limit'
                    if time.monotonic() - started > args.timeout:
                        raise TimeoutError('replay process-group timeout')
                    time.sleep(.25)
                row['exit_code'] = child.wait()
        finally:
            if child is not None:
                # Terminate any descendants too, even when the direct child exited.
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                try: child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try: os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    child.wait(timeout=5)
                try: os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                try: os.killpg(child.pid, 0)
                except ProcessLookupError: row['terminal'] = True
                assert row['terminal'], 'process-group survivors remain'
                row['exit_code'] = child.returncode
            save()
            verify_all()
        assert row['exit_code'] == 0, log.read_text()[-6000:]
        assert log.stat().st_size <= LOG_LIMIT
        text = log.read_text()
        loaded = []
        for line in text.splitlines():
            # libtest prints a test-status prefix without a newline, so dyld's
            # genuine UUID/load record can begin in the middle of that line.
            marker = re.search(r'\bdyld(?:\[\d+\])?:', line)
            if marker:
                loaded.extend(re.findall(r'(/[^\n]*?\.dylib)(?=\s|$)', line[marker.end():]))
        assert loaded, 'DYLD_PRINT_LIBRARIES yielded no load evidence'
        assert not [p for p in loaded if re.fullmatch(r'libonnxruntime(?:\.[0-9]+)*\.dylib', Path(p).name)], 'core ORT loaded'
        row['loaded_dylibs'] = sorted(set(loaded)); row['log_sha256'] = sha(log); save()
        return row, text
    try:
        for mode, selector in CASES:
            inventory_log = args.output / (mode + '-inventory.log')
            command = [str(exe), selector, '--exact', '--ignored', '--test-threads=1']
            row, text = run(command + ['--list'], env, inventory_log)
            assert re.findall(r'(?m)^(.+): test$', text) == [selector], 'exact ignored inventory mismatch'
            assert re.search(r'(?m)^1 test, 0 benchmarks$', text), 'inventory count/footer mismatch'
            row['inventory_selector'] = selector; save()
            trace = args.output / (mode + '-trace.json')
            assert not trace.exists()
            row, text = run(command, env | {'ONNXRUNTIME_EP_MLX_TRACE': str(trace)}, args.output / (mode + '-run.log'))
            assert re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;', text) == [('1', '0', '0')]
            assert trace.is_file() and 0 < trace.stat().st_size <= LOG_LIMIT
            events = json.loads(trace.read_text())
            events = events if isinstance(events, list) else events['traceEvents']
            counts = collections.Counter(e['name'] for e in events)
            imports = [e for e in events if e['name'] == 'mlx.immutable_import']
            kernels = {e.get('args', {}).get('kernel') for e in events if e.get('cat') == 'op.fast'}
            assert any(Path(p).resolve() == args.library.resolve() for p in row['loaded_dylibs']), 'actual run did not load the pinned R7 candidate'
            row.update(trace=str(trace), trace_sha256=sha(trace), counts=dict(counts), immutable_imports=imports, fast_kernels=sorted(str(k) for k in kernels if k))
            save()
            computes = sum(v for k,v in counts.items() if k.startswith('mlx.compute['))
            if mode == 'cpu':
                assert computes == counts['mlx.eval'] == 0, 'CPU-selected groups must not execute the MLX body (cold compilation is allowed)'
                row['selection_claim'] = 'actual Session CPU policy, four independent source oracles; zero target execution'
            elif mode == 'target':
                assert computes >= 4 and counts['mlx.eval'] >= 4, 'target-selected groups must execute actual MLX'
                row['selection_claim'] = 'actual Session target policy, four changing-input source oracles'
            else:
                assert computes == counts['mlx.eval'] == 2, 'same kernel/policy must execute exactly the independently proved 2-row and 3-row target groups'
                row['selection_claim'] = 'same routed kernel/policy: group rows 1/2/3/1 select CPU/target/target/CPU, preferred loan one fragment'
            save()
        verify_all(); receipt['status'] = 'passed'; receipt['final_free_bytes'] = disk_guard(); save()
    except BaseException as error:
        receipt.update(status='failed', error=repr(error)); save(); raise

if __name__ == '__main__':
    main()
