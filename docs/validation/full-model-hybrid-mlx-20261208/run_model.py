"""Run one explicitly scoped, pressure-guarded current-model qualification phase."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
from darwin_usage import sample_process

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--phase', choices=['cpu', 'hybrid'], required=True)
parser.add_argument('--probe', type=Path, required=True)
parser.add_argument('--plugin', type=Path, required=True)
parser.add_argument('--model', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
prefix = args.output / 'checkpoint'
command = [str(args.probe)]
if args.phase != 'cpu':
    command += ['--hybrid-experts', str(args.plugin), 'mlx', 'metal', str(8 << 20), '0.5', '8', str(1536 << 20), str(128 << 20), str(512 << 20)]
command += ['--benchmark', '1', '1', '1']
if args.phase != 'cpu':
    command += ['--plugin-option', 'ep.mlx.cache_limit_bytes', '536870912']
command += [str(args.model), str(prefix), str(48 << 30), '32', '100', '200', '300']
env = os.environ.copy()
for key in list(env):
    if key.startswith('ONNXRUNTIME_EP_MLX_') or key in ['ONNX_GENAI_TRACE', 'NXRT_EXEC_PHASE_PROFILE', 'MLX_MAX_MB_PER_BUFFER', 'MLX_MAX_OPS_PER_BUFFER']:
        env.pop(key, None)
env.update(ONNX_GENAI_EP='cpu', RAYON_NUM_THREADS='4', ONNX_GENAI_CPU_DECODE_THREADS='4', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', VECLIB_MAXIMUM_THREADS='4', ONNX_GENAI_PROFILE_OPS='0', ONNX_GENAI_ORT_LIB='/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib')
if args.phase != 'cpu':
    env['ONNXRUNTIME_EP_MLX_CACHE_LIMIT_BYTES'] = 'invalid-environment-value'
    env['ONNXRUNTIME_EP_MLX_TRACE'] = str(args.output / 'mlx.trace.json')
receipt = {
    'phase': args.phase, 'status': 'starting', 'argv': command,
    'probe_sha256': hashlib.sha256(args.probe.read_bytes()).hexdigest(),
    'plugin_sha256': hashlib.sha256(args.plugin.read_bytes()).hexdigest(),
    'precedence_probe': 'explicit cache bytes must override invalid ONNXRUNTIME_EP_MLX_CACHE_LIMIT_BYTES',
    'pressure_policy': {'min_free_percent': 8, 'max_warning_seconds': 30, 'timeout_seconds': 600, 'min_disk_bytes': 8 << 30},
    'samples': [],
}
def save():
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')

with open('/tmp/onnx-genai-hostlock-darwin.flock', 'r+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt['lock_inode'] = os.fstat(lock.fileno()).st_ino
    assert receipt['lock_inode'] == 366497966, 'shared host lock inode changed'
    receipt['physical_memory_bytes'] = int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.memsize'], text=True))
    source = json.loads((args.model.parent / 'download-receipt.json').read_text())
    receipt['model_repository'] = source['repository']
    receipt['model_revision'] = source['revision']
    receipt['verified_model_members'] = []
    for member in source['files']:
        path = args.model.parent / Path(member['path']).name
        assert path.stat().st_size == member['bytes'], f'model extent changed: {path}'
        with path.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        assert digest == member['sha256'], f'model hash changed: {path}'
        receipt['verified_model_members'].append({'name': path.name, 'bytes': member['bytes'], 'sha256': digest})

    (args.output / 'processes-before.txt').write_text(subprocess.check_output(['/bin/ps', '-axo', 'pid=,ppid=,%cpu=,comm='], text=True))
    save()
    with (args.output / 'stdout.jsonl').open('w') as stdout, (args.output / 'stderr.log').open('w') as stderr:
        start = time.monotonic()
        process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        receipt.update(pid=process.pid, status='running')
        save()
        warning_since = None
        try:
            while process.poll() is None:
                memory = subprocess.check_output(['/usr/bin/memory_pressure', '-Q'], text=True)
                free = re.search(r'System-wide memory free percentage:\s*(\d+)%', memory)
                if not free:
                    raise RuntimeError('cannot read memory headroom; stop phase and repair pressure observation')
                pressure = int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], text=True))
                now = time.monotonic()
                usage = sample_process(process.pid)
                receipt['samples'].append({'elapsed_s': now-start, 'free_percent': int(free[1]), 'pressure_level': pressure, 'process_usage': usage})
                save()
                if pressure not in [1, 2] or int(free[1]) < 8:
                    raise RuntimeError(f'memory-pressure guard stopped this phase: level={pressure}, free={free[1]}%; this does not establish a safe device-residency policy')
                warning_since = (warning_since or now) if pressure == 2 else None
                if warning_since is not None and now-warning_since >= 30:
                    raise RuntimeError('sustained warning pressure exceeded 30 seconds; reduce live backing before another forward')
                if now-start >= 600 or shutil.disk_usage(args.output).free < 8 << 30:
                    raise RuntimeError('phase exceeded time/disk admission guard; inspect recorded state before retrying')
                time.sleep(1)
            receipt['returncode'] = process.returncode
            if process.returncode:
                raise RuntimeError(f'checkpoint probe exited {process.returncode}; inspect stderr.log')
            receipt['status'] = 'completed; numerical comparison not yet asserted'
        except BaseException as error:
            receipt.update(status='failed', error=str(error))
            raise
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            receipt.update(returncode=process.returncode, elapsed_s=time.monotonic()-start)
            save()
print(json.dumps({'phase': args.phase, 'status': receipt['status'], 'output': str(args.output)}))
