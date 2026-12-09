"""Run the preregistered Apple GPU sweep, holding the shared Darwin lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--host', type=Path, required=True)
parser.add_argument('--baseline', type=Path, required=True)
parser.add_argument('--candidate', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
protocol = json.loads((ROOT / 'protocol.json').read_text())
args.output.mkdir(exist_ok=False, parents=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

host_hash = digest(args.host)
plugins = {'baseline': args.baseline, 'null': args.baseline, 'candidate': args.candidate}
expected_hashes = {
    arm: protocol['candidate_plugin_sha256' if arm == 'candidate' else 'baseline_plugin_sha256']
    for arm in plugins
}
manifest = {
    'status': 'running',
    'protocol_sha256': digest(ROOT / 'protocol.json'),
    'runner_sha256': digest(Path(__file__)),
    'host_sha256': host_hash,
    'rows': [],
}

def save():
    (args.output / 'results.json').write_text(json.dumps(manifest, indent=2) + '\n')

save()
with open('/tmp/onnx-genai-hostlock-darwin.flock', 'r+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest['lock_inode'] = os.fstat(lock.fileno()).st_ino
    if manifest['lock_inode'] != 366497966:
        raise RuntimeError('shared host lock inode changed; restore coordination before timing')
    try:
        for index, cell in enumerate(protocol['order']):
            plugin = plugins[cell['arm']]
            if digest(args.host) != host_hash or digest(plugin) != expected_hashes[cell['arm']]:
                raise RuntimeError('frozen host/plugin fingerprint changed; refusing timing')
            processes = subprocess.check_output(
                ['/bin/ps', '-axo', 'pid=,ppid=,%cpu=,comm='], text=True
            )
            (args.output / f'{index:02d}.processes.txt').write_text(processes)
            entries = [line.split(maxsplit=3) for line in processes.splitlines()]
            parents = {int(row[0]): int(row[1]) for row in entries if len(row) == 4}
            ancestors = set()
            ancestor = os.getpid()
            while ancestor and ancestor not in ancestors:
                ancestors.add(ancestor)
                ancestor = parents.get(ancestor, 0)
            busy = [row for row in entries if len(row) == 4 and int(row[0]) not in ancestors and float(row[2]) >= 90]
            if busy:
                raise RuntimeError(f'foreign CPU load exceeds protocol guard: {busy}')
            name = f"executor::native_graph_tests::mlx_whole_packed_moe_{cell['workload']}_bank_latency_sample"
            listing = subprocess.check_output([str(args.host), name, '--ignored', '--exact', '--list'], text=True)
            if listing.splitlines().count(name + ': test') != 1:
                raise RuntimeError(f'exact benchmark test did not resolve: {name}\n{listing}')
            env = os.environ.copy()
            for key in list(env):
                if key.startswith('ONNXRUNTIME_EP_MLX_') or key in ['ONNX_GENAI_PROFILE_OPS', 'MTL_CAPTURE_ENABLED']:
                    env.pop(key, None)
            env.update(NXRT_MLX_PLUGIN_PATH=str(plugin), ONNX_GENAI_ORT_LIB='/tmp/nxrt-intentionally-missing-ort/libonnxruntime.dylib')
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            start = time.perf_counter()
            run = subprocess.run([str(args.host), name, '--ignored', '--exact', '--nocapture'], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            wall = time.perf_counter() - start
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            (args.output / f'{index:02d}.log').write_text(run.stdout)
            if run.returncode or f'test {name} ... ok' not in run.stdout:
                raise RuntimeError(f'GPU benchmark {index} failed; inspect {index:02d}.log')
            samples = [json.loads(line.removeprefix('NXRT_WHOLE_MOE_LATENCY ')) for line in run.stdout.splitlines() if line.startswith('NXRT_WHOLE_MOE_LATENCY ')]
            if len(samples) != 1:
                raise RuntimeError(f'GPU benchmark {index} emitted {len(samples)} sample records')
            sample = samples[0]
            if len(sample['warmups_ns']) != 16 or len(sample['samples_ns']) != 64:
                raise RuntimeError(f'GPU benchmark {index} sample count differs from protocol')
            manifest['rows'].append(dict(cell, index=index, plugin_sha256=expected_hashes[cell['arm']], process_wall_s=wall, process_cpu_s=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, loadavg=os.getloadavg(), **sample))
            save()
            print(f"{index + 1}/{len(protocol['order'])}: {cell}", flush=True)
        manifest['status'] = 'complete'
    except BaseException as error:
        manifest['status'] = 'invalid'
        manifest['error'] = str(error)
        raise
    finally:
        save()
