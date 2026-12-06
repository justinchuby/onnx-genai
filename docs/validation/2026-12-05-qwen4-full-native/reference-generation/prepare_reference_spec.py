"""Prepare portable exact-source regeneration inputs; never run a model or download.

The checkpoint is read-only. Complete byte hashes are mandatory and unchanged.
Local verification receipts are new evidence, not original network-download records.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_file(path, expected, expected_bytes, deadline):
    path = path.resolve(strict=True)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, 'rb', buffering=0) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or (expected_bytes is not None and before.st_size != expected_bytes):
            raise ValueError(f'{path}: expected original regular file of {expected_bytes} bytes, got {before.st_size}; obtain the pinned source')
        digest = hashlib.sha256()
        done, last_event = 0, time.monotonic()
        while chunk := stream.read(8 * 1024**2):
            if time.monotonic() > deadline:
                raise TimeoutError(f'{path}: local source verification exceeded --max-seconds; retain failed evidence and retry with sufficient time')
            digest.update(chunk)
            done += len(chunk)
            if time.monotonic() - last_event >= 5:
                print(json.dumps({'event': 'verify_original_source', 'file': path.name, 'bytes': done}), flush=True)
                last_event = time.monotonic()
        after = os.fstat(stream.fileno())
        identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if identity(before) != identity(after) or digest.hexdigest() != expected:
            raise ValueError(f'{path}: bytes changed or SHA256 differs from pinned {expected}; do not change reference pins to accept another checkpoint')
        return {'bytes': after.st_size, 'sha256': digest.hexdigest(), 'descriptor_verified': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--inputs-json', type=Path, required=True, help='JSON object mapping all eight source_inputs roles to exact local paths; hashes remain template-pinned')
    parser.add_argument('--out-dir', type=Path, required=True, help='fresh metadata directory OUTSIDE read-only model directory')
    parser.add_argument('--case', choices=('short', '17-eos'), default='short')
    parser.add_argument('--max-seconds', type=float, default=3600.)
    args = parser.parse_args()
    if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error('--max-seconds must be finite positive')
    model, output = args.model_dir.resolve(strict=True), args.out_dir.resolve()
    if output == model or output.is_relative_to(model):
        parser.error('--out-dir must be outside the readonly original model directory')
    template_path = Path(__file__).with_name('source-spec.template.json')
    spec = json.loads(template_path.read_text())
    if args.inputs_json.stat().st_size > 1024**2:
        parser.error('--inputs-json exceeds1MiB; supply only eight role/path entries')
    inputs = json.loads(args.inputs_json.read_text())
    if not isinstance(inputs, dict) or set(inputs) != set(spec['source_inputs']):
        parser.error('--inputs-json keys must exactly match template source_inputs; no source roles can be omitted')
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.max_seconds
    try:
        owner = {'repository': spec['repository'], 'revision': spec['revision'], 'kind': 'local_exact_byte_verification_not_network_download'}
        spec['owner_manifest'] = str(output / 'owner.json')
        spec['owner_manifest_sha256'] = write_new(output / 'owner.json', owner)
        spec['source_root'] = str(model)
        for role, item in spec['source_inputs'].items():
            source = Path(inputs[role]).expanduser().resolve(strict=True)
            if source.stat().st_size > 32 * 1024**2:
                raise ValueError(f'{role}: audit source exceeds32MiB; expected a pinned source file, not weights')
            verified_file(source, item['sha256'], None, deadline)
            item['path'] = str(source)
        for item in spec['files']:
            if Path(item['file']).name != item['file']:
                raise ValueError('checkpoint member must be one original basename')
            proof = verified_file(model / item['file'], item['sha256'], item['bytes'], deadline)
            receipt_path = output / (item['file'] + '.local-verification.json')
            receipt = {'file': item['file'], 'revision': spec['revision'], 'status': 'verified_complete_original_source',
                       'kind': 'local_exact_byte_verification_not_network_download', **proof,
                       'expected_bytes': item['bytes'], 'expected_sha256': item['sha256']}
            item['download_receipt'] = str(receipt_path)
            item['download_receipt_sha256'] = write_new(receipt_path, receipt)
            header = (template_path.parent / item['header_manifest']).resolve(strict=True)
            verified_file(header, item['header_manifest_sha256'], None, deadline)
            item['header_manifest'] = str(header)
            if not 0 < item['header_bytes'] <= 16 * 1024**2:
                raise ValueError('audited header prefix must fit16MiB and contain no payload')
            with (model / item['file']).open('rb') as source_stream:
                prefix = source_stream.read(item['header_bytes'])
            if len(prefix) != item['header_bytes'] or hashlib.sha256(prefix).hexdigest() != item['header_prefix_sha256']:
                raise ValueError(f"{item['file']}: original header prefix differs from published exact audit; do not emit another layout")
            prefix_path = output / (item['file'] + '.header')
            with prefix_path.open('xb') as stream:
                stream.write(prefix)
            item['header_prefix_file'] = str(prefix_path)
        if args.case == '17-eos':
            spec['expected_probe'] = {'prefill_ids': [100,200,300,400,248044,500,600,700,800,900,1000,1100,1200,1300,1400,1500,248044], 'teacher_forced_token': 248044}
        spec_path = output / 'source-spec.json'
        spec_digest = write_new(spec_path, spec)
        write_new(output / 'preparation.json', {'status': 'passed local input byte verification only; no model executed', 'spec_sha256': spec_digest,
                                              'template_sha256': hashlib.sha256(template_path.read_bytes()).hexdigest(), 'case': args.case,
                                              'checkpoint_modified': False, 'runner_still_rehashes_same_opened_descriptors': True})
        print(json.dumps({'spec': str(spec_path), 'context': 16 if args.case == 'short' else 32, 'model_executed': False}))
    except Exception as error:
        write_new(output / 'failure.json', {'status': 'failed local preparation; no model executed', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
