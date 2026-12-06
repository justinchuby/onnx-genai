"""Repeat the authored tiny metadata/descriptor smoke test; no model dependencies.

Uses a NEW synthetic template, never edits the published real-source template.
No GGUF parsing, NumPy, Torch, original model payload or numerical inference.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, help='fresh persistent directory; default creates a fresh temporary directory and retains it')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = args.out_dir.resolve() if args.out_dir else Path(tempfile.mkdtemp(prefix='nxrt-helper-smoke-'))
    if args.out_dir:
        root.mkdir(parents=True, exist_ok=False)
    local, model = root / 'helper', root / 'readonly-model'
    local.mkdir()
    model.mkdir()
    (local / 'headers').mkdir()
    spec = json.loads((here / 'source-spec.template.json').read_text())
    spec.update(repository='authored-tiny-path-test', revision='no-model-execution')
    for item in spec['files']:
        data = ('synthetic independent descriptor ' + item['file']).encode()
        (model / item['file']).write_bytes(data)
        item.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), header_bytes=len(data), header_prefix_sha256=hashlib.sha256(data).hexdigest())
        header = local / 'headers' / (item['file'] + '.json')
        header.write_text('{"tensors":[]}\n')
        item.update(header_manifest='headers/' + header.name, header_manifest_sha256=hashlib.sha256(header.read_bytes()).hexdigest())
    inputs = {}
    for role, item in spec['source_inputs'].items():
        source = root / (role + '.txt')
        source.write_text('source-only tiny ' + role)
        item['sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        inputs[role] = str(source)
    (local / 'source-spec.template.json').write_text(json.dumps(spec))
    shutil.copy(here / 'prepare_reference_spec.py', local / 'prepare_reference_spec.py')
    (root / 'inputs.json').write_text(json.dumps(inputs))
    completed = subprocess.run([sys.executable, str(local / 'prepare_reference_spec.py'), '--model-dir', str(model), '--inputs-json', str(root / 'inputs.json'), '--out-dir', str(root / 'prepared')], capture_output=True, text=True)
    (root / 'helper.stdout').write_text(completed.stdout)
    (root / 'helper.stderr').write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError(f'tiny helper exited{completed.returncode}; inspect {root}/helper.stderr')
    actual = json.loads((root / 'prepared/source-spec.json').read_text())
    assert not (model / 'owner.json').exists(), 'helper must not write owner metadata into model directory'
    assert all(Path(item['header_manifest']).is_file() and Path(item['download_receipt']).is_file() for item in actual['files'])
    for item in actual['files']:
        assert Path(item['header_prefix_file']).read_bytes() == (model / item['file']).read_bytes()
    module_spec = importlib.util.spec_from_file_location('portable_pointer_only', here / 'full_reference.py')
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    (root / 'observe').mkdir()
    group = module.SourceGroup(actual, module.Deadline(30), {}, root / 'observe')
    try:
        group.open_and_verify()
        assert len(group.files) == 3
    finally:
        for source in group.files:
            source.close()
    Path(actual['owner_manifest']).write_text('{}')
    (root / 'tamper').mkdir()
    try:
        module.SourceGroup(actual, module.Deadline(30), {}, root / 'tamper').open_and_verify()
    except ValueError as error:
        assert 'ownership manifest changed' in str(error)
    else:
        raise AssertionError('tampered owner digest must refuse')
    for source in here.glob('*.py'):
        ast.parse(source.read_text())
    receipt = {'status': 'passed tiny source-path/metadata-pointer test only; no GGUFReader/NumPy/Torch/model/Cargo loaded', 'helper_exit': completed.returncode, 'members_same_opened_descriptor_hashed': 3, 'readonly_model_owner_not_created': True, 'header_and_localreceipt_pointers_resolve': True, 'exact_tiny_header_prefixes': True, 'tampered_owner_digest_refused': True, 'synthetic_test_template_distinct_from_published_real_source_pins': True}
    (root / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'receipt': str(root / 'receipt.json'), **receipt}))


if __name__ == '__main__':
    main()
