"""Verify preserved evidence bytes and current runtime-source equivalence; run no tests."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_archive(path, expected):
    data = path.read_bytes()
    assert digest(data) == expected['sha256'] and len(data) == expected['bytes'], path
    members = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for item in archive:
            name = PurePosixPath(item.name)
            assert not name.is_absolute() and '..' not in name.parts
            assert item.isfile() and item.name not in members
            members[item.name] = archive.extractfile(item).read()
    return members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-source', action='store_true')
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    legacy = json.loads((directory / 'archive-manifest.json').read_bytes())
    original = read_archive(directory / legacy['archive'], legacy)
    assert original.keys() == legacy['members'].keys()
    for name, data in original.items():
        assert digest(data) == legacy['members'][name]['sha256']
        assert len(data) == legacy['members'][name]['bytes']
    index = json.loads((directory / 'final-materials-index.json').read_bytes())
    expected = {}
    for shard in index['member_indexes']:
        raw = (directory / shard['file']).read_bytes()
        assert digest(raw) == shard['sha256'] and len(raw) == shard['bytes']
        rows = json.loads(raw)
        assert len(rows) == shard['members'] and not expected.keys() & rows.keys()
        expected.update(rows)
    actual = {}
    for archive in index['archives']:
        rows = read_archive(directory / archive['file'], archive)
        assert len(rows) == archive['members'] and not actual.keys() & rows.keys()
        assert all(expected[name]['archive'] == archive['file'] for name in rows)
        actual.update(rows)
    assert len(actual) == index['total_members'] and actual.keys() == expected.keys()
    for name, data in actual.items():
        assert digest(data) == expected[name]['sha256'] and len(data) == expected[name]['bytes']
    # Preserve failed historical runs as failures. Only these fresh current-source
    # receipts carry the terminal-success requirement.
    stages = ['final-union-r81b', 'final-union-r81c', 'browser-r82', 'artifact-r83c', 'artifact-ft-r84']
    snapshots = []
    counts = dict(zip(stages, [32, 10, 8, 5, 20]))
    for stage in stages:
        prefix = 'temp/nxrt-contextual-regex-' + stage
        receipt = json.loads(actual[prefix + '-receipt.json'])
        assert receipt['status'] == 'passed' and receipt['returncode'] == 0
        assert len(receipt['steps']) == counts[stage]
        snapshot_data = actual[prefix + '-snapshot.json']
        assert digest(snapshot_data) == receipt['snapshot_sha256']
        snapshots.append(json.loads(snapshot_data))
        for step in receipt['steps']:
            assert step['returncode'] == 0
            log = 'temp/' + Path(step['log']).relative_to('/private/tmp').as_posix()
            assert digest(actual[log]) == step['log_sha256']
        for path, expected_hash in receipt.get('outputs', {}).items():
            name = 'temp/' + Path(path).relative_to('/private/tmp').as_posix()
            assert digest(actual[name]) == expected_hash
    assert all(snapshot['head'] == snapshots[0]['head'] and snapshot['source_inventory'] == snapshots[0]['source_inventory'] for snapshot in snapshots)
    combined = json.loads(actual['temp/nxrt-contextual-regex-artifact-r83-standard-combined-proof.json'])
    prefix_raw = actual['temp/nxrt-contextual-regex-artifact-r83b-receipt.json']
    completion_raw = actual['temp/nxrt-contextual-regex-artifact-r83c-receipt.json']
    assert digest(prefix_raw) == combined['prefix_receipt_sha256']
    assert digest(completion_raw) == combined['completion_receipt_sha256']
    prefix = json.loads(prefix_raw)
    completion = json.loads(completion_raw)
    assert combined['status'] == 'verified-standard37-plus4-fresh-crate-checks'
    assert combined['source_inventory'] == snapshots[0]['source_inventory']
    assert combined['standard_pipeline_steps'] == 37 and combined['fresh_crate_checks'] == 4
    assert prefix['status'] == 'failed' and len(prefix['steps']) == 37
    assert all(step['returncode'] == 0 for step in prefix['steps'][:-1])
    assert prefix['steps'][-1]['returncode'] == 1
    assert prefix['steps'][-1]['name'] == completion['steps'][0]['name'] == 'installed-cli-baseline-http'
    for step in prefix['steps']:
        name = 'temp/' + Path(step['log']).relative_to('/private/tmp').as_posix()
        assert digest(actual[name]) == step['log_sha256']
    assert combined['artifacts'] == prefix['artifacts_before_install'] == completion['artifacts_after_install']
    if args.check_source:
        root = directory.parents[2]
        sys.path.insert(0, str(root / '.github/scripts'))
        from maintained_lint import source_inventory
        current = source_inventory(root)
        recorded = snapshots[0]['source_inventory']
        evidence = 'docs/validation/2026-11-29-contextual-regex-foundation/'
        for name in current.keys() | recorded.keys():
            if not name.startswith(evidence):
                assert current.get(name) == recorded.get(name), name
        print('Current runtime/build/fixture source matches actual acceptance; validation metadata is a separate followup.')
    print(f'Verified {len(original)} legacy and {len(actual)} final preserved members; no tests executed.')


if __name__ == '__main__':
    main()
