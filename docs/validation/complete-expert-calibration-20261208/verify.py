"""Verify complete-set calibration qualification and explicit rejection evidence."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
receipt = json.loads((root / 'receipt.json').read_text())
assert receipt['compiler_artifact']['fresh'] is False
assert hashlib.sha256((root / 'expert_cost_calibration.rs').read_bytes()).hexdigest() == receipt['benchmark_source_sha256']
assert len(receipt['runs']) == 16
positive = negative = total_runs = total_groups = 0
for item in receipt['runs']:
    label = item['label']
    if item['expected_rejection']:
        negative += 1
        assert item['returncode'] != 0
        assert item['expected_rejection'] in (root / (label + '.stderr')).read_text()
        assert not (root / (label + '.json')).exists()
        continue
    positive += 1
    assert item['returncode'] == 0
    value = json.loads((root / (label + '.json')).read_text())
    assert value['eligible_experts'] == item['eligible']
    assert 'eligible_expert' not in value
    assert not value['samples'] and not value['transition_samples']
    mlx = value['arm'] == 'mlx'
    for run in value['qualification_runs']:
        rows = 0
        for decision in run['group_decisions']:
            assert decision['target'] == (mlx and decision['expert'] in item['eligible'])
            if decision['expert'] in item['eligible']:
                rows += decision['rows']
        assert rows == run['eligible_rows']
        total_runs += 1
        total_groups += len(run['group_decisions'])
    assert json.loads((root / (label + '.trace.json')).read_text())
    assert json.loads((root / (label + '.native.trace.json')).read_text())
assert positive == 10 and negative == 6
assert total_runs == 192 and total_groups == 556
print('Verified 10 positive / 6 rejection cases, 192 runs / 556 groups')
