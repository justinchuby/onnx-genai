"""Apply protocol.json's frozen criteria; never filter favorable observations."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results', type=Path)
args = parser.parse_args()
protocol = json.loads((root / 'protocol.json').read_text())
data = json.loads(args.results.read_text())
assert data['status'] == 'complete', 'incomplete/invalid cohorts cannot support interpretation'
assert data['protocol_sha256'] == hashlib.sha256((root / 'protocol.json').read_bytes()).hexdigest()
assert data['runner_sha256'] == hashlib.sha256((root / 'run.py').read_bytes()).hexdigest()
assert data['lock_inode'] == 366497966
assert len(data['rows']) == len(protocol['order'])
for index, (row, expected) in enumerate(zip(data['rows'], protocol['order'])):
    assert row['index'] == index
    assert all(row[key] == value for key, value in expected.items())
    assert row['plugin_sha256'] == protocol['candidate_plugin_sha256' if row['arm'] == 'candidate' else 'baseline_plugin_sha256']
    assert len(row['samples_ns']) == 64 and len(row['warmups_ns']) == 16
    assert all(value > 0 for value in row['samples_ns'] + row['warmups_ns'])
summary = {}
for workload in ['fixed', 'mutable']:
    rows = [row for row in data['rows'] if row['workload'] == workload]
    arms = {}
    medians = {}
    for arm in ['baseline', 'null', 'candidate']:
        selected = [row for row in rows if row['arm'] == arm]
        assert len(selected) == 6
        medians[arm] = [statistics.median(row['samples_ns']) for row in selected]
        cold = [row['warmups_ns'][0] for row in selected]
        arms[arm] = {
            'process_medians_us': [v / 1000 for v in medians[arm]],
            'median_us': statistics.median(medians[arm]) / 1000,
            'range_us': [min(medians[arm]) / 1000, max(medians[arm]) / 1000],
            'first_call_median_us': statistics.median(cold) / 1000,
            'first_call_range_us': [min(cold) / 1000, max(cold) / 1000],
        }
    pooled = medians['baseline'] + medians['null']
    baseline = statistics.median(pooled)
    discrepancy = abs(statistics.median(medians['baseline']) / statistics.median(medians['null']) - 1)
    noise = (max(pooled) - min(pooled)) / baseline
    improvement = 1 - statistics.median(medians['candidate']) / baseline
    wins_every_block = all(
        statistics.median(next(row['samples_ns'] for row in rows if row['block'] == block and row['arm'] == 'candidate'))
        < min(statistics.median(row['samples_ns']) for row in rows if row['block'] == block and row['arm'] in ['baseline', 'null'])
        for block in range(6)
    )
    qualified = discrepancy <= 0.05 and improvement > max(0.05, noise, discrepancy) and wins_every_block
    summary[workload] = {
        'arms': arms,
        'pooled_baseline_median_us': baseline / 1000,
        'aa_discrepancy_fraction': discrepancy,
        'baseline_noise_fraction': noise,
        'candidate_improvement_fraction': improvement,
        'candidate_wins_every_block': wins_every_block,
        'improvement_qualified': qualified,
    }
print(json.dumps(summary, indent=2))
