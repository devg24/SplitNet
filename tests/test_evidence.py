"""Check that saved-source joins cannot imply measurements of noisy HTTP cases."""
import csv
import json
from pathlib import Path

import pytest

from splitnet.analysis.evidence import build_tables


ROOT = Path(__file__).resolve().parents[1]


def sources():
    with (ROOT / 'results/vgg/main/accuracy_sweep.csv').open() as stream:
        accuracy = list(csv.DictReader(stream))
    with (ROOT / 'results/vgg/main/reconstruction_metrics.csv').open() as stream:
        recon = list(csv.DictReader(stream))
    network = json.loads((ROOT / 'results/networking/http_baseline/baseline.json').read_text())
    run = json.loads((ROOT / 'results/vgg/main/run.json').read_text())
    return accuracy, recon, network, run


def test_saved_sources_join_without_claiming_noisy_latency():
    accuracy, recon, network, run = sources()
    master, latency = build_tables(accuracy, recon, network, run)
    assert len(master) == 40 and len(latency) == 45
    assert sum(r['requests'] for r in latency) == 4500
    for row in master:
        assert row['latency_measured_for_this_alpha'] == (float(row['alpha']) == 0)
        assert 'Clean alpha=0 reference only' in row['latency_scope']
        assert float(row['accuracy']) == int(row['correct']) / int(row['samples'])
        assert int(row['reconstruction_samples']) == 512
    assert all(r['alpha'] == 0 for r in latency)


def test_join_rejects_duplicate_or_mismatched_sources():
    accuracy, recon, network, run = sources()
    with pytest.raises(ValueError, match='distinct'):
        build_tables(accuracy[:-1] + [accuracy[0]], recon, network, run)
    network['checkpoint_sha256'] = 'different'
    with pytest.raises(ValueError, match='classifiers'):
        build_tables(accuracy, recon, network, run)
