"""Assemble traceable tables from saved experiments; never invent noisy HTTP timings.

Run: python -m splitnet.analysis.evidence
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_tables(accuracy, reconstruction, network, run):
    """Join on pool/precision/alpha; HTTP observations exist only at alpha=0."""
    recon = {(r['pool'], r['precision'], float(r['alpha'])): r
             for r in reconstruction if r['decoder'] != 'mean'}
    keys = [(r['pool'], r['precision'], float(r['alpha'])) for r in accuracy]
    expected = {(f'pool{i}', p, float(a)) for i in range(1, 6)
                for p in ('fp32', 'fp16') for a in run['selected_alphas']}
    if (len(recon) != 40 or len(accuracy) != 40 or len(set(keys)) != 40
            or set(keys) != expected or set(recon) != expected):
        raise ValueError('Expected 40 distinct accuracy and reconstruction conditions')
    if network['checkpoint_sha256'] != run['checkpoint_sha256']:
        raise ValueError('Cannot combine measurements from different classifiers')
    profiles = [p['name'] for p in network['benchmark']['profiles']]
    master = []
    for r in accuracy:
        key = (r['pool'], r['precision'], float(r['alpha']))
        rr = recon[key]
        result = dict(r)
        result.update({
            'accuracy_source': 'results/vgg/main/accuracy_sweep.csv',
            'reconstruction_source': 'results/vgg/main/reconstruction_metrics.csv',
            'evaluation_seed': run['seed'], 'accuracy_device': run['device'],
            'decoder': rr['decoder'], 'reconstruction_samples': rr['samples'],
            'reconstruction_ssim': rr['ssim'], 'reconstruction_psnr_db': rr['psnr_db'],
            'reconstruction_mse': rr['mse'],
            'checkpoint_sha256': run['checkpoint_sha256'],
            'latency_source': 'results/networking/http_baseline/baseline.json',
            'latency_environment': 'Laptop CPU; loopback/application delay emulation',
            'latency_measured_for_this_alpha': float(r['alpha']) == 0,
            'latency_scope': 'Clean alpha=0 reference only; positive-noise latency not measured',
        })
        for profile in profiles:
            case = network['benchmark']['cases'][profile][f"{r['pool']}_{r['precision']}"]
            result[f'clean_reference_{profile}_p50_ms'] = case['end_to_end_ms']['p50']
            result[f'clean_reference_{profile}_p95_ms'] = case['end_to_end_ms']['p95']
        clean = network['benchmark']['cases']['unshaped'][f"{r['pool']}_{r['precision']}"]
        result.update({
            'tensor_bytes_per_image': clean['request_tensor_bytes'],
            'clean_http_request_body_bytes': clean['request_body_bytes'],
            'clean_http_response_body_bytes': clean['response_body_bytes'],
            'bytes_scope': 'Tensor/body bytes; HTTP headers and lower-layer framing excluded',
        })
        master.append(result)
    latency = []
    for profile, cases in network['benchmark']['cases'].items():
        for case, value in cases.items():
            latency.append({
                'profile': profile, 'case': case, 'alpha': 0,
                'requests': value['requests'], 'p50_ms': value['end_to_end_ms']['p50'],
                'p95_ms': value['end_to_end_ms']['p95'],
                'request_tensor_bytes': value.get('request_tensor_bytes', 0),
                'request_body_bytes': value.get('request_body_bytes', 0),
                'source': 'results/networking/http_baseline/baseline.json',
            })
    return master, latency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('results/vgg/main'))
    parser.add_argument('--http-results', type=Path, default=Path('results/networking/http_baseline/baseline.json'))
    args = parser.parse_args()
    root = args.results_dir
    accuracy = read_csv(root / 'accuracy_sweep.csv')
    reconstruction = read_csv(root / 'reconstruction_metrics.csv')
    network = json.loads(args.http_results.read_text())
    run = json.loads((root / 'run.json').read_text())
    master, latency = build_tables(accuracy, reconstruction, network, run)
    write_csv(root / 'combined_results.csv', master)
    write_csv(root / 'latency_summary.csv', latency)
    sources = [root / 'accuracy_sweep.csv', root / 'reconstruction_metrics.csv',
               root / 'run.json', args.http_results, args.http_results.with_name('requests.csv')]
    audit = {
        'sources_sha256': {str(p): digest(p) for p in sources},
        'accuracy_configurations': len(master), 'accuracy_samples_per_configuration': run['accuracy_samples'],
        'reconstruction_configurations': len(reconstruction) - 5,
        'reconstruction_samples_per_configuration': run['reconstruction_samples'],
        'final_evaluation_seeds_found': [run['seed']],
        'repeated_seed_confirmation': False,
        'http_cases': len(latency), 'http_and_local_observations': sum(r['requests'] for r in latency),
        'positive_noise_http_latency_measured': False,
        'test_reconstruction_grids_present': [str(p) for p in root.glob('pool*_examples.png')],
        'team_review_verified': False,
        'control_correction': 'control_correction.json' if (root / 'control_correction.json').exists() else None,
    }
    (root / 'evidence_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'Saved {len(master)} combined conditions, {len(latency)} latency cases, and evidence audit.')


if __name__ == '__main__':
    main()
