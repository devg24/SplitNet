"""Build the dashboard's extension evidence from frozen CSVs; no inference."""
import csv
import json
from pathlib import Path
import shutil

from splitnet._paths import PROJECT_ROOT
ROOT = PROJECT_ROOT
POLICIES = {'fixed-49': 'Fixed 49', 'fixed-98': 'Fixed 98', 'fixed-147': 'Fixed 147',
            'fixed-196': 'Fixed 196', 'bandwidth-100ms': 'Bandwidth',
            'escalate-100ms-t0.835': 'Escalation'}


def rows(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def build():
    dest = ROOT / 'dashboard/assets'
    accuracy = []
    for r in rows('results/vit/accuracy_full/accuracy.csv'):
        if r['case'] == 'full_fp32':
            continue
        accuracy.append(dict(tokens=int(r['case']), tensor_bytes=int(r['tensor_bytes']),
                             accuracy=float(r['accuracy_pct']), correct=int(r['correct']),
                             samples=int(r['samples']), drop_pp=float(r['drop_vs_196_pts'] or 0),
                             upper_drop_pp=float(r['drop_ci95_high']) if r['drop_ci95_high'] else None))
    privacy = []
    training = json.loads((ROOT / 'results/vit/reconstruction/epochs_120/training.json').read_text())
    for epochs in (20, 60, 120):
        for r in rows(f'results/vit/reconstruction/epochs_{epochs}/metrics.csv'):
            if r['split'] == 'test' and r['attacker'] == 'decoder':
                privacy.append(dict(tokens=int(r['keep']), epochs=epochs, ssim=float(r['ssim']),
                                    psnr_db=float(r['psnr_db']), mse=float(r['mse']), samples=int(r['samples']),
                                    selected_epoch=training[r['keep']]['best_epoch'] if epochs == 120 else None))
    policy = []
    for r in rows('results/networking/adaptive/t4_replay/summary.csv'):
        policy.append(dict(trace=r['trace'], policy=r['policy'], label=POLICIES[r['policy']],
                           images=int(r['images']), accuracy=float(r['accuracy_pct']),
                           miss_pct=float(r['miss_pct']), time_miss_pct=float(r['time_miss_pct_secondary']),
                           mean_kb=float(r['mean_kb']), p50_ms=float(r['p50_ms']),
                           escalation_pct=float(r['escalation_pct']), budget_mix=r['budget_mix']))
    static = [r for r in rows('results/networking/static/t4_estimate/summary.csv') if r['profile'] == 'bandwidth_limited'
              and ((r['model'] == 'vgg' and r['case'] in ('raw', 'pool5-fp16', 'local'))
                   or (r['model'] == 'vit' and r['case'] in ('raw', '49', 'local')))]
    payload = dict(accuracy=accuracy, privacy=privacy, policy=policy, static=static,
                   mean_control_ssim=0.1344795525074005, mean_control_psnr_db=12.654873847961426)
    (ROOT / 'dashboard/extensions.json').write_text(json.dumps(payload, indent=2) + '\n')
    for source, name in [
        ('results/vit/accuracy_full/accuracy.csv', 'vit_accuracy.csv'),
        ('results/networking/adaptive/t4_replay/summary.csv', 'policy_t4.csv'),
        ('results/networking/static/t4_estimate/summary.csv', 'static_t4.csv'),
        ('results/vit/offline_policy/matched_bytes.csv', 'offline_matched_bytes.csv'),
        *[(f'results/vit/reconstruction/epochs_{e}/metrics.csv', f'vit_privacy_{e}.csv') for e in (20, 60, 120)],
        *[(f'report/figures/{n}.png', f'{n}.png') for n in ('vit_training', 'vit_reconstruction_examples', 'policy_tradeoff')],
    ]:
        shutil.copy2(ROOT / source, dest / name)
    shutil.copy2(ROOT / 'slides/presentation.pptx', ROOT / 'dashboard/presentation.pptx')


if __name__ == '__main__':
    build()
