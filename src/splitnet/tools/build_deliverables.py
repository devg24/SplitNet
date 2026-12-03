"""Rebuild static dashboard data/assets and LaTeX tables from saved results.

Run from any directory: python -m splitnet.tools.build_deliverables
No model, dataset or third-party Python packages are required.
"""
import csv
import re
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from splitnet.tools.build_dashboard_extensions import build as build_extensions

from splitnet._paths import PROJECT_ROOT
ROOT = PROJECT_ROOT


def rows(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    accuracy = rows('results/vgg/main/accuracy_sweep.csv')
    recon = rows('results/vgg/main/reconstruction_metrics.csv')
    network = json.loads((ROOT / 'results/networking/http_baseline/baseline.json').read_text())
    control = json.loads((ROOT / 'results/vgg/main/control_correction.json').read_text())
    run = json.loads((ROOT / 'results/vgg/main/run.json').read_text())
    lookup = {(r['pool'], r['precision'], float(r['alpha'])): r for r in recon if r['decoder'] != 'mean'}
    cases = []
    for r in accuracy:
        key = (r['pool'], r['precision'], float(r['alpha']))
        rr = lookup[key]
        payload = network['benchmark']['cases']['unshaped'][f"{r['pool']}_{r['precision']}"]
        cases.append(dict(pool=r['pool'], precision=r['precision'], alpha=float(r['alpha']),
                          accuracy=100*float(r['accuracy']), drop_pp=float(r['drop_pp']),
                          correct=int(r['correct']), samples=int(r['samples']),
                          ssim=float(rr['ssim']), psnr_db=float(rr['psnr_db']),
                          decoder=rr['decoder'], reconstruction_samples=int(rr['samples']),
                          tensor_bytes=payload['request_tensor_bytes'],
                          clean_request_body_bytes=payload['request_body_bytes']))
    data = dict(cases=cases, control=control['corrected_metrics'],
                clean_accuracy=100*run['clean_accuracy'], seed=run['seed'],
                network=network['benchmark'], checkpoint_sha256=run['checkpoint_sha256'])
    (ROOT / 'dashboard/data.json').write_text(json.dumps(data, indent=2)+'\n')
    for path in (ROOT / 'results/vgg/main/figures').glob('*.png'):
        for dest in ['dashboard/assets', 'report/figures', 'slides/source/figures']:
            shutil.copy2(path, ROOT / dest / path.name)
    for path in (ROOT / 'results/vgg/pilot').glob('pool*_examples.png'):
        shutil.copy2(path, ROOT / 'dashboard/assets' / ('pilot_' + path.name))
    for name in ['accuracy_sweep.csv','reconstruction_metrics.csv','combined_results.csv','latency_summary.csv','control_correction.json','evidence_audit.json']:
        shutil.copy2(ROOT / 'results/vgg/main' / name, ROOT / 'dashboard/assets' / name)
    # Full 40-condition accuracy table, expressed as percentages without inferred error bars.
    lines = [r'\begin{tabular}{llrrrr}', r'\toprule',
             r'Split & Precision & $\alpha=0$ & $0.05$ & $0.20$ & $0.50$ \\', r'\midrule']
    for i in range(1, 6):
        for pr in ['fp32', 'fp16']:
            selected = sorted([r for r in cases if r['pool']==f'pool{i}' and r['precision']==pr], key=lambda x:x['alpha'])
            lines.append(f'Pool {i} & {pr.upper()} & '+ ' & '.join(f"{r['accuracy']:.2f}" for r in selected)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (ROOT / 'report/tables/accuracy.tex').write_text('\n'.join(lines)+'\n')
    # Reconstruction: original 8-epoch attacker, 120-epoch follow-up, controls and re-identification.
    attack = {(r['pool'], r['decoder'], int(r['max_epochs'])): r for r in rows('results/vgg/attacker_duration/metrics.csv')}
    reid = {r['setting']: float(r['rank1_pct']) for r in rows('results/comparison/reidentification/reid.csv')}
    controls = {r['control']: r for r in rows('results/vgg/controls/controls.csv')}
    lines = [r'\begin{tabular}{lrrrrr}', r'\toprule',
             r'Split & \multicolumn{2}{c}{Clean SSIM} & Noisy SSIM & PSNR & Re-ID \\',
             r' & 8 ep & 120 ep & 120 ep & 120 ep & (\%) \\', r'\midrule']
    for i in range(1, 6):
        pool = f'pool{i}'
        c8 = lookup[pool, 'fp16', 0.0]
        c120, n120 = attack[pool, 'clean', 120], attack[pool, 'noise_aware', 120]
        lines.append(f"Pool {i} & {float(c8['ssim']):.3f} & {float(c120['ssim']):.3f} & {float(n120['ssim']):.3f} & "
                     f"{float(c120['psnr_db']):.2f} & {reid[pool + '_clean']:.1f}" + r' \\')
    lines.append(r'\midrule')
    for label, key in (('Global TRAIN mean', 'global_train_mean'), ('Class TRAIN mean', 'class_mean_vgg_predicted')):
        m = controls[key]
        lines.append(f"{label} & \\multicolumn{{3}}{{c}}{{{float(m['ssim']):.3f}}} & {float(m['psnr_db']):.2f} & --" + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (ROOT / 'report/tables/reconstruction.tex').write_text('\n'.join(lines)+'\n')
    # Noise ceiling: largest alpha within the two-point budget on all three noise seeds.
    noise = rows('results/vgg/noise_sweep/accuracy.csv') + rows('results/vgg/noise_sweep/accuracy_fine.csv')
    frontier = {(r['pool'], float(r['alpha'])): r for r in rows('results/vgg/noise_sweep/reconstruction.csv')
                if int(r['max_epochs']) == 120}
    lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
             r'Split & Max $\alpha$ & Worst acc. (\%) & Clean SSIM & Noisy SSIM \\', r'\midrule']
    for i in range(1, 6):
        pool = f'pool{i}'
        by_alpha = {}
        for r in noise:
            if r['pool'] == pool:
                by_alpha.setdefault(float(r['alpha']), []).append(float(r['accuracy_pct']))
        ok = [a for a, v in by_alpha.items() if len(v) == 3 and min(v) >= 90.39]
        best = max(ok)
        clean = float(attack[pool, 'clean', 120]['ssim'])
        if best == 0.5:
            noisy = f"{float(attack[pool, 'noise_aware', 120]['ssim']):.3f}"
        elif (pool, best) in frontier:
            noisy = f"{float(frontier[pool, best]['ssim']):.3f}"
        else:
            noisy = '--'
        shown = f'$\\geq${best:.1f}' if best == max(by_alpha) else f'{best:.1f}'
        lines.append(f"Pool {i} & {shown} & {min(by_alpha[best]):.2f} & {clean:.3f} & {noisy}" + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (ROOT / 'report/tables/noise_frontier.tex').write_text('\n'.join(lines)+'\n')
    for source, dest in [('report/report.pdf','dashboard/report.pdf'),('slides/presentation.pdf','dashboard/presentation.pdf')]:
        if (ROOT / source).exists(): shutil.copy2(ROOT / source, ROOT / dest)
    # Source archives are self-contained and open directly in Overleaf.
    for folder, output in [('report','dashboard/report-source.zip'),('slides/source','dashboard/presentation-source.zip')]:
        with zipfile.ZipFile(ROOT / output,'w',zipfile.ZIP_DEFLATED) as archive:
            for path in sorted((ROOT / folder).rglob('*')):
                if path.is_file() and path.suffix in ['.tex','.bib','.png','.sty','.cls']:
                    archive.write(path,path.relative_to(ROOT / folder))
    build_extensions()
    setup = ROOT / "misc/guides/setup.md"
    def setup_link(match):
        label, target = match.group(1), match.group(2)
        if target.startswith(("https:", "http:", "#", "mailto:")):
            return match.group(0)
        path = (setup.parent / target).resolve().relative_to(ROOT)
        return f"{label} (checkout file: `{path.as_posix()}`)"
    guide = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", setup_link, setup.read_text())
    (ROOT / "dashboard/setup_guide.md").write_text(guide)
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ROOT/'dashboard').rglob('*')) if p.is_file() and p.name!='build-manifest.json'}
    (ROOT/'dashboard/build-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Built dashboard for {len(cases)} conditions and self-contained paper tables/assets.')


if __name__ == '__main__': main()
