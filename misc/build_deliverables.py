"""Rebuild static dashboard data/assets and LaTeX tables from saved results.

Run from any directory: python misc/build_deliverables.py
No model, dataset or third-party Python packages are required.
"""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from build_dashboard_extensions import build as build_extensions

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    accuracy = rows('results/week4/accuracy_sweep.csv')
    recon = rows('results/week4/reconstruction_metrics.csv')
    network = json.loads((ROOT / 'results/week2_baseline.json').read_text())
    control = json.loads((ROOT / 'results/week4/control_correction.json').read_text())
    run = json.loads((ROOT / 'results/week4/run.json').read_text())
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
    for path in (ROOT / 'results/week4/figures').glob('*.png'):
        for dest in ['dashboard/assets', 'report/figures', 'slides/figures']:
            shutil.copy2(path, ROOT / dest / path.name)
    for path in (ROOT / 'results/week3').glob('pool*_examples.png'):
        shutil.copy2(path, ROOT / 'dashboard/assets' / ('pilot_' + path.name))
    for name in ['accuracy_sweep.csv','reconstruction_metrics.csv','combined_results.csv','latency_summary.csv','control_correction.json','evidence_audit.json']:
        shutil.copy2(ROOT / 'results/week4' / name, ROOT / 'dashboard/assets' / name)
    # Full 40-condition accuracy table, expressed as percentages without inferred error bars.
    lines = [r'\begin{tabular}{llrrrr}', r'\toprule',
             r'Split & Precision & $\alpha=0$ & $0.05$ & $0.20$ & $0.50$ \\', r'\midrule']
    for i in range(1, 6):
        for pr in ['fp32', 'fp16']:
            selected = sorted([r for r in cases if r['pool']==f'pool{i}' and r['precision']==pr], key=lambda x:x['alpha'])
            lines.append(f'Pool {i} & {pr.upper()} & '+ ' & '.join(f"{r['accuracy']:.2f}" for r in selected)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (ROOT / 'report/tables/accuracy.tex').write_text('\n'.join(lines)+'\n')
    lines = [r'\begin{tabular}{lrrrr}',r'\toprule',r'Split & Clean SSIM & Noisy SSIM & Clean PSNR & Noisy PSNR \\',r'\midrule']
    for i in range(1, 6):
        c = lookup[f'pool{i}','fp16',0.0]; n = lookup[f'pool{i}','fp16',0.5]
        lines.append(f"Pool {i} & {float(c['ssim']):.3f} & {float(n['ssim']):.3f} & {float(c['psnr_db']):.2f} & {float(n['psnr_db']):.2f}" + r' \\')
    m=control['corrected_metrics']
    lines.append(f"TRAIN mean & \\multicolumn{{2}}{{c}}{{{m['ssim']:.3f}}} & \\multicolumn{{2}}{{c}}{{{m['psnr_db']:.2f}}}"+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (ROOT / 'report/tables/reconstruction.tex').write_text('\n'.join(lines)+'\n')
    for source, dest in [('report/report.pdf','dashboard/report.pdf'),('slides/final-presentation.pdf','dashboard/presentation.pdf')]:
        if (ROOT / source).exists(): shutil.copy2(ROOT / source, ROOT / dest)
    # Source archives are self-contained and open directly in Overleaf.
    for folder, output in [('report','dashboard/report-source.zip'),('slides','dashboard/presentation-source.zip')]:
        with zipfile.ZipFile(ROOT / output,'w',zipfile.ZIP_DEFLATED) as archive:
            for path in sorted((ROOT / folder).rglob('*')):
                if path.is_file() and path.suffix in ['.tex','.bib','.png','.sty','.cls']:
                    archive.write(path,path.relative_to(ROOT / folder))
    build_extensions()
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ROOT/'dashboard').rglob('*')) if p.is_file() and p.name!='build-manifest.json'}
    (ROOT/'dashboard/build-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Built dashboard for {len(cases)} conditions and self-contained paper tables/assets.')


if __name__ == '__main__': main()
