"""Validate published assets, data fidelity, and source archives without model weights."""
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import zipfile

from splitnet._paths import PROJECT_ROOT
ROOT = PROJECT_ROOT


class Links(HTMLParser):
    def __init__(self): super().__init__(); self.paths=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        for k in ('src','href'):
            value=a.get(k,'')
            if value and not value.startswith(('http:','https:','#','data:')): self.paths.append(value)


def main():
    page=Links();page.feed((ROOT/'dashboard/index.html').read_text())
    for name in page.paths:
        assert (ROOT/'dashboard'/name).is_file(),f'Missing dashboard asset: {name}'
    data=json.loads((ROOT/'dashboard/data.json').read_text())
    with (ROOT/'results/vgg/main/accuracy_sweep.csv').open() as f: accuracy=list(csv.DictReader(f))
    with (ROOT/'results/vgg/main/reconstruction_metrics.csv').open() as f: recon=list(csv.DictReader(f))
    assert len(data['cases'])==40
    for r in data['cases']:
        a=next(x for x in accuracy if x['pool']==r['pool'] and x['precision']==r['precision'] and float(x['alpha'])==r['alpha'])
        b=next(x for x in recon if x['pool']==r['pool'] and x['precision']==r['precision'] and float(x['alpha'])==r['alpha'])
        assert abs(r['accuracy']-100*float(a['accuracy']))<1e-10
        assert r['ssim']==float(b['ssim'])
    assert data['control']['ssim']==float(next(r for r in recon if r['decoder']=='mean')['ssim'])
    extension=json.loads((ROOT/'dashboard/extensions.json').read_text())
    source_accuracy={r['case']:r for r in csv.DictReader((ROOT/'results/vit/accuracy_full/accuracy.csv').open())}
    assert {r['tokens'] for r in extension['accuracy']}=={196,147,98,49}
    for r in extension['accuracy']:
        original=source_accuracy[str(r['tokens'])]
        assert r['accuracy']==float(original['accuracy_pct'])
        assert r['tensor_bytes']==int(original['tensor_bytes'])
        assert r['samples']==10000 and r['correct']==int(original['correct'])
    assert len(extension['privacy'])==9
    for r in extension['privacy']:
        originals=list(csv.DictReader((ROOT/f"results/vit/reconstruction/epochs_{r['epochs']}/metrics.csv").open()))
        original=next(x for x in originals if x['split']=='test' and x['keep']==str(r['tokens']) and x['attacker']=='decoder')
        assert r['ssim']==float(original['ssim']) and r['psnr_db']==float(original['psnr_db'])
        assert r['samples']==512 and r['tokens']!=49
    policy=list(csv.DictReader((ROOT/'results/networking/adaptive/t4_replay/summary.csv').open()))
    assert len(extension['policy'])==len(policy)==12
    for r in extension['policy']:
        original=next(x for x in policy if x['trace']==r['trace'] and x['policy']==r['policy'])
        for field in ['accuracy','miss_pct','mean_kb','p50_ms']:
            assert r[field]==float(original['accuracy_pct' if field=='accuracy' else field])
        assert r['time_miss_pct']==float(original['time_miss_pct_secondary'])
        assert r['images']==int(original['images'])
    assert (ROOT/'slides/presentation.pptx').read_bytes()==(ROOT/'dashboard/presentation.pptx').read_bytes()
    manifest=json.loads((ROOT/'dashboard/build-manifest.json').read_text())
    import hashlib
    for name,digest in manifest.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
    for name in ('report-source.zip','presentation-source.zip'):
        with zipfile.ZipFile(ROOT/'dashboard'/name) as z:
            assert 'main.tex' in z.namelist()
            assert not z.testzip()
            assert all(not p.startswith('/') and '..' not in Path(p).parts for p in z.namelist())
    for original, published in [('report/report.pdf','dashboard/report.pdf'),('slides/presentation.pdf','dashboard/presentation.pdf')]:
        assert (ROOT/original).read_bytes().startswith(b'%PDF')
        assert (ROOT/original).read_bytes()==(ROOT/published).read_bytes()
    print(f'Validated {len(page.paths)} local asset references, all 40 displayed results, corrected control, 4 ViT budgets, 9 privacy conditions, 12 policy cases, PDFs, PowerPoint, manifest hashes, and source archives.')


if __name__=='__main__': main()
