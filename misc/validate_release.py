"""Validate published assets, data fidelity, and source archives without model weights."""
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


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
    with (ROOT/'results/week4/accuracy_sweep.csv').open() as f: accuracy=list(csv.DictReader(f))
    with (ROOT/'results/week4/reconstruction_metrics.csv').open() as f: recon=list(csv.DictReader(f))
    assert len(data['cases'])==40
    for r in data['cases']:
        a=next(x for x in accuracy if x['pool']==r['pool'] and x['precision']==r['precision'] and float(x['alpha'])==r['alpha'])
        b=next(x for x in recon if x['pool']==r['pool'] and x['precision']==r['precision'] and float(x['alpha'])==r['alpha'])
        assert abs(r['accuracy']-100*float(a['accuracy']))<1e-10
        assert r['ssim']==float(b['ssim'])
    assert data['control']['ssim']==float(next(r for r in recon if r['decoder']=='mean')['ssim'])
    for name in ('report-source.zip','presentation-source.zip'):
        with zipfile.ZipFile(ROOT/'dashboard'/name) as z:
            assert 'main.tex' in z.namelist()
            assert not z.testzip()
            assert all(not p.startswith('/') and '..' not in Path(p).parts for p in z.namelist())
    for original, published in [('report/report.pdf','dashboard/report.pdf'),('slides/final-presentation.pdf','dashboard/presentation.pdf')]:
        assert (ROOT/original).read_bytes().startswith(b'%PDF')
        assert (ROOT/original).read_bytes()==(ROOT/published).read_bytes()
    print(f'Validated {len(page.paths)} local asset references, all 40 displayed results, corrected control, PDFs, and source archives.')


if __name__=='__main__': main()
