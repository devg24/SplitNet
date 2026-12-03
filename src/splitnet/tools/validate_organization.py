"""Check moved files, frozen evidence, imports, links, and testbed paths without inference."""
import ast
import csv
import hashlib
import importlib.util
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from splitnet._paths import PROJECT_ROOT


def migration_rows(root=PROJECT_ROOT):
    with (root / 'misc/organization/path_map.csv').open() as stream:
        return list(csv.DictReader(stream))


def resolve_previous_path(path, root=PROJECT_ROOT):
    """Resolve a frozen record's previous path without rewriting its provenance."""
    rows = migration_rows(root)
    exact = {row['previous_path']: row['current_path'] for row in rows}
    if path in exact:
        return root / exact[path]
    return root / path


def check_migration(root=PROJECT_ROOT):
    rows = migration_rows(root)
    protected = 0
    for row in rows:
        path = root / row['current_path']
        assert path.is_file(), f'Missing moved file: {row["previous_path"]} -> {path}'
        if row['preserve_bytes'] == 'true':
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual == row['previous_sha256'], f'Frozen evidence changed: {path}'
            protected += 1
    return len(rows), protected


def local_target(value):
    value = value.strip().strip('<>')
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or not parsed.path:
        return None
    return unquote(parsed.path)


class HTMLLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ('href', 'src') and value:
                self.paths.append(value)


def check_links(root=PROJECT_ROOT):
    broken, count = [], 0
    # Frozen experiment records and historical local alternatives are not current documentation.
    docs = [root/'README.md']
    for folder in ['src', 'misc', 'report', 'slides', 'dashboard', 'results']:
        docs += [p for p in (root/folder).rglob('*.md')
                 if '__pycache__' not in p.parts and 'audience_review' not in p.parts]
    docs = list(dict.fromkeys(docs))
    for path in docs:
        if path == root/'misc/methodology/network_preregistration.md':
            continue
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', path.read_text()):
            raw = local_target(target)
            if raw:
                count += 1
                resolved = (path.parent/raw).resolve()
                if not resolved.exists():
                    broken.append(f'{path.relative_to(root)}: {target}')
    for path in (root/'dashboard').glob('*.html'):
        parser = HTMLLinks(); parser.feed(path.read_text())
        for target in parser.paths:
            raw = local_target(target)
            if raw:
                count += 1
                if not (path.parent/raw).exists():
                    broken.append(f'{path.relative_to(root)}: {target}')
    assert not broken, 'Broken local links:\n' + '\n'.join(broken)
    return count


def check_imports(root=PROJECT_ROOT):
    count = 0
    for path in (root/'src/splitnet').rglob('*.py'):
        source = path.read_text()
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('splitnet'):
                names.append(node.module)
            elif isinstance(node, ast.Import):
                names.extend(x.name for x in node.names if x.name.startswith('splitnet'))
            for name in names:
                assert importlib.util.find_spec(name), f'Unresolved import {name} in {path}'
                count += 1
    return count


def check_notebooks(root=PROJECT_ROOT):
    count = 0
    for path in (root/'src/notebooks').glob('*.ipynb'):
        book = json.loads(path.read_text())
        for cell in book['cells']:
            if cell.get('cell_type') != 'code':
                continue
            code = ''.join(cell['source'])
            # Colab shell/magic lines are not Python; other cells must parse.
            code = '\n'.join(line for line in code.splitlines()
                             if not line.lstrip().startswith(('%', '!')))
            tree = ast.parse(code, filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                names = [x.id for x in node.targets if isinstance(x, ast.Name)]
                if 'SOURCES' in names or 'EXPERIMENT_SOURCE' in names:
                    sources = ast.literal_eval(node.value)
                    if isinstance(sources, str):
                        sources = {'vit_extension.py': sources}
                    for name, source in sources.items():
                        ast.parse(source, filename=f'{path.name}:{name}')
                        local = root/'src/notebooks'/name
                        assert local.is_file(), f'Missing notebook support script {name}'
                        assert source == local.read_text(), f'Notebook embeds stale support source: {path.name}:{name}'
        count += 1
    return count


def check_compose(root=PROJECT_ROOT):
    compose = root/'src/splitnet/networking/testbed/docker-compose.yml'
    binds = re.findall(r'^\s*- ([^\s]+):/repo\s*$', compose.read_text(), re.M)
    assert len(binds) == 2
    for bind in binds:
        assert (compose.parent/bind).resolve() == root.resolve(), f'Wrong Docker root: {bind}'
    assert (compose.parent/'Dockerfile').is_file()
    return len(binds)


def main():
    files, protected = check_migration()
    links = check_links()
    imports = check_imports()
    notebooks = check_notebooks()
    mounts = check_compose()
    print(f'Validated {files} migration entries, {protected} unchanged evidence files, '
          f'{links} local links, {imports} internal imports, {notebooks} notebooks, and {mounts} Docker mounts.')


if __name__ == '__main__':
    main()
