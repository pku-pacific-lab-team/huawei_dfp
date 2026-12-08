"""Identify validation inputs and protect atomic sweep checkpoints."""
import ast
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


@lru_cache(None)
def generator_hashes(kind):
    names = ['decode_provenance', 'verify_decode_bandwidth']
    if kind in ('compute', 'coverage'):
        names.append('verify_decode_compute')
    if kind == 'coverage':
        names.append('verify_decode_coverage')
    result = {}
    for name in names:
        path = Path(__file__).with_name(name + '.py')
        tree = ast.parse(path.read_text(encoding='utf8'))
        if name == 'verify_decode_coverage':
            tree.body = [node for node in tree.body if getattr(node, 'name', '') not in
                         ('render_comparison', 'write_baseline_charts')]
        result[path.name] = sha256(ast.dump(tree).encode()).hexdigest()
    return result


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        name.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def seal(row, inputs):
    raw = json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(row=row, inputs=inputs, row_sha256=sha256(raw).hexdigest())


def cached_row(path, inputs):
    try:
        record = json.loads(path.read_bytes())
        row = record['row']
        if isinstance(row, dict) and record == seal(row, inputs):
            return row
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        pass
    return None


def require_row(path, inputs):
    row = cached_row(path, inputs)
    if row is None:
        raise ValueError(f'Missing, stale or damaged checkpoint: {path}')
    return row
