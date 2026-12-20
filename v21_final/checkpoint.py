"""Retain a deployable identity for a Q16 fit without overwriting its last checkpoint."""
from pathlib import Path
import json, hashlib, shutil

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def select(folder):
    c = json.loads((folder / 'config.json').read_text(encoding='utf8'))
    assert c['method'] == 'Q16'
    candidates = []
    for k in c['checks']:
        v = json.loads((folder / str(k) / 'rows.json').read_text(encoding='utf8'))
        assert sorted((x['m'] for x in v)) == list(range(3000, 3020))
        assert all((x['r'] == c['r'] and x['s'] == c['seed'] and (x['d'] == c['d']) and (x['k'] == k) and (x['limit'] == 600) for x in v))
        candidates.append((sum((x['succ'] for x in v)), sum((x['full'] for x in v)), k))
    win, full, k = max(candidates)
    p = folder / f'{k}.pt'
    return dict(method='Q16', d=c['d'], r=c['r'], s=c['seed'], budget=c['cfg']['steps'], lr=c['cfg']['q_lr'], maps=[3000, 3019], win=win, full=full, k=k, path=p.as_posix(), sha256=sha(p), curves=candidates)

def retain(folder, dest):
    x = select(folder)
    dest.mkdir(parents=True, exist_ok=True)
    dst = dest / 'best.pt'
    p = Path(x['path'])
    if not dst.exists():
        tmp = dst.with_suffix('.part')
        shutil.copyfile(p, tmp)
        assert sha(tmp) == x['sha256']
        tmp.rename(dst)
    assert sha(dst) == x['sha256']
    info = dest / 'selection.json'
    if not info.exists():
        info.write_text(json.dumps(x, indent=1), encoding='utf8')
    assert json.loads(info.read_text()) == json.loads(json.dumps(x))
    return x
