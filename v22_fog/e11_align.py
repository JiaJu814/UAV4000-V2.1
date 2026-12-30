"""Only replay native dev rows that fail exact archived demand identity."""
from datetime import datetime
import gzip
import json
import shutil
import time

import numpy as np
from .e11 import C, DEV, OUT, episode, map_hashes, save
from .e11_history import read
from .e11_identity import archived


def main():
    start = time.monotonic()
    print(datetime.now().astimezone(), 'identity correction, CPU, zero updates',flush=True)
    ids, changed = [], set()
    for seed in DEV:
        xy, seconds, native = archived(seed)
        if np.any(native != seconds):
            changed.add(seed)
        ids.append(dict(seed=seed,**map_hashes(xy,seconds)._asdict(),
                        native_demands=map_hashes(xy,native).demands,
                        diff_n=int((native!=seconds).sum()),max_s=abs(seconds-native).max()))
    save('maps_dev50.csv',ids)
    old = OUT/'results'/'native'
    old.mkdir(parents=True, exist_ok=True)
    for file in ['tracks.jsonl.gz','episodes.csv','windows.csv','reward_modes.csv']:
        if not (old/file).exists():
            shutil.copyfile(OUT/file,old/file)
    tables = ['episodes.csv','windows.csv','reward_modes.csv']
    before = {f:read(old/f) for f in tables}
    def adjust(r):
        return r['scene']!='cluster' and int(r['seed']) in changed
    after = {f:[r for r in rows if not adjust(r)] for f,rows in before.items()}
    check = []
    with gzip.open(old/'tracks.jsonl.gz','rt') as src, gzip.open(OUT/'aligned.jsonl.gz','wt') as out:
        for a,line in zip(before[tables[0]],src,strict=True):
            if not adjust(a):
                out.write(line)
                continue
            scene,seed,arm = a['scene'],int(a['seed']),a['arm']
            r,w,b,t = episode(scene,seed,arm,tape if arm.startswith('T') else None,exact=True)
            if arm=='P0':
                tape,base = t['actions'],r
            if arm=='T0':
                assert all(r[k]==v for k,v in base.items() if k!='arm')
            old_trace = json.loads(line)
            check.append(dict(scene=scene,seed=seed,arm=arm,
                              path_changed=int(old_trace['path']!=t['path']),
                              delta_W=r['W']-int(a['W']),delta_F=r['F']-int(a['F']),
                              delta_found=r['found_nodes']-int(a['found_nodes']),
                              delta_J=r['total_energy_j']-float(a['total_energy_j'])))
            after[tables[0]].append(r)
            after[tables[1]].extend(w)
            after[tables[2]].extend(b)
            out.write(json.dumps(t,allow_nan=False,separators=(',',':'))+'\n')
            if len(check)%100==0:
                print(len(check),'corrected',flush=True)
    assert len(check)==len(changed)*17 and len(after[tables[0]])==1400
    for file,rows in after.items():
        save(file,rows)
    (OUT/'aligned.jsonl.gz').replace(OUT/'tracks.jsonl.gz')
    if check:
        save('identity_delta.csv',check)
    print(datetime.now().astimezone(), 'PASS corrections',len(check),'paths changed',
          sum(r['path_changed'] for r in check),'elapsed_s',round(time.monotonic()-start,3))


if __name__ == '__main__':
    main()
