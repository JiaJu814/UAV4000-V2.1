"""Independent accounting and artifact checks. Reads no sealed input."""
import gzip
import json
import hashlib
import os
from collections import Counter
from pathlib import Path

import numpy as np
from .e11 import OUT, DEV, CLUSTER, BASE, C, map_hashes, layout
from .e11_history import read
from .e11_identity import archived
from .e11_tables import groups


def main():
    for line in (OUT/'freeze.txt').read_text().splitlines()[2:]:
        sha,f = line.split()
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==sha
    for p in [*Path('v22_fog').glob('e11*.py'),Path('v22_fog/test_e11.py')]:
        compile(p.read_text(),str(p),'exec')
    print('PASS syntax and plan/config sha256')
    rows = read(OUT/'episodes.csv')
    expected = {(s,a,str(i)) for s in C['scenes'] for i in (CLUSTER if s=='cluster' else DEV)
                for a in C['arms']+(C['extra'] if s in ('dev','cluster') else [])}
    assert len(rows)==len(expected)==1400
    ids = {i:map_hashes(*archived(i)[:2]) for i in DEV}
    ids.update({i:map_hashes(*layout(i)[:2]) for i in CLUSTER})
    assert len(ids)==len(set(ids.values()))==100
    for f in ['maps_dev50','maps_cluster50','episodes','part_a_archive']:
        for r in read(OUT/(f+'.csv')):
            assert all(r[k]==v for k,v in ids[int(r['seed'])]._asdict().items())
    print('PASS dev50 / cluster50 / archived 200 / runs 1400 three hashes')
    index = {}
    for r in rows:
        key = r['scene'],r['arm'],r['seed']
        expected.remove(key)
        index[key] = r
        assert float(r['elapsed_s'])==int(r['steps'])*2.5
        assert int(r['W'])<=int(r['F'])<=int(r['D20'])
        assert int(r['D20_450'])==int(bool(r['t20']) and int(r['t20'])<=450)
        assert float(r['rx_s'])+float(r['query_busy_s'])<=float(r['elapsed_s'])+1e-8
        assert abs(sum(float(v) for k,v in r.items() if k.startswith('r_')
                       and k not in ('r_eval','r_train'))-float(r['r_train']))<1e-7
        assert abs(float(r['query_busy_s'])*BASE.query_w-float(r['query_energy_j']))<1e-8
        assert abs(float(r['rx_s'])*BASE.rx_w-float(r['rx_energy_j']))<1e-8
        assert int(r['D20'])==(int(r['found_nodes'])==20)
        assert int(r['F'])==(int(r['collected_nodes'])==20)
        for m in (5,10,15,20):
            assert bool(r[f't{m}']) == (int(r['found_nodes'])>=m)
            if r[f't{m}']:
                assert 0 <= int(r[f't{m}'])*2.5-float(r[f's{m}']) <= 2.5
    assert not expected
    for tag,v in groups(read(OUT/'windows.csv'),('scene','arm','seed')):
        r = index[tuple(tag.values())]
        for k,field in [('n','steps'),('new_points','found_nodes'),('new_cells','covered_cells'),
                        ('distance_m','distance_m')]:
            assert abs(sum(float(a[k]) for a in v)-float(r[field]))<1e-7
    print('PASS windows, discovery, rewards, flags, link')
    with gzip.open(OUT/'tracks.jsonl.gz','rt') as f:
        for line in f:
            t = json.loads(line)
            r = index.pop((t['scene'],t['arm'],str(t['seed'])))
            assert len(t['path'])==len(t['actions'])+1==int(r['steps'])+1
            assert map_hashes(t['xy'],t['seconds'])==ids[t['seed']]
            if t['arm']=='P0':
                path = t['path']
            if t['arm'].startswith('T'):
                assert path[:len(t['path'])]==t['path']
            if int(r['W']):
                assert np.linalg.norm(t['path'][-1]) <= 20 and float(r['energy_rem_j'])>=0
    assert not index
    print('PASS tracks, Q0..Q3 fixed paths, strict landings')
    for name,n in [('summary_a',8),('summary_b',22),('summary_c',12),('pairs_a',400),
                   ('pairs_b',1100),('pairs_c',600),('ask_counterfactual',800)]:
        assert len(read(OUT/(name+'.csv')))==n
    for f in OUT.glob('*.csv'):
        assert f.read_bytes().startswith(b'\xef\xbb\xbf')
        for r in read(f):
            assert all(v.lower() not in ('nan','inf','-inf') for v in r.values())
    print('PASS table counts, finite CSV, UTF-8 BOM')
    print('Final steps',sum(int(r['steps']) for r in rows),'additional steps',
          sum(int(r['steps']) for r in rows if r['scene']!='cluster' and r['seed'] in
              {x['seed'] for x in read(OUT/'maps_dev50.csv') if int(x['diff_n'])}))
    default = Path.home()/'Downloads/uav_dqn/outputs/V22/E01/logs'
    root = Path(os.getenv('E11_E01_LOG_DIR') or default).expanduser()
    log = root/'bilinear-42'
    files = [root/'status.json',log/'dev.json',log/'alerts.jsonl']
    if not all(p.is_file() for p in files):
        print('SKIP E01 logs')
        return
    status = json.loads((root/'status.json').read_text())['jobs']
    print('E01 states',Counter(x['status'] for x in status.values()))
    v = json.loads((log/'dev.json').read_text())[0]
    last = json.loads((log/'alerts.jsonl').read_text().splitlines()[-1])
    print('E01 dev',v['steps'],{k:v['metrics'][k] for k in
          ('n','wins','full_count','collection','discovery','coverage')})
    print('E01 pause',last['steps'],last['kind'],last['persistent_lanes'])
    for p in files:
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name)


if __name__=='__main__':
    main()
