"""Map-paired, equal-map summaries. T arms are fixed-path, Q arms closed-loop."""
from collections import defaultdict, Counter
from statistics import mean
import numpy as np
from .e11 import OUT, C, save
from .e11_history import read

FAIL = ['not_found_all','incomplete_service','no_return','energy','landing_energy']
IDS = ('scene','arm','seed')


def groups(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    for key in sorted(g):
        yield dict(zip(keys,key)),g[key]


def averages(rows):
    result = {}
    for k in dict.fromkeys(k for r in rows for k in r):
        if k in IDS or k in ('start','map_seed'):
            continue
        try:
            values = [float(r[k]) for r in rows if r.get(k,'')!='']
        except ValueError:
            continue
        if values:
            result[k] = mean(values)
    return result


def describe(rows, keys):
    stats = []
    for tag,v in groups(rows,keys):
        for k,m in averages(v).items():
            pairs = [(float(r[k]),r['seed']) for r in v if r.get(k,'')!='']
            values = [p[0] for p in pairs]
            if not np.isfinite(values).all():
                raise ValueError(k)
            stats.append(dict(**tag,metric=k,n=len(values),total=len(v),mean=m,
                              median=np.median(values),p90=np.percentile(values,90),
                              low=min(pairs)[0],low_seed=min(pairs)[1],
                              high=max(pairs)[0],high_seed=max(pairs)[1]))
    return stats


def summary(rows):
    table = []
    for tag,v in groups(rows,IDS[:2]):
        assert len(v)==len({r['seed'] for r in v})==50
        wins = [r for r in v if int(r['W'])]
        counts = Counter(r['failure'] for r in v)
        assert sum(counts[k] for k in FAIL)+len(wins)==50
        s = dict(**tag,n=len(v),wins=len(wins),**averages(v),
                 **{k:counts[k] for k in FAIL})
        for k in ('F','D20','D20_450','H','t5','t10','t15','t20','approx_t5','approx_t10','approx_t15','approx_t20'):
            s[k+'_n'] = sum(r.get(k,'')!='' for r in v)
        s['nodes_MJ'] = 20e6*len(wins)/sum(float(r['total_energy_j']) for r in v)
        if s.get('approach_s'):
            s['approach_mps'] = s['approach_m']/s['approach_s']
        for k in ('steps','elapsed_s','total_energy_j'):
            s['win_'+k] = mean(float(r[k]) for r in wins) if wins else ''
        table.append(s)
    return table


def paired(rows,base):
    result = []
    for r in rows:
        ref = base[r['scene'],r['seed']]
        assert all(r[k]==ref[k] for k in ('coordinates','demands','combined'))
        row = {k:r[k] for k in (*IDS,'combined','failure','reason')}
        for k in ('W','D20','F','H','D20_450','coverage','found_nodes','elapsed_s','total_energy_j'):
            if r.get(k,'')!='':
                row[k] = r[k]
                row['diff_'+k] = float(r[k])-float(ref[k])
        result.append(row)
    return result


def main():
    runs = read(OUT/'episodes.csv')
    base = {(r['scene'],r['seed']):r for r in runs if r['arm']=='P0'}
    hist = read(OUT/'part_a_archive.csv')
    chords = read(OUT/'part_a_chord.csv')
    for r,t in zip(hist,chords,strict=True):
        assert all(r[k]==t[k] for k in IDS)
        for k,v in t.items():
            if k not in (*IDS,'source','D20_450'):
                r['approx_'+k] = v
    a = [r for r in runs if r['scene']=='dev' and r['arm'] in C['arms']+['Stage']]
    b = [r for r in runs if r['scene'] in ('dev','cluster')]
    c = [r for r in runs if r['arm'] in C['arms']]
    save('part_a_replay.csv',a)
    history = summary(hist)
    for h in history:
        if h['arm'].startswith('DE0'):
            step = int(h['arm'][4:-1])*1000
            h['query_completed'] = sum(float(w['queries']) for w in
                read(OUT/'part_a_DE0_original_windows.csv') if int(w['step']) == step)
    save('summary_a.csv',[dict(source='archive',**r) for r in history]+
         [dict(source='rule',**r) for r in summary(a)])
    save('summary_b.csv',summary(b))
    save('summary_c.csv',summary(c))
    save('pairs_a.csv',paired(hist+a,base))
    save('pairs_b.csv',paired(b,base))
    save('pairs_c.csv',paired(c,base))
    save('distribution.csv',describe(hist+runs,IDS[:2]))
    windows = read(OUT/'windows.csv')+read(OUT/'part_a_chord_windows.csv')
    save('window_summary.csv',[dict(**tag,maps=len(v),**averages(v))
                               for tag,v in groups(windows,('scene','arm','start'))])
    save('window_distribution.csv',describe(windows,('scene','arm','start')))
    asks = []
    for r in b:
        arm = r['arm']
        if arm not in ('P0','Q1','Q2','Q3','T0','T1','T2','T3'):
            continue
        ref = base[r['scene'],r['seed']]
        diff = {k:float(ref[k])-float(r[k]) for k in
                ('query_completed','query_busy_s','query_energy_j','query_overlap_eligible_s',
                 'rx_loss_same_path_s','rx_s','total_energy_j','elapsed_s','found_nodes','W')}
        asks.append(dict(scene=r['scene'],mode='tape' if arm.startswith('T') else 'closed',
                         arm='Q'+arm[-1],seed=r['seed'],skips=int(r['skipped']),
                         gross_s=int(r['skipped'])*.5,questions=int(r['query_completed']),
                         W=int(r['W']),missing=20-int(r['found_nodes']),
                         extra_miss=int(diff['found_nodes']>0),loss=int(diff['W']>0),
                         gain=int(diff['W']<0),**{'saved_'+k:v for k,v in diff.items()}))
    save('ask_counterfactual.csv',asks)
    save('ask_summary.csv',[dict(**key,n=len(v),**averages(v))
                            for key,v in groups(asks,('scene','mode','arm'))])
    print('PASS paired, distribution and counterfactual tables')


if __name__ == '__main__':
    main()
