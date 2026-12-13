"""Read small JSON/CSV/log members from the desktop archive, never load models."""
import csv
import io
import json
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/model_audit_20261213'
OUT.mkdir(exist_ok=True)
ARCHIVE = Path('D:/Desktop/UAV_training_results_20261213_202007.zip')
with zipfile.ZipFile(ARCHIVE) as archive:
    names = set(archive.namelist())
    def read_json(name):
        return json.loads(archive.read(name).decode('utf-8-sig'))
    def read_csv(name):
        return list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))
    configs = []
    for name in sorted(names):
        if name.endswith('/config.json') and name.startswith('results/outputs/') and '/demo/' not in name:
            meta = read_json(name)
            parent = name.rsplit('/', 1)[0]
            rows = read_csv(parent+'/train_log.csv') if parent+'/train_log.csv' in names else []
            complete = parent+'/eval_latest.json' in names and (meta['algorithm']=='Greedy' or rows and int(rows[-1]['step'])==500000)
            configs.append(dict(folder=parent,meta=meta,rows=rows,complete=bool(complete)))
    summary = {}
    for root in ('uav92','uav400'):
        subset = [r for r in configs if r['folder'].startswith('results/outputs/'+root+'/')]
        by_algorithm = {}
        for algorithm in ('DQN','DoubleDQN','DuelingDQN','PPO','Greedy'):
            group = [r for r in subset if r['meta']['algorithm']==algorithm]
            identity = lambda r: (r['meta']['drone'],r['meta']['radius'],r['meta']['algorithm'],r['meta']['seed'])
            by_algorithm[algorithm] = dict(started=len({identity(r) for r in group}),
                completed=len({identity(r) for r in group if r['complete']}))
        summary[root] = by_algorithm
    small = [r for r in configs if r['folder'].startswith('results/outputs/uav400/') and r['rows']]
    common = min(int(r['rows'][-1]['step']) for r in small)
    shared = sorted(set.intersection(*[{int(row['step']) for row in r['rows']} for r in small]))
    common = shared[-1]
    common_rows, latest_rows = [], []
    for run in small:
        meta = run['meta']
        full = 358200.0 if meta['drone']=='DJI M4E' else 277200.0
        for destination,row in ((common_rows,next(row for row in run['rows'] if int(row['step'])==common)),(latest_rows,run['rows'][-1])):
            destination.append(dict(drone=meta['drone'],radius=meta['radius'],algorithm=meta['algorithm'],seed=meta['seed'],
                step=int(row['step']),collected=float(row['mean_collected']),
                collection_pct=5*float(row['mean_collected']),success_pct=100*float(row['success_rate']),
                battery_pct=100*(full-float(row['mean_energy_J']))/full,folder=run['folder']))
    aggregate = []
    for algorithm in ('DQN','DoubleDQN','DuelingDQN'):
        rows = [r for r in common_rows if r['algorithm']==algorithm]
        aggregate.append(dict(algorithm=algorithm,step=common,seeds=len(rows),
            collection_pct=statistics.mean(r['collection_pct'] for r in rows),
            collection_pct_seed_sd=statistics.stdev(r['collection_pct'] for r in rows),
            success_pct=statistics.mean(r['success_pct'] for r in rows),
            battery_pct=statistics.mean(r['battery_pct'] for r in rows)))
    baseline = read_json('results/work/uav400_change/greedy.json')
    statuses = {n:read_json(n) for n in names if n.endswith('/status.json') and '/work/uav92_sessions/' in n}
    gpu = {}
    for name in sorted(names):
        if name.startswith('results/work/uav92_q/GPU01/') and name.endswith('.jsonl'):
            gpu[name] = [{k:v for k,v in json.loads(line).items() if k!='samples'} for line in archive.read(name).decode('utf-8-sig').splitlines()]
    result = dict(archive=str(ARCHIVE),counts=summary,common_step=common,common_step_results=aggregate,
                  latest_seed_results=latest_rows,baseline=baseline,statuses=statuses,gpu=gpu)
    (OUT/'archive_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    with (OUT/'small_map_latest_seed_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(latest_rows[0]));writer.writeheader();writer.writerows(latest_rows)
    print(json.dumps(dict(counts=summary,common_step=common,common_step_results=aggregate,latest=latest_rows,
        baseline=[dict(drone=r['drone'],radius=r['radius'],collected=r['collected_nodes'],success_pct=r['success_rate']*100,
                       battery_pct=r['battery_remaining_pct']) for r in baseline['results']]),ensure_ascii=False))
