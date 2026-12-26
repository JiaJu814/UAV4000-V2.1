"""Read only frozen seed-42 pilot logs. Produce split evidence, never dispatch jobs."""
from pathlib import Path
from collections import Counter
import json, csv, hashlib
import numpy as np
from .e06 import ARMS, BASE, DOC, plan
from .report import evidence
from .replay_checkpoint import read_file


def write_table(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(row):
    a=row['decisions']
    p=np.asarray(row['path_m'])
    v=np.array([i[:2] for i in a])
    outside=(((p[:-1]<=0)&(v<0))|((p[:-1]>=4000)&(v>0))).any(1)
    near=np.minimum(p[1:],4000-p[1:]).min(1)<=250
    x=np.array([[i[2],i[3]=='explore',i[4],i[5],i[6]] for i in a],float)
    t=np.vstack([np.zeros(5),x.cumsum(0)])
    wall,explore,cells,new,rx=(t[40:]-t[:-40]).T
    indices=np.where((wall>=32)&(explore==40)&(cells<160)&(new==0)&(abs(rx)<1e-8))[0]+40
    bad=np.zeros(len(a),bool)
    for i in indices:
        bad[i-40:i]=True
    edges=np.flatnonzero(np.diff(np.r_[False,bad,False].astype(int)))
    longest=max(edges[1::2]-edges[::2],default=0)
    exit_step=0
    if len(indices):
        for k in range(indices[0]+10,len(a)+1):
            if not near[k-10:k].any():
                exit_step=k
                break
    usable=exit_step>0 and exit_step+60<=len(a)
    lengths=np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    loops=False
    for i in range(120,len(a)+1):
        if t[i,4]!=t[i-120,4] or any(z[3]=='return' for z in a[i-120:i]):
            continue
        span=np.linalg.norm(np.ptp(p[i-120:i+1],axis=0))
        if span<=250 and lengths[i]-lengths[i-120]>=max(300,3*span):
            loops=True
            break
    return dict(success=int(row['success']),full=int(row['full']),collection=row['collected_nodes']/20,
                discovery=row['discovery'],coverage=row['coverage'],H=int(bool(len(indices))),
                first_H=int(indices[0]) if len(indices) else 'NA',blocked_steps=int(bad.sum()),longest_H=int(longest),
                exit_step=exit_step or 'NA',reentry=int(near[exit_step:exit_step+60].any()) if usable else 'NA',
                new60=sum(i[5] for i in a[exit_step:exit_step+60]) if usable else 'NA',
                rx60=sum(i[6] for i in a[exit_step:exit_step+60]) if usable else 'NA',
                end_x=p[-1,0],end_y=p[-1,1],service=row['service_fraction'],rx_s=row['rx_s'],
                loop=int(loops),walls=row['walls'],wall_rate=row['walls']/len(a),outside=outside.mean(),
                early_NE=(v[:120]>0).all(1).mean(),tail_near=near[-120:].mean(),
                tail_still=(np.linalg.norm(np.diff(p,axis=0),axis=1)[-120:]<1e-6).mean(),
                tail_rx=x[-120:,4].sum(),tail_queries=sum(i[7] for i in a[-120:]),
                reason=row['reason'],elapsed_s=row['elapsed_s'],energy_J=row['total_energy_j'])


def assess(out):
    out.mkdir(parents=True,exist_ok=True)
    groups={}; raw=[]; seeds=[]; states={}; pairs=[]; initial=set()
    for arm in ARMS:
        code=arm+'_pilot'
        root=BASE/code
        if not (root/'logs/status.json').exists():
            states[arm]={'state':'not_started'}
            continue
        s=json.loads((root/'logs/status.json').read_bytes())
        if s['state']=='running':
            raise RuntimeError('use after a safe stop')
        jobs,digest=plan(code)
        key,job=next(iter(jobs.items()))
        assert s['digest']==digest
        evidence(root)
        folder=root/'checkpoints'/key
        checkpoint=read_file(folder/'resume.pt',job.identity())
        assert checkpoint['steps']==s['steps'] and checkpoint['status']==s['state']
        first=next(sorted(folder.glob('attempt-*.jsonl'))[0].open(encoding='utf8'))
        initial.add(json.loads(first)['network_hashes']['actor'])
        alerts=root/'logs'/key/'alerts.jsonl'
        alarms=[json.loads(z) for z in alerts.read_bytes().splitlines()] if alerts.exists() else []
        states[arm]=dict(state=s['state'],steps=s['steps'],updates=checkpoint['learner']['updates'],
                         duration=s['session_s'],counts=Counter(a['kind'] for a in alarms),
                         pause=[{k:a.get(k) for k in ('steps','kind','persistent_lanes','map_seed')} for a in alarms if a['pause']],
                         hash=hashlib.sha256((folder/'resume.pt').read_bytes()).hexdigest())
        telemetry=[json.loads(z) for z in (root/'logs'/key/'metrics.jsonl').read_bytes().splitlines()]
        stats=states[arm]
        stats['steps_per_s']=s['steps']/s['session_s']
        for field in ('cpu_pct','ram_pct','gpu0_used_mib'):
            stats['peak_'+field]=max((t[field] for t in telemetry if t.get(field)!=None),default=None)
        for rec in checkpoint['validation']:
            step=rec['steps']
            actor=read_file(folder/f'{step}.pt',job.identity(),'actor')
            assert actor['actor_sha256']==rec['actor_sha256']
            block=[]
            for row in rec['rows']:
                block.append(dict(arm=arm,seed=42,step=step,assistance=job.cfg.world.assistance,
                                  map_seed=row['map_seed'],**row['map_hashes'],**measure(row)))
            assert len(block)==50 and [m['map_seed'] for m in block]==list(range(23000,23050))
            groups[arm,step]=block
            raw.extend(block)
            keys='success full collection discovery coverage service H blocked_steps longest_H walls wall_rate outside early_NE tail_near tail_still loop'.split()
            seeds.append(dict(arm=arm,seed=42,step=step,assistance=job.cfg.world.assistance,n=50,planned=50,split="dev",wins=rec["metrics"]["wins"],full_n=rec["metrics"]["full_count"],
                              state=s["state"],actor_sha=rec["actor_sha256"],failures=json.dumps(rec["metrics"]["failures"]),
                              session_ms_step=1000/stats["steps_per_s"],
                              **{k:float(np.mean([r[k] for r in block])) for k in keys}))
    assert len(initial)<=1
    for i,j in [('DE0','A'),('DE','DE0'),('DE','A')]:
        for step in (40000,80000,160000):
            a,b=groups.get((i,step)),groups.get((j,step))
            row=dict(candidate=i,reference=j,step=step,candidate_aux=i=="DE",reference_aux=False,n=0,win='NA',tie='NA',loss='NA',
                     dW_pp='NA',dF_pp='NA',dC_pp='NA',dH_pp='NA')
            if a and b:
                assert all(x[k]==y[k] for x,y in zip(a,b) for k in ['map_seed','coordinates','demands','combined'])
                diffs=[x['success']-y['success'] for x,y in zip(a,b)]
                row.update(n=50,win=diffs.count(1),tie=diffs.count(0),loss=diffs.count(-1))
                for k,m in zip(['success','full','collection','H'],['W','F','C','H']):
                    row['d'+m+'_pp']=round(100*float(np.mean([x[k]-y[k] for x,y in zip(a,b)])),6)
            pairs.append(row)
    for tag in ('none','model_lookahead'):
        write_table(out/(tag+'.csv'),[x for x in seeds if x['assistance']==tag])
        write_table(out/(tag+'_maps.csv'),[x for x in raw if x['assistance']==tag])
    cost=out/'replay_cost.csv'
    if cost.exists():
        with cost.open(encoding='utf-8-sig') as f:
            times={r['arm']:float(r['total_us_step']) for r in csv.DictReader(f)}
        for row in pairs:
            row['extra_us_step']=row['time_ratio']='NA'
            if row['n'] and row['step']==40000:
                x,y=times[row['candidate']],times[row['reference']]
                row.update(extra_us_step=x-y,time_ratio=x/y)
    write_table(out/'paired.csv',pairs)
    (out/'pilot.json').write_text(json.dumps(dict(states=states,actor_init=list(initial),results=seeds),
                               indent=2,ensure_ascii=False),encoding='utf8')
    return states,seeds,pairs


if __name__=='__main__':
    print(assess(DOC/'pilot42')[:2])
