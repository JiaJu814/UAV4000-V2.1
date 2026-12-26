"""Audit original alert paths, with no training and no counterfactual rollouts."""
import json
import numpy as np
from .e06 import BASE,DOC,ARMS,plan,read_file
from .e06_review import write_table

OUT=DOC.parent/'E10_pause'


def audit():
    hashes={}; paths=[]; table=[]; counts=[]
    for arm in ARMS:
        key,job=next(iter(plan(arm+'_pilot')[0].items()))
        root=BASE/(arm+'_pilot')
        state=read_file(root/'checkpoints'/key/'resume.pt',job.identity())
        events=[json.loads(line) for line in (root/'logs'/key/'alerts.jsonl').read_bytes().splitlines()]
        focus=[r for r in events if 62000<=r['steps']<=67000 and 'lane' in r]
        for lane in range(16):
            hits=[r for r in focus if r['lane']==lane]
            counts.append(dict(arm=arm,lane=lane,n=len(hits),circling=sum(r['kind']=='circling' for r in hits),
                               persistent=sum(lane in r['persistent_lanes'] for r in hits)))
        for lane,seed in [(10,108265),(11,100686)]:
            signature=state['flights']['manifest'][seed]
            assert hashes.setdefault(seed,signature)==signature
            block=[r for r in focus if r['lane']==lane and r['map_seed']==seed]
            assert len(block)==3 and np.all(np.diff([r['steps'] for r in block])==1920)
            for idx,r in enumerate(block):
                p=np.array(r['path_m'])
                assert p.shape==(121,2)
                if idx:
                    assert np.array_equal(block[idx-1]['path_m'][-1],p[0])
                d=np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
                s=np.linalg.norm(np.ptp(p,axis=0))
                assert abs(d-r['distance_m'])<1e-6 and abs(s-r['span_m'])<1e-6
                assert (s<=250 and d>=max(300,3*s))==(r['kind']=='circling')
                table.append(dict(arm=arm,lane=lane,seed=seed,hash=signature[2],window=idx+1,steps=r['steps'],
                    kind=r['kind'],pause=r['pause'],persistent=str(r['persistent_lanes']),
                    span=s,distance=d,net=np.linalg.norm(p[-1]-p[0]),
                    NE_fraction=np.mean((p[1:]>=3750).all(1)),x=p[-1,0],y=p[-1,1]))
                paths.append(dict(arm=arm,lane=lane,steps=r['steps'],path=p.round(2).tolist()))
        if arm!='DE0':
            assert {i for i,_,_,n in state['motion']['lanes'] if n>=2}=={10,11}
    write_table(OUT/'windows.csv',table)
    write_table(OUT/'lanes.csv',counts)
    (OUT/'paths.json').write_text(json.dumps(paths),encoding='utf8')
    for r in table:
        if r['window']==3:
            print(r['arm'],r['lane'],*[round(float(r[k]),2) for k in ('span','distance','net','NE_fraction','x','y')])
    print([(r['arm'],r['lane'],r['circling']) for r in counts if r['circling']])


if __name__=='__main__':
    audit()
