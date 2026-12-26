"""Single-frame, post hoc policy response. Never roll out a substituted action."""
import json
import torch
import numpy as np
from .batch import stack_frames
from .fog_env import FogEnv
from .networks import Actor,weight_hash
from .e06 import ARMS,BASE,DOC,plan,read_file
from .e06_review import write_table

OUT=DOC.parent/'E07_response'


def velocity(a):
    return 20*a/torch.linalg.vector_norm(a,dim=1,keepdim=True).clamp(min=1)


@torch.no_grad()
def samples(arm,ref):
    key,job=next(iter(plan(arm+'_pilot')[0].items()))
    k=ref['steps']
    packet=read_file(BASE/(arm+'_pilot')/'checkpoints'/key/f'{k}.pt',job.identity(),'actor')
    model=Actor(job.cfg,job.algo).eval()
    model.load_state_dict(packet['actor'])
    assert weight_hash(model)==ref['actor_sha256']==packet['actor_sha256']
    frames=[];actions=[];index=[];err=0.
    for row in ref['rows'][:5]:
        seed=row['map_seed']
        env=FogEnv(job.cfg,split='dev',audit=True)
        f,_=env.reset(seed=seed)
        assert tuple(env.registry.manifest[seed])==tuple(row['map_hashes'][key] for key in ('coordinates','demands','combined'))
        for j,d in enumerate(row['decisions']):
            if j%10==0 and d[3]=='explore':
                frames.append(f)
                actions.append(d[:2])
                index.append((seed,j+1))
            f,*_=env.step(d[:2])
            delta=np.linalg.norm(env.pos-row['path_m'][j+1])
            assert delta<.0001
            err=max(err,delta)
    x,c=stack_frames(frames)
    a=model(x,c)
    diff=torch.max(torch.abs(a-torch.tensor(actions))).item()
    assert diff<.0001
    return model,x,c,a,index,err,diff


@torch.no_grad()
def probe(arm,ref):
    model,x,c,a,index,err,diff=samples(arm,ref)
    v=velocity(a)
    rows=[]
    for tag in ('flat','opposite','center','time'):
        z=x.clone()
        if tag=='flat':
            z[:,91:]=x[:,91:].mean(1,keepdim=True)
        if tag=='opposite':
            z[:,91:]=x[:,91:].roll(4,1)
        if tag=='center' and arm!='A':
            z[:,85:89]=.5
        if tag=='time':
            z[:,74]=.5
        alt=velocity(model(z,c))
        assert torch.isfinite(alt).all()
        if arm=='A' and tag!='time':
            assert torch.equal(alt,v)
        for (seed,j),u,w in zip(index,v,alt):
            rows.append(dict(arm=arm,step=k,map_seed=seed,j=j,block='early' if j<=120 else 'late' if j>480 else 'mid',
                             change=tag,base=u.norm().item(),delta=(w-u).norm().item(),
                             speed_change=(w.norm()-u.norm()).item(),path_err=err,action_err=diff))
    return rows


if __name__=='__main__':
    torch.set_num_threads(1)
    raw=[]
    for arm in ARMS:
        path=BASE/(arm+'_pilot')/'logs'/(arm+'-42')/'dev.json'
        for rec in json.loads(path.read_bytes()):
            raw.extend(probe(arm,rec))
    groups={}
    for row in raw:
        groups.setdefault(tuple(row[f] for f in ('arm','step','block','change')),[]).append(row)
    rows=[]
    for (arm,k,b,tag),g in groups.items():
        rows.append(dict(arm=arm,step=k,block=b,change=tag,n=len(g),maps=len(set(r['map_seed'] for r in g)),
                         **{f:np.mean([r[f] for r in g]) for f in ('base','delta','speed_change')},
                         **{f:max(r[f] for r in g) for f in ('path_err','action_err')}))
    write_table(OUT/'response.csv',rows)
    write_table(OUT/'frames.csv',raw)
    print(len(raw),len(rows))
