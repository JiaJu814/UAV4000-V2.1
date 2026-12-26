"""Post-hoc CPU replay on five unsealed development maps, no updates."""
from time import perf_counter_ns
from unittest.mock import patch
import json
import torch
import numpy as np
from . import sense
from .evaluate import Actor,validate
from .e06 import BASE, DOC, ARMS,plan,read_file
from .e06_review import write_table


def time_call(fn, values):
    def measured(*args,**kwargs):
        start=perf_counter_ns()
        result=fn(*args,**kwargs)
        values.append((perf_counter_ns()-start)/1000.)
        return result
    return measured


def replay(arm):
    key,job=next(iter(plan(arm+'_pilot')[0].items()))
    root=BASE/(arm+'_pilot')
    ref=json.loads((root/'logs'/key/'dev.json').read_bytes())[0]
    packet=read_file(root/'checkpoints'/key/'40000.pt',job.identity(),'actor')
    actor=Actor(job.cfg,job.identity()['algo']).eval()
    actor.load_state_dict(packet['actor'])
    features=[]; actions=[]
    with patch.object(sense,'extend',time_call(sense.extend,features)),patch.object(
            Actor,'forward',time_call(Actor.forward,actions)):
        start=perf_counter_ns()
        rec=validate(actor,range(23000,23005),trace=True)
        elapsed=(perf_counter_ns()-start)/1000.
    assert rec['actor_sha256']==ref['actor_sha256']
    errors=[np.linalg.norm(np.subtract(a['path_m'],b['path_m']),axis=1).max()
            for a,b in zip(rec['rows'],ref['rows'])]
    assert all(a['map_hashes']==b['map_hashes'] for a,b in zip(rec['rows'],ref['rows']))
    row=dict(arm=arm,steps=40000,n=5,total_us_step=elapsed/sum(a['steps'] for a in rec['rows']),
             max_drift_m=max(errors))
    for label,values in [('feature',features),('actor_batch5',actions)]:
        row[label+'_n']=len(values)
        row[label+'_p50_us'],row[label+'_p95_us']=np.percentile(values,[50,95])
    return row


if __name__=='__main__':
    torch.set_num_threads(1)
    output=[replay(a) for a in ARMS]
    write_table(DOC/'pilot42'/'replay_cost.csv',output)
    print(output)
