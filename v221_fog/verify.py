"""Bounded engineering check. No evaluation scores or production checkpoints."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from v22_fog.config import FogConfig
from v22_fog.networks import weight_hash
from .session import Session


def equal(a, b, key="root"):
    if isinstance(a, (list,tuple)):
        assert len(a)==len(b), key
        for i,(x,y) in enumerate(zip(a,b)):
            equal(x,y,f"{key}.{i}")
    elif isinstance(a,dict):
        assert a.keys()==b.keys(), key
        for k in a:
            equal(a[k],b[k],f"{key}.{k}")
    elif torch.is_tensor(a):
        assert a.dtype==b.dtype and torch.equal(a,b),key
    elif isinstance(a,np.ndarray):
        assert a.dtype==b.dtype and np.array_equal(a,b),key
    else:
        assert a==b,key


def verify(device, folder):
    cfg=FogConfig("bilinear")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    s=Session(cfg,device=device)
    trace=[]
    split=None
    before=weight_hash(s.learner.actor.query)
    for _ in range(251):
        result=s.tick()
        trace.append(result)
        if split is None and 2000 < s.steps < 4000:
            active=[e.poll for e in s.batch.envs if e.poll.query_rem_s>0]
            if active and any(e.poll.skipped for e in s.batch.envs):
                split=s.steps
                remain=active[0].query_rem_s
                s.save(folder)
                print(device,"saved",split,remain,flush=True)
    assert split is not None
    assert s.learner.updates==200 and weight_hash(s.learner.actor.query)!=before
    expected=s.snapshot()
    resumed=Session(cfg,device=device)
    source=resumed.resume(folder)
    assert resumed.steps==split and source=="resume.pt"
    for target in trace[split//16:]:
        equal(target,resumed.tick())
    equal(expected,resumed.snapshot())
    equal(s.batch.frame,resumed.batch.frame)
    a=torch.cat([t[2]["action"] for t in trace])
    active=a[:,3].bool()
    asked=int(a[active,2].sum())
    assert 0<asked<int(active.sum())
    return dict(device=device,steps=s.steps,split=split,remaining_s=remain,
                compared_steps=s.steps-split,updates=s.learner.updates,
                realized=int(active.sum()),asked=asked,skipped=int(active.sum())-asked,
                losses=[t[0]["loss"] for t in trace if t[0]],
                actor=weight_hash(s.learner.actor),joint_head=weight_hash(s.learner.actor.query),
                torch=str(torch.__version__),hardware=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                equal_trace=True,equal_state=True)


if __name__=="__main__":
    device=sys.argv[1]
    if device not in ("cpu","cuda") or not __debug__:
        raise RuntimeError("requires cpu or cuda and enabled assertions")
    with TemporaryDirectory() as tmp:
        evidence=verify(device,tmp)
    result=json.dumps(evidence,indent=2)
    print(result)
    out=Path(__file__).resolve().parents[1]/'experiments/V2.2.1/E02_policy'
    (out/(device+'.json')).write_text(result,encoding='utf8')
