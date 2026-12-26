"""Offline matched diagnostic. Fixed motion only. No optimization."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from v22_fog.fog_env import FogEnv
from v22_fog.config import FogConfig
from v22_fog.e06_review import write_table
from .signal import SignalProbe,SIGMAS

DOC=Path(__file__).resolve().parents[1]/"experiments/V2.3/E02_signal"
CFG=FogConfig("bilinear")


def check(seed):
    a,b=FogEnv(CFG,split="diagnostic"),SignalProbe(CFG)
    for env in (a,b):
        env.reset(seed=seed)
    for j in range(120):
        theta=.35+j*.025
        u=.84*np.array([np.cos(theta),np.sin(theta)])
        n=len(b.events)
        x,y=a.step(u),b.step(u)
        assert x[1:4]==y[1:4] and not any(x[2:4])
        assert len(b.events)-n==int(y[4]["query_completed"])
        for attr in ("pos","vel","rx_s","query_s","discovered","left_s","remaining","cov400"):
            assert np.array_equal(getattr(a,attr),getattr(b,attr)),attr
    counts=Counter(r.node for _,evt in b.events for r in evt[0])
    assert len(counts)==int(a.discovered.sum())
    base,d=b.radio[0].observe(300.)
    errors={}
    for s in SIGMAS:
        v,need=b.radio[s].observe(300.)
        assert np.array_equal(v[:,:,1:],base[:,:,1:]) and np.array_equal(d,need)
        assert all(int(v[i,:,4].sum())==min(counts[i],4) for i in range(20))
        errors[s]=sum((r.dbm-t.dbm)**2 for _,evt in b.events for r,t in zip(evt[s],evt[0],strict=True))
    return dict(seed=seed,queries=len(b.events),found=len(counts),observations=sum(counts.values()),
                repeated=sum(k>1 for k in counts.values()),four=sum(k>=4 for k in counts.values()),
                **{f"sse_{s}":errors[s] for s in SIGMAS})


def stop_case():
    env=SignalProbe(CFG)
    env.reset(seed=21000)
    env._targets=np.tile([100.,100.],(20,1))
    for j in range(10):
        env.step(np.array([1.,0.]))
    assert env.discovered.all() and np.isinf(env.poll.next_trigger_m)
    assert env.poll.distance_m>100 and len(env.events)==1 and (env.left_s>0).any()
    return dict(queries=len(env.events),outstanding=int((env.left_s>0).sum()),
                distance_m=env.poll.distance_m)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    case=stop_case()
    rows=[check(seed) for seed in range(21000,21050)]
    sums={key:sum(r[key] for r in rows) for key in rows[0] if key!="seed"}
    result=dict(maps=len(rows),totals=sums,stop_case=case,
                rmse={s:(sums[f"sse_{s}"]/sums["observations"])**.5 for s in SIGMAS})
    print(result)
    write_table(DOC/"maps.csv",rows)
    (DOC/"result.json").write_text(json.dumps(result,indent=2),encoding="utf8")
