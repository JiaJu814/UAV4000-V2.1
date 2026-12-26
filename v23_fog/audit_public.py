"""Fixed-path D04 equivalence test. Hidden truth is read by the scorer only."""
from pathlib import Path
import numpy as np
from .signal import SIGMAS, SignalProbe
from .check_signal import CFG,write_table
from .public import PublicEnv

DOC=Path(__file__).resolve().parents[1]/'experiments/V2.3/E08_public'


def audit(seed):
    old=SignalProbe(CFG)
    old.reset(seed=seed)
    envs=[PublicEnv(sigma=s) for s in SIGMAS]
    for e in envs:
        e.reset(seed=seed)
    peak=0.
    different=0
    for j in range(120):
        u=.84*np.array([np.cos(.35+j*.025),np.sin(.35+j*.025)])
        action=u.copy()
        _,_,term,trunc,info=old.step(u)
        rewards=[]
        for sigma,e in zip(SIGMAS,envs):
            obs,r,t,h=e.step(u)
            p=e._plant
            assert np.array_equal(action,u) and (t,h)==(term,trunc)
            for attr in ('pos','vel','discovered','left_s','remaining','rx_s','query_s','covered_cells'):
                assert np.array_equal(getattr(p,attr),getattr(old,attr)),attr
            signals,demand=old.radio[sigma].observe((j+1)*2.5)
            assert np.array_equal(obs.radio,signals) and np.array_equal(obs.service[:,0],demand)
            assert np.array_equal(obs.coverage,old.cov40)
            assert all(np.isfinite(x).all() for x in obs) and np.isfinite(r)
            assert np.array_equal(obs.own[:4],np.r_[old.pos,old.vel].astype(np.float32))
            truth=np.where(old.discovered,old._required_s-old.left_s,0.)
            err=max(abs(p.ack.sum()-old.rx_s),float(abs(p.ack-truth).max()))
            assert err<1e-7 and np.array_equal(obs.service[:,1],truth.astype(np.float32))
            peak=max(peak,err)
            rewards.append(r)
        assert len(set(rewards))==1
        different+=int(abs(info['r_train']-rewards[0])>1e-8)
    return dict(seed=seed,steps=old.steps,found=int(old.discovered.sum()),
                queries=len(old.events),rx_s=old.rx_s,max_ack_error=peak,
                reward_changed=different,noise_levels=len(envs))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    rows=[audit(seed) for seed in range(21000,21050)]
    write_table(DOC/'maps.csv',rows)
    print({k:sum(row[k] for row in rows) for k in ("steps","queries","found","rx_s","reward_changed")})
    print("peak",max(row["max_ack_error"] for row in rows))
