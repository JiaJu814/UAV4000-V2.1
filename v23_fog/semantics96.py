"""Construct paired synthetic service fixtures using the project receiver and terminal."""
from .public import _Plant, Reply, observe, np
from .release95 import appears_complete, OUT as PREV, csv
from v22_fog.reward import settle
from uav_cont.config import SUCCESS

OUT=PREV.parent/"E96_semantics"


def sample(demand):
    p=_Plant("diagnostic",0)
    p.reset(seed=21000)
    # A receiver fixture, not a mission rollout. Only the final node needs service.
    p._targets=p._targets.copy()
    p._targets[-1]=[100.,0.]
    p.discovered[:]=True
    p._required_s=np.full(20,3.)
    p._required_s[-1]=demand
    p.left_s[-1]=demand
    p.ack[:-1]=3.
    p.steps=50
    p.poll.next_trigger_m=float("inf")
    p.poll.q_start=None
    p.poll.query_rem_s=0.
    p.radio.complete(120.,(0.,0.),[Reply(i,-80.,float(v)) for i,v in enumerate(p._required_s)])
    for duration in (.5,2.5):
        p._receive(np.array([0.,duration]),np.zeros((2,2)))
    frame=observe(p)
    done=p.visible().completed
    left=float(p.left_s[-1])
    assert done==20-int(left>0) and abs(p.ack[-1]+left-demand)<1e-12
    def landing(x,energy=p.remaining):
        return settle(energy,np.array([x,0.]),done,600,p.spec)
    _,term,trunc,reward=landing(20.)
    assert (reward==SUCCESS)==(done==20) and term!=trunc
    assert landing(20.001)[2] and landing(0.,p.spec.landing_energy_j-.1)[3]!=SUCCESS
    return frame,dict(demand_s=demand,remaining_ns=left*1e9,public_s=float(frame.service[-1,0]),
                      ack_s=float(frame.service[-1,1]),appears=int(appears_complete(frame.service)),
                      done=done,success=int(reward==SUCCESS),timeout=int(trunc))


if __name__=="__main__":
    unit=float(np.spacing(np.float32(3)))
    base,reference=sample(3.)
    rows=[]
    for delta in (-unit,-unit/2,-5e-8,0.,1e-10,5e-9,5e-8,unit/2,unit,2*unit):
        frame,r=sample(3.+delta)
        same=all(np.array_equal(a,b) for a,b in zip(frame,base,strict=True))
        rows.append(dict(delta_ns=delta*1e9,same=int(same),**r))
        print(delta,r["remaining_ns"],same,r["appears"],r["done"],r["success"])
    assert any(x["same"] and not x["success"] for x in rows)
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
