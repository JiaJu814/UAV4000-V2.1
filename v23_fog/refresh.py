"""Isolated D04 service timing stress test. No learning or policy inputs."""
import json
import numpy as np
from .check_signal import CFG, SignalProbe, write_table, DOC as PRIOR

OUT=PRIOR.parent/"E07_refresh"


class RefreshProbe(SignalProbe):
    def reset(self,*,seed):
        self.repeated_active=0
        return super().reset(seed=seed)

    def _answer(self,window):
        threshold=self.poll.next_trigger_m
        known=self.discovered.copy()
        result=super()._answer(window)
        self.repeated_active+=sum(int(known[r.node] and self.left_s[r.node]>0)
                                  for r in self.events[-1][1][0])
        if self.discovered.all() and self.left_s.any():
            self.poll.next_trigger_m=threshold
        return result

    def _link(self,times,path,lengths):
        if self.discovered.all() and not self.left_s.any():
            self.poll.next_trigger_m=float("inf")
        return super()._link(times,path,lengths)


def trial(seed,kind):
    a,b=SignalProbe(CFG),RefreshProbe(CFG)
    for e in (a,b):
        e.reset(seed=seed)
        if kind!="original":
            e._targets=np.tile([100.,100.],(20,1))
        if kind=="light":
            e._required_s=np.full(20,.30)
    for j in range(120 if kind=="original" else 10):
        theta=.35+j*.025
        u=.84*np.array([np.cos(theta),np.sin(theta)]) if kind=="original" else np.array([1.,0.])
        x,y=a.step(u),b.step(u)
        assert np.array_equal(a.pos,b.pos)
        assert not (a.done or b.done)
        if kind=="original":
            assert not a.discovered.all()
            assert x[1:4]==y[1:4] and a.events==b.events
            assert np.array_equal(a.left_s,b.left_s) and a.remaining==b.remaining
    if kind=="light":
        assert len(a.events)==len(b.events)==1 and not b.left_s.any()
        assert np.isinf(b.poll.next_trigger_m)
    if kind!="original":
        assert a.discovered.all() and b.discovered.all() and len(a.events)==1
    delta=CFG.query_w*(b.query_s-a.query_s)+CFG.rx_w*(b.rx_s-a.rx_s)
    assert abs(a.remaining-b.remaining-delta)<1e-7
    return dict(seed=seed,case=kind,old_queries=len(a.events),new_queries=len(b.events),
                old_busy=a.query_s,new_busy=b.query_s,old_rx=a.rx_s,new_rx=b.rx_s,
                old_done=int((a.discovered&(a.left_s==0)).sum()),
                new_done=int((b.discovered&(b.left_s==0)).sum()),
                repeated_active=b.repeated_active,extra_energy_j=a.remaining-b.remaining,
                distance_m=a.poll.distance_m)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    rows=[trial(21000,"light")]
    for seed in range(21000,21050):
        rows.extend(trial(seed,k) for k in ("original","stress"))
    write_table(OUT/"paired.csv",rows)
    stress=[r for r in rows if r["case"]=="stress"]
    summary={k:float(np.mean([r[k] for r in stress])) for k in stress[0] if k not in ("case","seed")}
    summary["fewer"]=sum(r["new_done"]<r["old_done"] for r in stress)
    print(summary)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
