"""Local one-step repeat-action control at first contact."""
from .motion114 import OUT as PREV, run, np, direction
from .bearing113 import trajectory

OUT=PREV.parent/"E115_repeat"


def compare(r,nodes,p,a,hits):
    records=[(t,n) for t,n,prev,w in hits if direction(prev,w) is not None]
    counts=dict(n=len(records),actual=0,repeat=0,actual_only=0,repeat_only=0,gain_m=0.,abs_m=0.)
    v=np.zeros(2)
    times={t for t,_ in records}
    for i in range(max(times,default=-1)+1):
        _,path,new,_=trajectory(p[i],v,a[i])
        assert np.linalg.norm(path[-1]-p[i+1])<1e-6
        if i in times:
            _,alt,_,_=trajectory(p[i],v,a[i-1])
            for t,n in records:
                if i!=t:
                    continue
                d=np.linalg.norm(p[t]-nodes[n])
                actual=d-np.linalg.norm(p[t+1]-nodes[n])
                repeat=d-np.linalg.norm(alt[-1]-nodes[n])
                counts["actual"]+=int(actual>1e-7)
                counts["repeat"]+=int(repeat>1e-7)
                counts["actual_only"]+=int(actual>1e-7>=repeat)
                counts["repeat_only"]+=int(repeat>1e-7>=actual)
                counts["gain_m"]+=actual-repeat
                counts["abs_m"]+=abs(actual-repeat)
        v=new
    return dict(seed=r["seed"],arm=r["arm"],sigma=r["sigma"],**counts)


if __name__=="__main__":
    run(OUT,compare)
