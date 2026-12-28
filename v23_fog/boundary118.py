"""Timing audit before and after first public response, E85 zero noise."""
from .closed117 import OUT as PREV, BASE, CACHE, np, queue, save, trajectory
from .bearing113 import windows, read
from v22_fog.polling import in_lens

OUT=PREV.parent/"E118_boundary"


def paths():
    refs=read(PREV)
    for arm in ("independent","persistent"):
        with np.load(BASE/arm/"replay83.npz") as f:
            nodes=f["nodes"]
        with np.load(CACHE/arm/"sigma0.npz") as f:
            pos,a=f["pos"],f["actions"]
        group=[r for r in refs if r["arm"]==arm]
        assert len(group)==50
        for i,r in enumerate(group):
            assert int(r["seed"])==23000+i
            yield r,nodes[i],pos[i],a[i]


def audit(r,nodes,p,a):
    first=next((t+1 for t,_,w in windows(a) if t<len(a) and
                in_lens(nodes,w.q_start,w.q_end,600.).any()),0)
    assert first==int(r["first"])
    split=first-1 if first else len(a)
    v=np.zeros(2)
    walls=[]
    far=near=0
    for t,u in enumerate(a,1):
        _,path,v,hit=trajectory(p[t-1],v,u)
        assert np.array_equal(path[-1],p[t])
        if hit:
            walls.append(t)
            high=(path[1:]==4000).any()
            low=(path[1:]==0).any()
            assert high!=low
            far+=int(high)
            near+=int(low)
    assert len(walls)==int(r["wall0"])
    before=sum(t<=split for t in walls)
    return dict(seed=r["seed"],arm=r["arm"],first=first,pre_steps=split,
                pre_x=p[split,0],pre_y=p[split,1],pre_gain=p[split].max(),
                post_gain=p[-1].max()-p[split].max() if first else "",
                wall_first=walls[0] if walls else 0,wall_pre=before,wall_post=len(walls)-before,
                far=far,near=near)


if __name__=="__main__":
    with queue.exclusive():
        rows=[audit(*case) for case in paths()]
    for arm in ("independent","persistent"):
        group=[r for r in rows if r["arm"]==arm]
        hit=[r for r in group if r["first"]]
        print(arm,len(hit),sum(r["wall_first"]>0 for r in group),
              sum(r["wall_pre"]>0 for r in group),sum(min(r["pre_x"],r["pre_y"])>0 for r in hit))
        for k in ("pre_x","pre_y","pre_gain","post_gain","wall_pre","wall_post","far","near"):
            print(k,sum(r[k] for r in group if r[k]!=""),np.median([r[k] for r in hit]))
    save(rows,OUT)
