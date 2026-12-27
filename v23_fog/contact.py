"""Two selected E52 exceptions. Geometric seconds include query time."""
from uav_cont.geometry import trajectory,serve
from .reflection import BASE, OUT as SRC, PublicEnv, csv, np

OUT=SRC.parent/"E53_contact"
CASES=[("independent","latched",23037,6),("persistent","none",23034,3)]


def review(arm,mode,seed,node,exp,ref):
    with np.load(BASE.parent/exp/f"{arm}-{mode}.npz") as f:
        data={k:f[k][seed-23000] for k in f.files}
    j=node-1
    e=PublicEnv(split="dev")
    e.reset(seed=seed)
    p=e._plant
    assert np.array_equal(p._targets,data["nodes"]) and np.array_equal(p._required_s,data["left"][0])
    inside=0.
    polls=[]
    replies=[]
    service=[]
    for t,a in enumerate(data["actions"],1):
        times,path,_,_=trajectory(p.pos,p.vel,a,2.5,20.,2.)
        inside+=serve(times,path,p._targets[j:j+1],600.,np.array([10.]))
        old=p.radio.last
        _,_,term,trunc=e.step(a)
        assert np.array_equal(p.pos,data["pos"][t]) and (term or trunc)==(t==600)
        assert np.array_equal(np.where(p.discovered,p.left_s,p._required_s),data["left"][t])
        if p.radio.last!=old:
            polls.append(t)
            if p.radio.history[j] and p.radio.history[j][-1].time_s==p.radio.last:
                replies.append(t)
        if data["left"][t,j]<data["left"][t-1,j]:
            service.append(t)
    need=data["left"][0,j]
    remain=data["left"][-1,j]
    assert remain==float(ref["old_left_s" if exp=="E47" else "new_left_s"])
    assert inside>=need-remain-1e-7
    return dict(arm=arm,mode=mode,seed=seed,node=node,source=exp,inside=inside,
                polls=len(polls),replies=len(replies),first=replies[0] if replies else "",
                start=service[0] if service else "",end=service[-1] if service else "",
                need=need,received=need-remain,remain=remain)


def main():
    with (BASE.parent/"E51"/"node_pairs.csv").open(encoding="utf-8-sig") as f:
        ref={(r["arm"],r["mode"],int(r["seed"]),int(r["node"])):r for r in csv.DictReader(f)}
    rows=[review(*case,exp,ref[case]) for case in CASES for exp in ("E47","E51")]
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
