"""Evaluate residual direction on unchanged observed paths."""
from .factor68 import ARMS, BASE, DOC, read, weight_hash, csv, np, models, INIT
from .job import pack, PublicEnv
from .ar_live import torch, queue

OUT=DOC.parent/"E69_center"


def centered(x,initial,model):
    return (model(x)[0]-initial(x)[0]).tanh()


@torch.no_grad()
def run(arm):
    initial,model,h=models(arm)
    with np.load(BASE/arm/"replay65.npz") as d:
        pos,actions=d["pos"],d["actions"]
    assert pos.shape==(50,601,2) and actions.shape==(50,600,2)
    assert np.isfinite(pos).all() and np.isfinite(actions).all()
    envs=[PublicEnv(split="dev") for _ in range(50)]
    frames=[e.reset(seed=23000+i) for i,e in enumerate(envs)]
    residual=np.empty_like(actions)
    for t in range(600):
        x=pack(frames,"cuda")
        a=model.act(x)[0].cpu().numpy()
        assert np.array_equal(a,actions[:,t])
        residual[:,t]=centered(x,initial,model).cpu().numpy()
        for i,e in enumerate(envs):
            assert np.array_equal(e._plant.pos,pos[i,t])
            frames[i],_,term,trunc=e.step(a[i])
            assert (term or trunc)==(t==599) and np.array_equal(e._plant.pos,pos[i,t+1])
    assert weight_hash(model)==h and weight_hash(initial)==INIT and np.isfinite(residual).all()
    rows=[]
    for i,p in enumerate(pos):
        north=p[:-1,1]>=3995
        assert north.any() and not north[0]
        for name,mask in (("start",np.arange(600)==0),("before",north.cumsum()==0),("near",north)):
            old=actions[i,mask,1]
            y=residual[i,mask,1]
            flip=(old>0)&(y<0)
            rows.append(dict(seed=23000+i,arm=arm,zone=name,n=len(y),old=int((old>0).sum()),
                             up=int((y>0).sum()),flip=int(flip.sum()),majority=int(flip.mean()>.5),
                             up_rate=(y>0).mean(),flip_rate=flip.mean(),mean_y=y.mean()))
    for zone in ("start","before","near"):
        sub=[r for r in rows if r["zone"]==zone]
        print(arm,zone,[sum(r[k] for r in sub) for k in ("n","old","up","flip","majority")],
              [round(float(np.mean([r[k] for r in sub])),6) for k in ("up_rate","flip_rate","mean_y")],flush=True)
    return rows


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with queue.exclusive():
        rows=[r for arm in ARMS for r in run(arm)]
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
