"""Evaluate action signs on the original northeast corner states."""
from .swap76 import OUT as PREV, torch, replay, queue, audit_e65, audit_e73, csv, np

OUT=PREV.parent/"E79_direction"


def measure(model,x):
    enc,linear,_=model.trunk
    blank=enc.grid(torch.zeros_like(x.coverage[:,None],dtype=torch.float32))
    f=enc(x)
    h=linear(torch.cat((f[:,:75],f[:,75:]-blank),1)).tanh()
    a=torch.lerp(model.mean(h),model.far(h),x.own[:,:2]).tanh()
    b=model.act(x)[0]
    return dict(x=b[:,0].cpu().numpy(),y=b[:,1].cpu().numpy(),
                cx=a[:,0].cpu().numpy(),cy=a[:,1].cpu().numpy())


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows=[]
    with queue.exclusive():
        for arm in audit_e65.ARMS:
            for src in (audit_e65,audit_e73):
                group=replay(src,arm,measure)
                with np.load(src.BASE/arm/("replay"+src.BASE.name[1:]+".npz")) as f:
                    p=f["pos"]
                for r in group:
                    r["corner"]=int((p[r["seed"]-23000,r["t"]]==4000).all())
                    for k in ("","c"):
                        low=min(r[k+"x"],r[k+"y"])
                        r[k+"out"]=int(low>0)
                        r[k+"in"]=int(low<0)
                for final in (False,True):
                    sub=[r for r in group if r["corner"] and (not final or r["t"]==599)]
                    print(arm,src.BASE.name,final,len(sub),[sum(r[k] for r in sub)
                          for k in ("out","in","cout","cin")],flush=True)
                rows.extend(group)
    assert len(rows)==1000
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
