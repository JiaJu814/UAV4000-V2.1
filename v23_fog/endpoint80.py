"""Decompose policy means at the northeast corner."""
from .swap76 import OUT as PREV, torch, replay, queue, audit_e65, audit_e73, csv, np

OUT=PREV.parent/"E80_endpoint"


def measure(model,x):
    h=model.trunk(x)
    far=model.far(h)
    dot=h.double()@model.far.weight.double().T
    bias=model.far.bias.expand_as(far)
    torch.testing.assert_close(dot+bias,far.double(),atol=1e-6,rtol=1e-5)
    values=dict(g=x.own[:,:2],m=model(x)[0],f=far,d=dot,b=bias,n=model.mean(h))
    return {k+axis:v[:,i].cpu().numpy() for k,v in values.items()
            for i,axis in enumerate(("x","y"))}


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
                    if r["corner"]:
                        for axis in ("x","y"):
                            assert r["g"+axis]==1 and r["m"+axis]==r["f"+axis]
                    for k in ("m","d","b","n"):
                        low=min(r[k+"x"],r[k+"y"])
                        r[k+"out"]=int(low>0)
                        r[k+"in"]=int(low<0)
                for final in (False,True):
                    sub=[r for r in group if r["corner"] and (not final or r["t"]==599)]
                    print(arm,src.BASE.name,final,len(sub),[sum(r[k] for r in sub)
                          for k in ("mout","dout","bout","nout")],flush=True)
                rows.extend(group)
    assert len(rows)==1000
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
