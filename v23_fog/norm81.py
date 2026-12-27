"""Measure the local effect of parameter-free pre-tanh normalization."""
from .swap76 import OUT as PREV, torch, replay, queue, audit_e65, audit_e73, csv, np

OUT=PREV.parent/"E81_norm"


def measure(model,x):
    enc,linear,_=model.trunk
    y=x._replace(nodes=x.nodes.roll(1,0))
    z=linear(enc(x))
    other=linear(enc(y))
    d=dict(nodes=(x.nodes-y.nodes).flatten(1).double().norm(dim=1))
    for k in ("","c"):
        def head(v):
            if k:
                v=torch.nn.functional.layer_norm(v,(128,),eps=1e-5)
            h=v.tanh()
            return h,torch.lerp(model.mean(h),model.far(h),x.own[:,:2])
        h,mu=head(z)
        if not k:
            assert torch.equal(mu,model(x)[0])
            assert torch.equal(head(other)[1],model(y)[0])
        d[k+"sat"]=(h.abs()>=.99).double().mean(1)
        d[k+"response"]=(mu-head(other)[1]).double().norm(dim=1)
        d[k+"x"],d[k+"y"]=mu.T
    return {k:v.cpu().numpy() for k,v in d.items()}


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
                changed=[r for r in group if r["nodes"]>0]
                print(len(changed),[float(np.mean([r[k] for r in changed]))
                      for k in ("sat","csat","response","cresponse")])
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
