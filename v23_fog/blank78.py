"""Separate the zero-input grid code from variation due to visits."""
from .swap76 import OUT as PREV, torch, run

OUT=PREV.parent/"E78_blank"


def measure(model,x):
    enc,linear,_=model.trunk
    blank=enc.grid(torch.zeros_like(x.coverage[:,None],dtype=torch.float32))
    features=enc(x)
    pool=features[:,11:75]
    d=dict(nodes=(x.nodes-x.nodes.roll(1,0)).flatten(1).double().norm(dim=1))
    for name,grid in (("original",features[:,75:]),("blank",blank),("centered",features[:,75:]-blank)):
        def evaluate(p):
            h=linear(torch.cat((x.own,p,grid),1)).tanh()
            return h,torch.lerp(model.mean(h),model.far(h),x.own[:,:2])
        h,mu=evaluate(pool)
        if name=="original":
            assert torch.equal(mu,model(x)[0])
        d[name+"_sat"]=(h.abs()>=.99).double().mean(1)
        d[name+"_response"]=(mu-evaluate(pool.roll(1,0))[1]).double().norm(dim=1)
    return {k:v.cpu().numpy() for k,v in d.items()}


if __name__=="__main__":
    run(measure,OUT)
