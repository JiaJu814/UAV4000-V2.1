"""CUDA-size synthetic preflight; no map or simulator use."""
from pathlib import Path
from tempfile import TemporaryDirectory
from .live import cp,torch
from .ar_update import ARUpdate
from .context import Context
from .encoder import Batch
from .test_update import equal
from .ablation import save
from v22_fog.networks import weight_hash


def build(rho,update_cls=ARUpdate):
    torch.manual_seed(42)
    u=update_cls(42,rho,"cuda")
    h=weight_hash(u.model)
    ctx=Context(rho,42,"cuda")
    g=torch.Generator(device="cuda").manual_seed(42)
    data=[]
    for j in range(125):
        x=Batch(torch.rand(16,11,device="cuda",generator=g),
                torch.rand(16,20,22,device="cuda",generator=g),
                torch.randint(101,(16,40,40),device="cuda",generator=g,dtype=torch.uint8))
        reset=(torch.arange(16,device="cuda")==j-60)|(j==0)
        prev=ctx.previous or (x,torch.zeros(16,2,device="cuda"))
        _,z,lp,v=ctx.sample(u.model,x,reset)
        data.append((*x,*prev[0],prev[1],reset,z,lp,v))
    a,b,c,d,e,f,prior,reset,z,p,v=map(torch.cat,zip(*data))
    adv=torch.randn(2000,device="cuda",generator=g)
    u.begin_roll(Batch(a,b,c),(Batch(d,e,f),prior),reset,z,p,adv,v+adv,100,5)
    return u,ctx,h,x


def audit(rho,update_cls=ARUpdate):
    u,c,h,x=build(rho,update_cls)
    u.step()
    with TemporaryDirectory() as tmp:
        job=dict(schema=update_cls.schema,rho=rho,seed=42)
        cp.save(tmp,job,dict(update=u.snapshot(),context=c.snapshot()))
        state,_=cp.restore(tmp,job)
    b=update_cls.restore(state["update"],rho=rho,device="cuda")
    other=Context(rho,999,"cuda")
    other.restore(state["context"],16)
    rows=[]
    for j in range(2,101):
        loss,norm=u.step()
        test=b.step()
        if (test!=(loss,norm) or not equal(u.model.state_dict(),b.model.state_dict())
                or not equal(u.opt.state_dict(),b.opt.state_dict()) or b.cursor!=u.cursor):
            raise ValueError(("diverged",rho,j))
        rows.append(dict(seed=42,rho=rho,batch=j,loss=loss,norm=norm,matched=1))
    reset=torch.zeros(16,dtype=torch.bool,device="cuda")
    if (not equal(u.snapshot(),b.snapshot()) or weight_hash(u.model)==h
            or not equal(c.sample(u.model,x,reset),other.sample(b.model,x,reset))
            or not equal(c.snapshot(),other.snapshot())):
        raise ValueError("end state")
    if hasattr(u.model,"edge"):
        assert u.model.edge.detach().abs().sum()>0
    return h,rows


if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    h,a=audit(0.)
    k,b=audit(.85)
    if h!=k:
        raise ValueError("different initialization")
    save(Path("experiments/V2.3/E36_preflight"),a+b)
    print(h,len(a+b),a[-1],b[-1])
