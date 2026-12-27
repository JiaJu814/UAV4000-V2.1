"""One-step proxy only, not a navigation return estimate."""
from pathlib import Path
import numpy as np
import torch
from .ablation import save
from .context import distribution
from .encoder import Batch
from .policy import Policy
from .test_context import frames


def expectation(mean,scale,n):
    x,w=np.polynomial.hermite.hermgauss(n)
    return np.tanh(mean[:,None]+np.sqrt(2)*scale[:,None]*x)@w/np.sqrt(np.pi)


@torch.no_grad()
def run():
    torch.manual_seed(42)
    model=Policy()
    frame,_=next(frames())
    x=Batch(*(a[:1].repeat(2,*([1]*(a.ndim-1))) for a in frame))
    one=Batch(*(a[:1] for a in x))
    mu,ls,_=model(one)
    z=mu+ls.exp()*torch.tensor([[-1.,0.],[1.,0.]])
    rows=[]
    for rho in (0.,.85):
        for reset in (False,True):
            outputs=[distribution(model,one,(one,a[None]),torch.tensor([reset]),rho) for a in z]
            m,s,v=map(torch.cat,zip(*outputs))
            if not torch.equal(v[0],v[1]):
                raise ValueError("current-only value changed")
            args=m[:,0].double().numpy(),s[:,0].exp().double().numpy()
            a=expectation(*args,64)
            b=expectation(*args,128)
            err=float(abs(a-b).max())
            gap=float(b[1]-b[0])
            if not err<=1e-8 or ((reset or not rho) and not abs(gap)<=1e-8):
                raise ValueError("quadrature or reset")
            rows.append(dict(seed=42,rho=rho,reset=int(reset),minus=b[0],plus=b[1],
                             gap=gap,excess=float(b.var()),error=err))
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    data=run()
    print(data)
    save(Path("experiments/V2.3/E32_history_value"),data)
