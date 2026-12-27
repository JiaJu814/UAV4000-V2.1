"""AR policy state stores public observations and latent actions, never stale residuals."""
import torch
from .encoder import Batch
from .policy import log_prob


def distribution(model,frame,previous,reset,rho):
    mu,ls,v=model(frame)
    if (not 0<=rho<1 or reset.shape!=mu.shape[:-1] or reset.dtype!=torch.bool
            or reset.device!=mu.device):
        raise ValueError("invalid reset or correlation")
    if previous is None:
        if not reset.all():
            raise ValueError("missing required public history")
        return mu,ls.expand_as(mu),v
    old,z=previous
    if (z.shape!=mu.shape or z.requires_grad or any(x.shape!=y.shape for x,y in zip(old,frame))
            or not torch.isfinite(z).all()):
        raise ValueError("bad previous frame")
    m,s,_=model(old)
    prior=(z-m)*(-s).exp()
    coeff=(~reset[:,None]).to(mu.dtype)*rho
    return mu+ls.exp()*coeff*prior,ls+.5*torch.log1p(-coeff.square()),v


class Context:
    def __init__(self,rho,seed,device="cpu"):
        if not 0<=rho<1:
            raise ValueError("invalid correlation")
        self.rho=rho
        self.rng=torch.Generator(device=device).manual_seed(seed)
        self.previous=None

    @torch.no_grad()
    def sample(self,model,x,reset):
        mu,ls,v=distribution(model,x,self.previous,reset,self.rho)
        z=mu+ls.exp()*torch.randn(mu.shape,generator=self.rng,device=mu.device,dtype=mu.dtype)
        lp=log_prob(mu,ls,z)
        if not all(torch.isfinite(a).all() for a in (z,lp,v)):
            raise ValueError("nonfinite sample")
        self.previous=Batch(*(a.detach().clone() for a in x)),z.clone()
        return z.tanh(),z,lp,v

    def snapshot(self):
        if self.previous is None:
            raise ValueError("no history")
        x,z=self.previous
        return dict(schema="D04/context/1",rho=self.rho,frame=tuple(a.clone() for a in x),
                    z=z.clone(),rng=self.rng.get_state())

    def restore(self,s,lanes):
        if s["schema"]!="D04/context/1" or s["rho"]!=self.rho:
            raise ValueError("context identity")
        x=Batch(*s["frame"])
        z=s["z"]
        for a,shape,dtype in zip((*x,z),((11,),(20,22),(40,40),(2,)),
                                 (torch.float32,torch.float32,torch.uint8,torch.float32)):
            if a.shape!=(lanes,*shape) or a.dtype!=dtype or not torch.isfinite(a).all():
                raise ValueError("bad state layout")
        self.rng.set_state(s["rng"].cpu())
        self.previous=Batch(*(a.to(self.rng.device).clone() for a in x)),z.to(self.rng.device).clone()
