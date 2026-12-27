"""Conditional AR(1) Gaussian likelihood for offline D04 verification."""
import math
import torch
from .policy import log_prob


def conditional(mu,ls,z,reset,rho,previous=None):
    """Time-major [T,2]. previous=(mu,log_std,z) for the preceding frame."""
    if (mu.ndim!=2 or mu.shape[1]!=2 or len(mu)==0 or z.shape!=mu.shape
            or ls.shape!=mu.shape or reset.shape!=(len(mu),) or reset.dtype!=torch.bool
            or not 0<=rho<1 or z.requires_grad):
        raise ValueError("invalid likelihood inputs")
    if previous is None:
        if not reset[0]:
            raise ValueError("missing history")
        first=torch.zeros_like(mu[0])
    else:
        m,s,a=previous
        if a.requires_grad or any(x.shape!=(2,) for x in previous):
            raise ValueError("invalid history")
        first=(a-m)*(-s).exp()
    prior=torch.cat((first[None],(z[:-1]-mu[:-1])*(-ls[:-1]).exp()))
    coeff=(~reset[:,None]).to(mu.dtype)*rho
    mean=mu+ls.exp()*coeff*prior
    scale=ls+.5*torch.log1p(-coeff.square())
    out=log_prob(mean,scale,z)
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite likelihood")
    return out
