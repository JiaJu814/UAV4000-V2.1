"""Public D04 stochastic policy. Latent and action are distinct PPO fields."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .encoder import Encoder


def log_prob(mu, log_std, z):
    if z.shape!=mu.shape or z.shape[-1]!=2:
        raise ValueError("expected matching action pairs")
    density=-.5*((z-mu)*torch.exp(-log_std)).square()-log_std-.5*math.log(2*math.pi)
    jac=2*(math.log(2.)-z-F.softplus(-2*z))
    return (density-jac).sum(-1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=nn.Sequential(Encoder(),nn.Linear(139,128),nn.Tanh())
        self.mean=nn.Linear(128,2)
        self.value=nn.Linear(128,1)
        self.log_std=nn.Parameter(torch.full((2,),-1.2))

    def forward(self,x):
        h=self.trunk(x)
        return self.mean(h),self.log_std.clamp(-3.,1.),self.value(h).squeeze(-1)

    @torch.no_grad()
    def act(self,x,*,generator=None):
        mu,ls,v=self(x)
        z=mu if generator is None else mu+ls.exp()*torch.randn(
            mu.shape,device=mu.device,dtype=mu.dtype,generator=generator)
        return z.tanh(),z,log_prob(mu,ls,z),v

    def evaluate(self,x,z):
        mu,ls,v=self(x)
        entropy=(ls+.5*math.log(2*math.pi*math.e)).sum()
        return log_prob(mu,ls,z),v,entropy
