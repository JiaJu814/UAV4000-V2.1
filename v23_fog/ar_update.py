"""History-aware critic and conditional PPO. Independent of the E15 optimizer."""
import math
import torch
from .context import distribution
from .encoder import Batch
from .policy import Policy,log_prob
from .update import Update


class ARPolicy(Policy):
    def __init__(self):
        super().__init__()
        self.history=torch.nn.Linear(3,1,bias=False)
        torch.nn.init.zeros_(self.history.weight)

    def value_with_history(self,base,z,reset):
        valid=(~reset).to(z.dtype)[:,None]
        features=torch.cat((valid*z,valid),dim=-1)
        return base+self.history(features).squeeze(-1)


class ARUpdate(Update):
    policy_cls=ARPolicy
    schema="D04/ar-update/1"

    def __init__(self,seed,rho,device="cpu"):
        if not 0<=rho<1:
            raise ValueError("bad correlation")
        self.rho=rho
        self.model=self.policy_cls().to(device)
        self.opt=torch.optim.Adam(self.model.parameters(),lr=.0003)
        self.rng=torch.Generator().manual_seed(seed)
        self.cursor=0
        self.order=torch.empty((0,0),dtype=torch.long)
        self.data=()

    def begin_roll(self,x,previous,reset,z,old,adv,target,size,epochs):
        prior,latent=previous
        if (latent.shape!=z.shape or reset.dtype!=torch.bool or reset.shape!=old.shape
                or any(a.shape!=b.shape for a,b in zip(x,prior))):
            raise ValueError("invalid history")
        self.begin((*x,*prior,latent,reset),z,old,adv,target,size,epochs)

    def step(self):
        if self.cursor>=len(self.order):
            raise StopIteration
        ids=self.order[self.cursor]
        a,b,c,d,e,f,prior,reset,z,old,adv,target=(x[ids] for x in self.data)
        mu,ls,base=distribution(self.model,Batch(a,b,c),(Batch(d,e,f),prior),reset,self.rho)
        value=self.model.value_with_history(base,prior,reset)
        ratio=(log_prob(mu,ls,z)-old).exp()
        policy=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
        entropy=(ls+.5*math.log(2*math.pi*math.e)).sum(-1).mean()
        loss=policy+.5*(value-target).square().mean()-.01*entropy
        if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
            raise ValueError("nonfinite conditional objective")
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5,error_if_nonfinite=True)
        self.opt.step()
        self.cursor+=1
        return float(loss.detach()),float(norm)

    def snapshot(self):
        return dict(super().snapshot(),schema=self.schema,rho=self.rho)

    @classmethod
    def restore(cls,s,*,rho,device="cpu"):
        if s["schema"]!=cls.schema or rho!=s["rho"]:
            raise ValueError("wrong AR update")
        order,data=s["order"],s["data"]
        if (len(data)!=12 or order.ndim!=2 or not order.numel() or order.dtype!=torch.long
                or type(s["cursor"])!=int or not 0<=s["cursor"]<=len(order)):
            raise ValueError("update layout")
        n=len(data[0])
        if (not n or n%order.size(1) or order.numel()%n
                or not (order.reshape(-1,n).sort(1).values==torch.arange(n)).all()):
            raise ValueError("invalid permutation")
        shapes=[(11,),(20,22),(40,40)]*2+[(2,),(),(2,),(),(),()]
        for i,(arr,shape) in enumerate(zip(data,shapes)):
            dtype={2:torch.uint8,5:torch.uint8,7:torch.bool}.get(i,torch.float32)
            if arr.shape!=(n,*shape) or arr.dtype!=dtype or not torch.isfinite(arr).all():
                raise ValueError("bad sample")
        obj=cls(0,rho,device)
        obj.model.load_state_dict(s["model"])
        obj.opt.load_state_dict(s["adam"])
        obj.rng.set_state(s["rng"].cpu())
        obj.cursor,obj.order=s["cursor"],order.cpu()
        obj.data=tuple(x.to(device) for x in data)
        return obj
