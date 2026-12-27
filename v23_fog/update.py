"""D04 CPU PPO. Checkpoint only between minibatches."""
import torch
from .encoder import Batch
from .policy import Policy


@torch.no_grad()
def gae(r,v,term,trunc):
    if (r.ndim!=2 or v.shape!=(len(r)+1,r.size(1))
            or any(x.shape!=r.shape or x.dtype!=torch.bool for x in (term,trunc))
            or not torch.isfinite(r).all() or not torch.isfinite(v).all()):
        raise ValueError("invalid rollout")
    alive=~(term|trunc)
    delta=r+.99*alive*v[1:]-v[:-1]
    adv=torch.empty_like(delta)
    carry=0.
    for t in reversed(range(len(r))):
        carry=delta[t]+.99*.95*alive[t]*carry
        adv[t]=carry
    return adv,adv+v[:-1]


class Update:
    def __init__(self,seed):
        self.model=Policy()
        self.opt=torch.optim.Adam(self.model.parameters(),lr=.0003)
        self.rng=torch.Generator().manual_seed(seed)
        self.cursor=0
        self.order=torch.empty((0,0),dtype=torch.long)
        self.data=()

    def begin(self,x,z,old,adv,target,size,epochs):
        n=len(old)
        if (self.cursor!=len(self.order) or min(n,size,epochs)<1 or n%size
                or z.shape!=(n,2) or any(v.shape!=(n,) for v in (old,adv,target))
                or any(len(a)!=n or not torch.isfinite(a).all() for a in (*x,z,old,adv,target))):
            raise ValueError("invalid or unfinished update")
        norm=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
        self.data=tuple(v.detach().clone() for v in (*x,z,old,norm,target))
        self.order=torch.stack([torch.randperm(n,generator=self.rng) for _ in range(epochs)]).reshape(-1,size)
        self.cursor=0

    def step(self):
        if self.cursor>=len(self.order):
            raise StopIteration
        ids=self.order[self.cursor]
        a,b,c,z,old,adv,target=(x[ids] for x in self.data)
        lp,v,entropy=self.model.evaluate(Batch(a,b,c),z)
        ratio=(lp-old).exp()
        policy=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
        loss=policy+.5*(v-target).square().mean()-.01*entropy
        if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
            raise ValueError("nonfinite PPO")
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5,error_if_nonfinite=True)
        self.opt.step()
        self.cursor+=1
        return float(loss.detach()),float(norm)

    def snapshot(self):
        return dict(model=self.model.state_dict(),adam=self.opt.state_dict(),rng=self.rng.get_state(),
                    cursor=self.cursor,order=self.order,data=self.data)

    @classmethod
    def restore(cls,s):
        obj=cls(0)
        order,data=s["order"],s["data"]
        if (len(data)!=7 or order.ndim!=2 or order.dtype!=torch.long
                or not 0<=s["cursor"]<=len(order) or not order.numel()
                or not all(torch.isfinite(x).all() for x in data)):
            raise ValueError("bad update state")
        n=len(data[0])
        if (not n or n%order.size(1) or order.numel()%n
                or any(len(v)!=n for v in data)
                or not (order.reshape(-1,n).sort(1).values==torch.arange(n)).all()):
            raise ValueError("bad permutation")
        obj.model.load_state_dict(s["model"])
        obj.opt.load_state_dict(s["adam"])
        obj.rng.set_state(s["rng"])
        obj.cursor,obj.order,obj.data=s["cursor"],order,data
        return obj
