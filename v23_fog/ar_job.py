"""D04 correlated rollout adapter. Uses the existing local queue checkpoint boundary."""
from dataclasses import dataclass
import torch
from .context import Context
from .ar_update import ARUpdate
from .encoder import Batch,pack
from .job import Flights,RadioJob,finish
from .public import observe
from .update import gae


class ARLearner:
    update_cls=ARUpdate
    parts=("actor",)

    def __init__(self,job):
        self.job=job
        self.cfg=job.cfg.network.schedule
        torch.manual_seed(job.seed)
        self.u=self.update_cls(job.seed,job.rho,job.device)
        self.actor=self.u.model
        self.ctx=Context(job.rho,job.seed,job.device)
        self.pending=[]
        self.updates=0

    def snapshot(self):
        return dict(weights=self.actor.state_dict(),opt=self.u.opt.state_dict(),
                    shuffle=self.u.rng.get_state(),context=self.ctx.snapshot(),
                    updates=self.updates,pending=self.pending)

    def restore(self,s,steps):
        expected=steps//2000*100 if self.job.optimize else 0
        if (steps%16 or len(s["pending"])*16!=steps%2000 or s["updates"]!=expected
                or any(len(row)!=14 for row in s["pending"])):
            raise ValueError("roll cursor")
        self.actor.load_state_dict(s["weights"])
        self.u.opt.load_state_dict(s["opt"])
        self.u.rng.set_state(s["shuffle"])
        self.ctx.restore(s["context"],16)
        self.pending=[tuple(t.to(self.job.device) for t in row) for row in s["pending"]]
        self.updates=expected

    def learn(self,frames):
        if len(self.pending)<125:
            return None
        a,b,c,d,e,f,prior,reset,z,lp,v,r,t,h=map(torch.stack,zip(*self.pending))
        with torch.no_grad():
            base=self.actor(pack(frames,self.job.device))[2]
            last=self.actor.value_with_history(base,z[-1],t[-1]|h[-1])
        adv,target=gae(r,torch.cat([v,last[None]]),t,h)
        done=t|h
        if not torch.isfinite(adv).all() or not torch.allclose(target[done],r[done],atol=1e-5,rtol=0):
            raise ValueError("GAE boundary")
        self.pending.clear()
        if not self.job.optimize:
            return None
        def batch(*cols):
            return Batch(*(x.flatten(0,1) for x in cols))
        self.u.begin_roll(batch(a,b,c),(batch(d,e,f),prior.flatten(0,1)),reset.flatten(),
                          z.flatten(0,1),lp.flatten(),adv.flatten(),target.flatten(),100,5)
        losses=[self.u.step()[0] for _ in range(len(self.u.order))]
        self.updates+=len(losses)
        return dict(loss=sum(losses)/len(losses))


class ARFlights(Flights):
    def tick(self,l,steps):
        x=pack([observe(e) for e in self.envs],l.job.device)
        reset=torch.tensor([e.steps==0 for e in self.envs],device=l.job.device)
        prev=l.ctx.previous
        action,z,p,base=l.ctx.sample(l.actor,x,reset)
        before,prior=prev or (x,torch.zeros_like(z))
        with torch.no_grad():
            v=l.actor.value_with_history(base,prior,reset)
        frames,r,t,h=map(list,zip(*(e.step(a) for e,a in zip(self.lanes,action.cpu().numpy()))))
        self.last=(*x,*before,prior,reset,z,p,v,*(torch.tensor(y,device=l.job.device) for y in (r,t,h)))
        l.pending.append(self.last)
        rows=[]
        for i,e in enumerate(self.envs):
            self.total[i]+=r[i]
            if e.done:
                rows.append(dict(finish(e,self.total[i]),lane=i))
        for i,m in self.pool.assign(row["lane"] for row in rows).items():
            frames[i]=self.lanes[i].reset(seed=m)
            self.total[i]=0.
        return l.learn(frames),rows


@dataclass(frozen=True)
class ARJob(RadioJob):
    rho: float=.85
    optimize: bool=False

    def identity(self):
        return dict(super().identity(),schema="D04/ar-flight/1",rho=self.rho,
                    optimize=self.optimize,history="latent+valid")

    def components(self):
        if not self.quick or self.device!="cuda" or self.lanes!=16 or self.algo!="PPO":
            raise ValueError("unsupported pilot")
        return ARFlights(self),ARLearner(self)
