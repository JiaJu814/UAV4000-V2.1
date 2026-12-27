"""D04 public PPO integration with the existing scheduler."""
import torch
from v22_fog.runner import Job
from v22_fog.maps import TrainingPool, MapRegistry, seed_range
from v22_fog.metrics import summarize
from v22_fog.networks import weight_hash
from .encoder import pack, Batch
from .public import PublicEnv, observe
from .checkpoint import snapshot, _hydrate, identity
from .update import Update, gae


def finish(e,total):
    info=e._info(e.visible())
    full=info["collected_nodes"]==20
    return dict(info,full=full,failure=None if info["success"] else
                ("not_found_all" if info["found_nodes"]<20 else "incomplete_service" if not full else "no_return"),
                service_fraction=e.rx_s/float(e._required_s.sum()),discovery=info["found_nodes"]/20,
                coverage=e.covered_cells/160000,approach_m=0.,approach_s=0.,r_train=total,
                map_hashes=e.registry.manifest[e.map_seed]._asdict())


class Learner:
    parts=("actor",)
    def __init__(self,job):
        torch.manual_seed(job.seed)
        self.cfg=job.cfg.network.schedule
        self.u=Update(job.seed)
        self.actor=self.u.model.to(job.device)
        self.u.opt=torch.optim.Adam(self.actor.parameters(),lr=self.cfg.ppo_lr)
        self.g=torch.Generator(device=job.device).manual_seed(job.seed)
        self.updates=0
        self.pending=[]

    def snapshot(self):
        return dict(weights=self.actor.state_dict(),opt=self.u.opt.state_dict(),
                    shuffle=self.u.rng.get_state(),action=self.g.get_state(),
                    updates=self.updates,pending=self.pending)

    def restore(self,s,steps):
        if len(s["pending"])*16!=steps%2000 or s["updates"]!=steps//2000*100:
            raise ValueError("roll cursor")
        self.actor.load_state_dict(s["weights"])
        self.u.opt.load_state_dict(s["opt"])
        self.u.rng.set_state(s["shuffle"])
        self.g.set_state(s["action"])
        self.updates=s["updates"]
        self.pending=[tuple(x.cuda() for x in row) for row in s["pending"]]

    def learn(self,frames):
        if len(self.pending)<125:
            return None
        a,b,c,z,p,v,r,t,h=map(torch.stack,zip(*self.pending))
        with torch.no_grad():
            last=self.actor(pack(frames,"cuda"))[2]
        adv,target=gae(r,torch.cat([v,last[None]]),t,h)
        self.u.begin(Batch(*(x.flatten(0,1) for x in (a,b,c))),z.flatten(0,1),
                     p.flatten(),adv.flatten(),target.flatten(),100,5)
        vals=[self.u.step()[0] for _ in range(len(self.u.order))]
        self.updates+=len(vals)
        self.pending.clear()
        return dict(loss=sum(vals)/len(vals))


class Flights:
    def __init__(self,job):
        self.pool=TrainingPool(job.seed)
        self.registry=MapRegistry()
        self.lanes=[PublicEnv(split="train") for _ in range(job.lanes)]
        self.envs=[a._plant for a in self.lanes]
        self.total=[0.]*job.lanes
        for i,m in self.pool.assign(range(job.lanes)).items():
            self.envs[i].registry=self.registry
            self.lanes[i].reset(seed=m)

    def snapshot(self):
        return dict(count=self.pool.global_ep_idx,totals=self.total,
                    lanes=[(identity(e._plant),snapshot(e)) for e in self.lanes])

    def restore(self,s):
        if len(s["lanes"])!=16 or not 16<=s["count"]<=12016:
            raise ValueError("invalid lane count")
        for _ in range(s["count"]-16):
            self.registry.load(self.pool.assign([0])[0],"train")
        for a,(job,state) in zip(self.lanes,s["lanes"]):
            a.reset(seed=job["seed"])
            if job!=identity(a._plant):
                raise ValueError("flight identity")
            _hydrate(a,state,"queue")
        self.total=s["totals"]

    def tick(self,l,steps):
        x=pack([observe(e) for e in self.envs],"cuda")
        u,z,p,v=l.actor.act(x,generator=l.g)
        frames,r,t,h=map(list,zip(*(e.step(a) for e,a in zip(self.lanes,u.cpu().numpy()))))
        l.pending.append((*x,z,p,v,*(torch.tensor(b,device="cuda") for b in (r,t,h))))
        rows=[]
        for i,e in enumerate(self.envs):
            self.total[i]+=r[i]
            if e.done:
                rows.append(dict(finish(e,self.total[i]),lane=i))
        for i,m in self.pool.assign(row["lane"] for row in rows).items():
            frames[i]=self.lanes[i].reset(seed=m)
            self.total[i]=0.
        return l.learn(frames),rows


class RadioJob(Job):
    save_motion=True

    def identity(self):
        return dict(super().identity(),schema="D04/flight/1",sigma=0,query="fixed",encoder=139)

    def components(self):
        if not self.quick or self.lanes!=16 or self.device!="cuda" or self.algo!="PPO":
            raise ValueError("only CUDA pilot supported")
        return Flights(self),Learner(self)

    @torch.no_grad()
    def evaluate(self,l,flights,steps):
        envs=[]
        paths=[]
        for m in seed_range("dev"):
            e=PublicEnv(split="dev")
            e._plant.registry=flights.registry
            e.reset(seed=m)
            envs.append(e)
            paths.append([[0.,0.]])
        totals=[0.]*len(envs)
        while True:
            ids=[i for i,e in enumerate(envs) if not e._plant.done]
            if not ids:
                break
            x=pack([observe(envs[i]._plant) for i in ids],"cuda")
            for i,a in zip(ids,l.actor.act(x)[0].cpu().numpy()):
                totals[i]+=envs[i].step(a)[1]
                paths[i].append(envs[i]._plant.pos.tolist())
        rows=[dict(finish(e._plant,r),path_m=path) for e,r,path in zip(envs,totals,paths)]
        return dict(steps=steps,rows=rows,metrics=summarize(rows),actor_sha256=weight_hash(l.actor))
