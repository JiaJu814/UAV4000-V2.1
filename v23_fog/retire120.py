"""Expose pending rows only. Hidden state is used for separate auditing only."""
from .blind119 import OUT as PREV, evaluate, torch, queue, save, ARMS, np, read

OUT=PREV.parent/"E120_retire"


class Pending:
    def __init__(self):
        self.first=np.zeros(50,int)
        self.early=np.zeros(50,int)
        self.peak=np.zeros(50)

    def __call__(self,i,t,f):
        demand,ack=f.service.T
        drop=(demand>0)&(ack>=demand)
        if not self.first[i] and drop.any():
            self.first[i]=t+1
        radio,service=f.radio.copy(),f.service.copy()
        radio[drop]=0
        service[drop]=0
        return f._replace(radio=radio,service=service)

    def audit(self,envs,masked):
        for i,(e,m) in enumerate(zip(envs,masked,strict=True)):
            p=e._plant
            hidden=(m.service[:,0]==0)&p.discovered&(p.left_s>0)
            if hidden.any():
                self.early[i]+=int(hidden.sum())
                self.peak[i]=max(self.peak[i],p.left_s[hidden].max())


def compare(out,rule):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            mask=rule()
            group=evaluate(arm,lambda:mask)
            for i,r in enumerate(group):
                r.update(early=mask.early[i],peak_remaining_s=mask.peak[i])
            print(arm,mask.early.sum(),mask.peak.max(),sum(r["wall1"]>0 for r in group))
            rows.extend(group)
    for r,b in zip(rows,read(PREV),strict=True):
        assert all(str(r[k])==b[k] for k in ("seed","arm","wall0","found0","done0","win0"))
        r.update(blind_wall=int(b["wall1"]),blind_done=int(b["done1"]))
    save(rows,out)


if __name__=="__main__":
    compare(OUT,Pending)
