"""Suppress explicit packet data at inference only."""
from .closed117 import evaluate, torch, queue, save, ARMS, np
from .boundary118 import OUT as PREV,read

OUT=PREV.parent/"E119_blind"


class NoPackets:
    def __init__(self):
        self.first=np.zeros(50,int)

    def __call__(self,i,t,f):
        if not self.first[i] and f.radio[:,:,4].any():
            self.first[i]=t+1
        if not self.first[i]:
            assert not f.service.any()
        return f._replace(radio=np.zeros_like(f.radio),service=np.zeros_like(f.service))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        rows=[r for arm in ARMS for r in evaluate(arm,NoPackets)]
    for r,b in zip(rows,read(PREV),strict=True):
        assert r["arm"]==b["arm"] and r["seed"]==int(b["seed"]) and r["first"]==int(b["first"])
        assert r["wall0"]==int(b["far"])+int(b["near"])
    for arm in ARMS:
        group=[r for r in rows if r["arm"]==arm]
        print(arm,sum(r["wall1"]>0 for r in group),min(r["wall1"] for r in group),max(r["wall1"] for r in group))
    save(rows,OUT)
