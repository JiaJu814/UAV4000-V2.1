"""Disarm further waits after a stalled ACK until a public increment."""
from .cost107 import paired, OUT as PREV, np, csv
from .hold106 import hold
from .cluster105 import evaluate

OUT=PREV.parent/"E108_progress"


class Progress:
    def __call__(self,frame,j,holds):
        ack=frame.service[:,1]
        if j==0:
            self.blocked=False
        elif np.any(ack>self.last):
            self.blocked=False
        elif self.waited:
            self.blocked=True
        self.last=ack.copy()
        self.waited=not self.blocked and hold(frame,j,holds)
        return self.waited


if __name__=="__main__":
    sub=OUT/"synthetic"
    sub.mkdir(exist_ok=True)
    evaluate(sub,Progress())
    with (sub/"pairs.csv").open(encoding="utf-8-sig") as f:
        stress=list(csv.DictReader(f))
    with (PREV.parent/"E106_hold/pairs.csv").open(encoding="utf-8-sig") as f:
        print("same stress results",stress==list(csv.DictReader(f)))
    paired(OUT,Progress())
