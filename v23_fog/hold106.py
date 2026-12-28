"""Bounded dwell at intermediate stationary waypoints using only public ACKs."""
from .cluster105 import evaluate, OUT as PREV, np

OUT=PREV.parent/"E106_hold"


def hold(frame,j,holds):
    if not 0<j<556 or holds>=40 or np.linalg.norm(frame.own[2:4])>1e-6:
        return False
    return bool(np.any(frame.service[:,0]>frame.service[:,1]))


if __name__=="__main__":
    evaluate(OUT,hold)
