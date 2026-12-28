"""Split own telemetry without changing observation, weights or control."""
from .terms122 import OUT as PREV, evaluate, torch, queue, table, save

OUT=PREV.parent/"E123_own"
OWN=dict(xy=slice(0,2),velocity=slice(2,4),energy=slice(4,5),time=slice(5,6),
         polling=slice(6,9),origin=slice(9,11))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        rows=evaluate("persistent",OWN)
    for r,b in zip(rows,table(PREV),strict=True):
        assert all(r[k]==int(b[k]) for k in ("seed","axis","n"))
        assert abs(sum(r[k] for k in OWN)-float(b["own"]))<1e-3
        assert all(abs(r[k]-float(b[k]))<1e-3 for k in ("node","grid","bias","last","total"))
    save(rows,OUT)
