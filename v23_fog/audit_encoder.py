from pathlib import Path
import torch
import numpy as np
from .encoder import pack,Encoder
from .public import PublicEnv
from .signal import SIGMAS
from .check_signal import write_table


@torch.no_grad()
def audit(model,seed,sigma):
    e=PublicEnv(sigma=sigma)
    e.reset(seed=seed)
    frames=[e.step(.84*np.array([np.cos(.35+j*.025),np.sin(.35+j*.025)]))[0]
            for j in range(120)]
    x=model(pack(frames))
    y=model(pack([f._replace(radio=f.radio[::-1],service=f.service[::-1]) for f in frames]))
    delta=float((x-y).abs().max())
    if not delta<=1e-6:
        raise ValueError((seed,sigma,delta))
    return dict(seed=seed,sigma=sigma,steps=len(x),width=x.shape[1],error=delta,
                seen=int((frames[-1].service[:,0]>0).sum()))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model=Encoder().eval()
    rows=[audit(model,i,s) for i in range(21000,21005) for s in SIGMAS]
    write_table(Path("experiments/V2.3/E10_encoder/maps.csv"),rows)
    print(max(r["error"] for r in rows))
