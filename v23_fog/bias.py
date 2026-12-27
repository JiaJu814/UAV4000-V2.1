"""Paired inference only. No gradients, no optimizer steps."""
from pathlib import Path
import csv
import json
import numpy as np
import torch
from .live import JOB,ROOT,KEY,cp
from .encoder import pack
from .public import PublicEnv
from v22_fog.networks import weight_hash


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    doc=Path("experiments/V2.3/E16_bias")
    old=json.loads((ROOT/"logs"/KEY/"dev.json").read_bytes())[0]
    f,l=JOB.components()
    frame=pack([PublicEnv(split="dev").reset(seed=23000)],"cuda")
    results={}
    rows=[]
    for name in ("initial","final"):
        if name=="final":
            packet=cp.read_file(ROOT/"checkpoints"/KEY/"final.pt",JOB.identity(),"actor")
            l.actor.load_state_dict(packet["actor"])
            if weight_hash(l.actor)!=old["actor_sha256"]:
                raise ValueError("weights")
        act=l.actor.act(frame)[0][0].tolist()
        data=JOB.evaluate(l,f,0 if name=="initial" else 12000)
        if name=="final" and data["metrics"]!=old["metrics"]:
            raise ValueError("validation mismatch")
        results[name]=dict(action=act,metrics=data["metrics"],actor=data["actor_sha256"])
        for i,r in enumerate(data["rows"]):
            if name=="final" and r["path_m"]!=old["rows"][i]["path_m"]:
                raise ValueError("path mismatch")
            p=np.array(r["path_m"])
            edge=np.flatnonzero((p>=4000).any(axis=1))
            if name=="initial":
                rows.append(dict(seed=r["map_seed"]))
            if rows[i]["seed"]!=r["map_seed"]:
                raise ValueError("pair")
            for k,v in dict(x=p[-1,0],y=p[-1,1],first=int(edge[0]) if len(edge) else -1,
                            span=np.linalg.norm(np.ptp(p[-121:],axis=0)),
                            collected=r["collected_nodes"],coverage=r["coverage"]).items():
                rows[i][name+"_"+k]=v
    with (doc/"pairs.csv").open("w",newline="") as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (doc/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print(results)
    print(sum(r["initial_y"]==4000 for r in rows),sum(r["initial_x"]==4000 for r in rows))


if __name__=="__main__":
    run()
