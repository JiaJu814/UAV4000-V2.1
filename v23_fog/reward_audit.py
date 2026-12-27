"""E20: audit public returns; scorer never supplies simulator fields to the policy."""
from pathlib import Path
import numpy as np
import torch
from .ablation import actor,save
from .encoder import pack
from .public import PublicEnv,observe
from .feedback import public_reward

DOC=Path("experiments/V2.3/E20_reward")


def score(e,u):
    cap,n=e.ep_cov_r,e.ep_nf_r
    _,_,term,trunc,event=e.step(u)
    inputs={k:event[k] for k in ("k_done","step_energy_j","hit_wall","terminal",
            "dt_rx_s","query_completed","new_cells","new_found")}
    terms=public_reward(**inputs,ep_cov_r=cap,ep_nf_r=n)
    r=e.config.rewards
    scale=r.eval_scale
    parts=dict(wall=scale*r.wall*int(event["hit_wall"]),
               energy=-scale*r.energy*event["step_energy_j"],
               collect=scale*r.collect*event["k_done"],terminal=scale*event["terminal"],
               service=r.rx_per_s*event["dt_rx_s"],time=r.step,
               coverage=terms["coverage_bonus"],discovery=terms["discovery_bonus"])
    delta=abs(sum(parts.values())-terms["r_train"])
    if not delta<=1e-6 or terms["shaping"]!=0:
        raise ValueError("reward mismatch")
    return dict(**parts,hits=int(event["hit_wall"]),rx=event["dt_rx_s"],
                found=event["new_found"],cells=event["new_cells"],done=event["k_done"],
                reward=terms["r_train"],error=delta),term or trunc


@torch.no_grad()
def run():
    model,dev=actor()
    envs=[PublicEnv(split="dev") for _ in dev["rows"]]
    for env,r in zip(envs,dev["rows"]):
        env.reset(seed=r["map_seed"])
    plants=[x._plant for x in envs]
    ref=np.array([r["path_m"] for r in dev["rows"]])
    hits=(ref>=4000).any(axis=2)
    if not hits.any(axis=1).all():
        raise ValueError("missing reference edge")
    cuts=hits.argmax(axis=1)
    logs=[[] for _ in plants]
    for j in range(600):
        x=pack([observe(e) for e in plants],"cuda")
        for i,(e,u) in enumerate(zip(plants,model.act(x)[0].cpu().numpy())):
            row,end=score(e,u)
            if end!=(j==599) or not np.array_equal(e.pos,ref[i,j+1]):
                raise ValueError((i,j,"path"))
            logs[i].append(row)
    rows=[]
    for log,r,cut in zip(logs,dev["rows"],cuts):
        if not abs(sum(x["reward"] for x in log)-r["r_train"])<=1e-6:
            raise ValueError("episode return")
        for phase,a in (("before",log[:cut]),("after",log[cut:-1]),("last",log[-1:])):
            totals={k:sum(x[k] for x in a) for k in a[0] if k!="error"}
            rows.append(dict(seed=r["map_seed"],phase=phase,steps=len(a),**totals,
                             per_step=totals["reward"]/len(a),peak=max(x["error"] for x in a)))
    save(DOC,rows)
    for phase in ("before","after","last"):
        a=[r for r in rows if r["phase"]==phase]
        print(phase,{k:round(float(np.mean([r[k] for r in a])),7) for k in list(a[0])[2:]})
        print("wall gap",sum(r["steps"]-r["hits"] for r in a),"no rx",sum(r["rx"]==0 for r in a))


if __name__=="__main__":
    run()
