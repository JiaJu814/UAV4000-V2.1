"""Isolated runner and subprocess recovery check. No production job directory."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import torch
from v22_fog.runner import run_job
from v22_fog.config import FogConfig
from v22_fog.alerts import Alerts
from v22_fog.replay_checkpoint import restore
from v22_fog.evaluate import validate as original
from .job import ChoiceJob,validate
from .verify import equal

OUT=Path(__file__).resolve().parents[1]/"experiments/V2.2.1/E03_bridge"
CFG=FogConfig("bilinear")


class Observer:
    def __init__(self):
        self.rules=Alerts(lambda msg: None)

    def event(self,row):
        if row["event"]=="update":
            self.rules.loss(row["loss"])

    def tick(self,steps,envs):
        for i,e in enumerate(envs):
            self.rules.motion(i,e,steps)

    def recovered(self,history):
        assert not history

    def committed(self,history):
        assert not history


def check_eval():
    torch.set_num_threads(1)
    _,learner=ChoiceJob(CFG,device="cpu").components()
    actor=learner.actor
    seeds=[23000,23001]
    legacy=original(actor,seeds,trace=True)
    always=validate(actor,"always",seeds)
    skip=validate(actor,"skip",seeds)
    with torch.no_grad():
        actor.query.bias.fill_(-2.)
    learned=validate(actor,"learned",seeds)
    equal(legacy["metrics"],always["metrics"])
    equal(skip["metrics"],learned["metrics"])
    rows=[]
    for a,b,c,d in zip(*(r["rows"] for r in (legacy,always,skip,learned))):
        equal(a["path_m"],b["path_m"])
        equal(c["path_m"],d["path_m"])
        assert a["map_hashes"]==b["map_hashes"]==c["map_hashes"]==d["map_hashes"]
        assert b["opportunities"]>0 and b["skipped"]==0
        assert c["opportunities"]==d["skipped"]>0 and d["query_busy_s"]==.5
        assert all(p<.5 and bit==0 for _,p,bit in d["query_events"])
        rows.append(dict(seed=a["map_seed"],always=b["opportunities"],skip=c["opportunities"],
                         learned_skips=d["skipped"],always_s=b["query_busy_s"],
                         learned_s=d["query_busy_s"],paths_equal=True))
    return rows


def child(directory,phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    observer=Observer()
    result=run_job(ChoiceJob(CFG,quick=True),directory,resume=phase=="resume",
                   until=2096 if phase=="split" else 4016,observer=observer,
                   stop_requested=lambda: observer.rules.pause)
    assert result["steps"]==(2096 if phase=="split" else 4016)


def check_process(root):
    a,b=root/"continuous",root/"resumed"
    for folder,phase in [(a,"continuous"),(b,"split"),(b,"resume")]:
        subprocess.run([sys.executable,"-B","-m","v221_fog.bridge_check",str(folder),phase],check=True)
    job=ChoiceJob(CFG,quick=True)
    x,y=[restore(folder,job.identity())[0] for folder in (a,b)]
    x.pop("log")
    log=y.pop("log")
    with (b/log).open(encoding="utf8") as f:
        start=json.loads(next(f))
    assert start["steps"]==2096 and start["source"]=="resume.pt" and start["parent"]
    equal(x,y)
    assert len(x["motion"]["losses"])==2
    return dict(source=start["source"],restored_at=start["steps"],steps=x["steps"],
                updates=x["learner"]["updates"],losses=x["motion"]["losses"],
                compared=list(x),equal_except_log_name=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks require assertions")
    if len(sys.argv)==1:
        with TemporaryDirectory() as tmp:
            result=dict(evaluation=check_eval(),process=check_process(Path(tmp)))
        print(result)
        (OUT/"check.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    else:
        child(*sys.argv[1:])
