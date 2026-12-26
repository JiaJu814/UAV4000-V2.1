"""Bounded E04b acceptance and two independent paired D03 pilots."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import hashlib
import json
import sys
import threading
from dataclasses import dataclass
import torch
from v22_fog import queue,monitor
from v22_fog.config import FogConfig
from v22_fog.replay_checkpoint import read_file
from .live import probe
from .job import ChoiceJob

BASE=queue.PROJECT/"outputs/V221"
DOC=queue.PROJECT/"experiments/V2.2.1/E05_pair"
CODES=("E04b","E05_always","E05_learned")


@dataclass(frozen=True)
class Pilot(ChoiceJob):
    @property
    def budget(self):
        return 40000

    @property
    def validation_steps(self):
        return (40000,)


def make(code):
    if code not in CODES:
        raise ValueError(code)
    mode="learned" if code==CODES[-1] else "always"
    cfg=FogConfig("bilinear")
    job=ChoiceJob(cfg,quick=True,choice=mode) if code=="E04b" else Pilot(cfg,choice=mode)
    return {mode+"-42":job}


def plan(code):
    jobs=make(code)
    raw=monitor.encode(next(iter(jobs.values())).identity())
    if json.loads(raw)!=monitor.read(DOC/"config.yaml")[code]:
        raise ValueError("configuration mismatch")
    return jobs,hashlib.sha256(raw.encode()).hexdigest()


def review(code,attempt):
    jobs,digest=plan(code)
    key,job=next(iter(jobs.items()))
    root=BASE/code
    state=monitor.read(root/"logs/status.json")
    entry=state["jobs"][key]
    proof=monitor.read(root/f"live-{attempt}.json",{})
    if (state["digest"]!=digest or entry["attempt"]!=attempt or
            not proof.get("matched") or proof.get("offline",True) or proof["attempt"]!=attempt
            or proof["state"]!="running" or entry.get("error")
            or monitor.read(root/"stop.json")==state["session"]):
        raise RuntimeError("monitor, stop or identity gate")
    folder=root/"checkpoints"/key
    s=read_file(folder/"resume.pt",job.identity())
    paused=code=="E04b" and attempt==1
    expected=8000 if paused else job.budget
    if (s["status"]!=state["state"] or s["status"]!=("paused" if paused else "finished")
            or s["steps"]!=expected or s["learner"]["updates"]!=expected//20
            or (attempt>1 and entry["source"]!="resume.pt")):
        raise RuntimeError("unexpected checkpoint")
    alarms=root/"logs"/key/"alerts.jsonl"
    if alarms.exists() and any(json.loads(line)["pause"] for line in alarms.read_bytes().splitlines()):
        raise RuntimeError("severe alert")
    if paused:
        return
    from v22_fog.report import evidence
    evidence(root)
    record=s["validation"][-1]
    if read_file(folder/"final.pt",job.identity(),"actor")["actor_sha256"]!=record["actor_sha256"]:
        raise RuntimeError("actor mismatch")
    for row in record["rows"]:
        events=row["query_events"]
        if (len(events)!=row["opportunities"] or sum(1-v for _,_,v in events)!=row["skipped"]
                or any(bool(v)!=(job.choice=="always" or p>=.5) for _,p,v in events)):
            raise RuntimeError("choice mismatch")
    print("accepted",code,expected,flush=True)


def run(code,resume=False):
    from v22_fog.report import generate
    jobs,digest=plan(code)
    key=next(iter(jobs))
    root=BASE/code
    status=root/"logs/status.json"
    experiment="V2.2.1-"+code
    if not resume and (status.exists() or (root/"checkpoints").exists()):
        raise FileExistsError(root)
    attempt=2 if resume else 1
    tb,writer=monitor.tensorboard(root)
    with monitor.live(root,8765) as web:
        done=threading.Event()
        thread=threading.Thread(target=probe,args=(root,web,tb,done,attempt),
                                kwargs=dict(experiment=experiment,key=key),daemon=True)
        thread.start()
        try:
            queue.dispatch(root,jobs,digest,resume=resume,expand=False,quick=False,writer_cls=writer,
                           urls=dict(web=web,tensorboard=tb),experiment=experiment)
        finally:
            done.set()
            thread.join(4)
            if status.exists():
                print(generate(root),flush=True)
    review(code,attempt)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["sequence","stop","pair"])
    ap.add_argument("--authorized",action="store_true")
    args=ap.parse_args()
    if args.action=="stop":
        for code in CODES:
            if monitor.read(BASE/code/"logs/status.json",{}).get("state")=="running":
                return queue.request_stop(BASE/code)
        raise RuntimeError("no active D03 job")
    if not args.authorized or sys.platform!="win32" or not torch.cuda.is_available() or torch.version.cuda!="12.8":
        raise RuntimeError("local Windows CUDA 12.8 required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with queue.exclusive():
        if args.action=="sequence":
            run("E04b")
            run("E04b",True)
        else:
            review("E04b",2)
        run("E05_always")
        run("E05_learned")


if __name__=="__main__":
    main()
