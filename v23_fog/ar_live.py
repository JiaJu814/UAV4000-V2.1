"""PyCharm entry point. Only the E37 control can receive one planned pause."""
import hashlib
import sys
import threading
import time
import uuid
from contextlib import ExitStack
from .live import torch,queue,monitor,cp,probe,check,FogConfig
from .ar_job import ARJob

BASE=queue.PROJECT/"outputs/V23/E37"
ARMS={"independent":0.,"persistent":.85}


def make_job(arm):
    return ARJob(FogConfig("bilinear"),quick=True,rho=ARMS[arm],optimize=True)


def planned(state,entry,blocked):
    return (not blocked and state["experiment"]=="V2.3-E37-independent"
            and entry["attempt"]==1 and entry["steps"]==2016)


class Observer(queue.Observer):
    token=None

    def stopping(self):
        if super().stopping() or monitor.read(BASE/"stop.json")==self.token:
            self.job["blocked"]=True
            return True
        if planned(self.state,self.job,False):
            self.job["planned_session"]=self.state["session"]
            return True
        return False


def resumable(state,key,blocked):
    entry=state["jobs"][key]
    return (state["state"]=="paused" and entry.get("planned_session")==state["session"]
            and planned(state,entry,blocked or entry.get("blocked",False))
            and entry["checkpoint"]==2016)


def run_arm(arm,token,services):
    root=BASE/arm
    key="D04-"+arm+"-42"
    exp="V2.3-E37-"+arm
    job=make_job(arm)
    status=root/"logs/status.json"
    identity=job.identity()
    digest=hashlib.sha256(monitor.encode(identity).encode()).hexdigest()
    def stopped():
        return monitor.read(BASE/"stop.json")==token
    state=monitor.read(status)
    if state:
        if state["digest"]!=digest:
            raise ValueError("wrong job")
        if state["state"]=="finished":
            packet=cp.read_file(root/"checkpoints"/key/"final.pt",identity,"actor")
            if packet["steps"]!=job.budget:
                raise ValueError("incomplete actor")
            attempt=state["jobs"][key]["attempt"]
            if not monitor.read(root/f"live-{attempt}.json",{}).get("matched"):
                raise RuntimeError("previous arm lacks live verification")
            return True
    tb,writer=monitor.tensorboard(root)
    web=services.enter_context(monitor.live(root,8765 if arm=="independent" else 8766))
    while not stopped():
        attempt=state["jobs"][key]["attempt"]+1 if state else 1
        done=threading.Event()
        thread=threading.Thread(target=probe,args=(root,web,tb,done,attempt),
                                kwargs=dict(experiment=exp,key=key),daemon=True)
        thread.start()
        try:
            queue.dispatch(root,{key:job},digest,resume=bool(state),expand=False,quick=False,
                           writer_cls=writer,urls=dict(web=web,tensorboard=tb),experiment=exp,
                           observer_cls=Observer)
        finally:
            done.set()
            thread.join(4)
        state=monitor.read(status)
        if resumable(state,key,stopped()):
            saved,source=cp.restore(root/"checkpoints"/key,identity)
            if source!="resume.pt" or saved["steps"]!=2016 or saved["status"]!="paused":
                raise ValueError("wrong planned checkpoint")
            monitor.atomic(root/"planned.json",state)
            print("Validated planned pause at 2016. Resuming.",flush=True)
            continue
        if state["state"]!="finished" or stopped():
            return False
        if not monitor.read(root/f"live-{attempt}.json",{}).get("matched"):
            raise RuntimeError("missing live metrics verification")
        return True
    return False


def main(action):
    if action=="status":
        for arm in ARMS:
            print(arm,monitor.read(BASE/arm/"logs/status.json"))
        return
    if action=="stop":
        token=monitor.read(BASE/"active.json")
        if not token:
            raise ValueError("no active E37")
        monitor.atomic(BASE/"stop.json",token)
        print("E37 stop requested",flush=True)
        return
    if action not in ("start","resume") or not torch.cuda.is_available():
        raise ValueError(action)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    monitor.PAGE=monitor.PAGE.replace("V22","V2.3 D04 E37")
    with ExitStack() as services:
        with queue.exclusive():
            exists=any((BASE/a/"logs/status.json").exists() for a in ARMS)
            if exists!=(action=="resume"):
                raise ValueError("wrong start/resume choice")
            Observer.token=uuid.uuid4().hex
            monitor.atomic(BASE/"active.json",Observer.token)
            try:
                check()
                for arm in ARMS:
                    if not run_arm(arm,Observer.token,services):
                        print("E37 stopped",arm,flush=True)
                        return
            finally:
                monitor.atomic(BASE/"active.json",None)
        print("E37 finished. Read-only review for 15 minutes.",flush=True)
        time.sleep(900)


if __name__=="__main__":
    main(sys.argv[1])
