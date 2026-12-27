"""Local D04 pilot. Open from the shared PyCharm run configuration."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
import torch
from v22_fog import monitor, queue, replay_checkpoint as cp
from v22_fog.alerts import Alerts
from v22_fog.config import FogConfig
from v221_fog.live import probe
from .job import RadioJob
from .bundle import digest

ROOT=queue.PROJECT/"outputs/V23/E15"
KEY="D04-PPO-42"
EXP="V2.3-E15"
JOB=RadioJob(FogConfig("bilinear"),quick=True)


def preflight():
    with TemporaryDirectory() as tmp:
        a,l=JOB.components()
        a.tick(l,0)
        cp.save(tmp,JOB.identity(),dict(f=a.snapshot(),l=l.snapshot()))
        a.tick(l,16)
        b,k=JOB.components()
        s,_=cp.restore(tmp,JOB.identity())
        b.restore(s["f"])
        k.restore(s["l"],16)
        b.tick(k,16)
        if (digest(a.snapshot())!=digest(b.snapshot()) or
                any(not torch.equal(x,y) for x,y in zip(l.pending[-1],k.pending[-1]))
                or not torch.equal(l.g.get_state(),k.g.get_state())):
            raise ValueError("sampling replay mismatch")
        print("D04 CUDA 16 -> 32 replay OK",flush=True)


def check():
    root=ROOT.parent/"E14"/str(time.time_ns())
    logs=root/"logs"/KEY
    tb,writer=monitor.tensorboard(root)
    with monitor.live(root) as url,writer(log_dir=str(root/"tensorboard"/KEY/"1")) as w:
        print("E14 SIMULATION",url,tb,flush=True)
        def publish(step,state):
            row=dict(attempt=1,steps=step,loss=float(2-step),heartbeat=time.time())
            monitor.append(logs/"metrics.jsonl",row)
            monitor.scalars(w,row)
            monitor.atomic(root/"logs/status.json",dict(experiment="E14-SIM",state=state,
                current=KEY,jobs={KEY:row},tensorboard=tb,time=time.time(),**row))
            print("E14 SIMULATION",step,state,flush=True)
        publish(0,"running")
        rules=Alerts(lambda e:monitor.append(logs/"alerts.jsonl",e))
        rules.loss(float("nan"))
        publish(1,"paused")
        if not rules.pause or monitor.snapshot(root)["state"]!="paused":
            raise ValueError("alert test failed")
        publish(2,"running")
        done=threading.Event()
        t=threading.Thread(target=probe,args=(root,url,tb,done,1),kwargs=dict(experiment="E14-SIM",key=KEY))
        t.start()
        t.join(9)
        done.set()
        t.join()
        proof=monitor.read(root/"live-1.json",{})
        if proof.get("step")!=2 or not monitor.snapshot(root)["alerts"]:
            raise ValueError("monitor test failed")
        publish(2,"finished")


def main(action):
    status=ROOT/"logs/status.json"
    if action=="stop":
        return queue.request_stop(ROOT)
    if action=="status":
        return print(monitor.read(status))
    if action not in ("start","resume") or not torch.cuda.is_available():
        raise ValueError(action)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    monitor.PAGE=monitor.PAGE.replace("V22","V2.3 D04")
    from contextlib import ExitStack
    with ExitStack() as services:
      with queue.exclusive():
        if status.exists()!=(action=="resume"):
            raise ValueError("wrong start/resume choice")
        check()
        preflight()
        tb,writer=monitor.tensorboard(ROOT)
        url=services.enter_context(monitor.live(ROOT))
        if url:
            attempt=1 if action=="start" else monitor.read(status)["jobs"][KEY]["attempt"]+1
            done=threading.Event()
            t=threading.Thread(target=probe,args=(ROOT,url,tb,done,attempt),
                               kwargs=dict(experiment=EXP,key=KEY),daemon=True)
            t.start()
            try:
                queue.dispatch(ROOT,{KEY:JOB},hashlib.sha256(monitor.encode(JOB.identity()).encode()).hexdigest(),
                    resume=action=="resume",expand=False,quick=False,writer_cls=writer,
                    urls=dict(web=url,tensorboard=tb),experiment=EXP)
            finally:
                done.set()
                t.join(4)
            print("Read-only review window 15 min",url,tb,flush=True)
      if monitor.read(status)["state"]=="finished":
          time.sleep(900)


if __name__=="__main__":
    main(sys.argv[1])
