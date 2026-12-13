"""Run four independent experiments, expand to eight on a reviewed signal."""
import os, sys, subprocess, threading, time, json
from pathlib import Path
from datetime import datetime
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/uav92_parallel_20261213"
WORK.mkdir(parents=True,exist_ok=True)
if (WORK/"started.json").exists():
    raise SystemExit("This batch already started. Check its status before another launch.")
initial, extra = (3,4,6,7), (5,8,16,19)
env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
         PYTHONUTF8="1",MPLBACKEND="Agg")
procs={}
lock=threading.Lock()
mainlog=(WORK/"controller.log").open("x",encoding="utf8")
def log(s):
    with lock:
        line=f"[{datetime.now().isoformat(timespec='seconds')}] {s}"
        print(line,flush=True)
        mainlog.write(line+"\n");mainlog.flush()
def pump(index,proc):
    with (WORK/f"run_{index}.log").open("x",encoding="utf8") as out:
        for line in proc.stdout:
            out.write(line);out.flush()
            log(f"run {index} | {line.rstrip()}")
def start(index):
    p=subprocess.Popen([sys.executable,"-u","-B","uav92/train_eval.py",
       "--run",str(index),"--device","cuda"],cwd=ROOT,env=env,
       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf8")
    procs[index]=p
    threading.Thread(target=pump,args=(index,p),daemon=True).start()
    log(f"Started run {index} PID {p.pid}")
def status():
    return dict(controller_pid=os.getpid(),expanded=expanded,
                processes={str(i):dict(pid=p.pid,exit=p.poll()) for i,p in procs.items()})
expanded=False
(WORK/"started.json").write_text(json.dumps(dict(pid=os.getpid(),time=str(datetime.now()))))
for i in initial:start(i)
while True:
    (WORK/"status.json").write_text(json.dumps(status(),indent=2))
    if not expanded and (WORK/"expand_to_8.flag").exists():
        if any(p.poll() not in (None,0) for p in procs.values()):
            log("Expansion cancelled because a worker failed")
        else:
            for i in extra:start(i)
        expanded=True
    if all(p.poll() is not None for p in procs.values()):
        log("All launched workers finished")
        (WORK/"status.json").write_text(json.dumps(status(),indent=2))
        break
    time.sleep(2)
sys.exit(int(any(p.returncode for p in procs.values())))

