"""Resume the nine fixed snapshots, limiting concurrent checkpoint loading."""
import sys, os, time, json, threading, subprocess
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'work/uav92_restart01'
if (WORK/'started.json').exists():
    raise SystemExit('This recovery batch was already started. Inspect status.json.')
entries=json.loads((WORK/'manifest.json').read_text(encoding='utf8'))
entries.sort(key=lambda e:e['run']!=9)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
         PYTHONUTF8='1',MPLBACKEND='Agg')
lock=threading.Lock()
combined=(WORK/'controller.log').open('x',encoding='utf8')
procs={};ready=set();threads=[];pending=list(entries)
def log(message):
    with lock:
        line=f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
        print(line,flush=True);combined.write(line+'\n');combined.flush()
def pump(index,proc):
    with (WORK/f'run_{index}.log').open('x',encoding='utf8') as output:
        for line in proc.stdout:
            output.write(line);output.flush()
            if '起始步 ' in line:ready.add(index)
            log(f'run {index} | {line.rstrip()}')
def start(entry):
    index=entry['run']
    cmd=[sys.executable,'-u','-B',str(ROOT/'tools/resume_one_uav92.py'),
         '--run',str(index),'--device','cuda','--resume',entry['resume']]
    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,encoding='utf8')
    procs[index]=proc
    t=threading.Thread(target=pump,args=(index,proc),daemon=True)
    threads.append(t);t.start()
    log(f"Started run {index} PID {proc.pid} from step {entry['step']}")
def snapshot():
    result=dict(timestamp=datetime.now().isoformat(),controller_pid=os.getpid(),
        pending=[e['run'] for e in pending],
        workers={str(i):dict(pid=p.pid,exit=p.poll(),loaded=i in ready) for i,p in procs.items()})
    (WORK/'status.json').write_text(json.dumps(result,indent=2))
(WORK/'started.json').write_text(json.dumps(dict(pid=os.getpid(),time=str(datetime.now()))))
try:
    while pending or any(p.poll() is None for p in procs.values()):
        loading=sum(p.poll() is None and i not in ready for i,p in procs.items())
        while pending and loading<2:
            start(pending.pop(0));loading+=1
        snapshot()
        time.sleep(2)
    for t in threads:t.join(timeout=5)
    snapshot()
    log('All resumed workers finished')
except BaseException:
    for p in procs.values():
        if p.poll() is None:p.terminate()
    raise
sys.exit(int(any(p.returncode for p in procs.values())))

