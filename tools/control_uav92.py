"""PyCharm start/resume and stop controls for this project's experiments."""
import sys, os, json, time, uuid, shutil, subprocess, threading, argparse
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import psutil
from uav92.concurrency import DEFAULT_WORKERS, add_limit
SCRIPTS={'continuous_uav92.py','resume_parallel_uav92.py','run_parallel_uav92.py',
         'resume_one_uav92.py','train_eval.py','control_uav92.py','run_map2000_pilot.py',
         'run_greedy_baseline.py'}

def managed_processes():
    found=[]
    me=os.getpid()
    for p in psutil.process_iter(['name','cmdline']):
        args=p.info['cmdline'] or []
        if not p.info['name'] or 'python' not in p.info['name'].lower():continue
        if p.pid==me:continue
        if not any(Path(a.replace('\\','/')).name in SCRIPTS for a in args):continue
        try:
            if Path(p.cwd()).resolve()!=ROOT:continue
            # Do not include this control's venv launcher or the stop control itself.
            if any(Path(a.replace('\\','/')).name=='control_uav92.py' for a in args):
                if 'stop' in args or p.pid==os.getppid():continue
            found.append(p)
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return found

def stop_all(dry_run=False):
    targets=managed_processes()
    records=[]
    live=[]
    for p in targets:
        try:records.append(dict(pid=p.pid,args=p.cmdline()));live.append(p)
        except psutil.NoSuchProcess:pass
    targets=live
    print(json.dumps(records,indent=2),flush=True)
    if dry_run:
        print('Dry run only. No process was stopped.',flush=True);return
    control=ROOT/'work/uav92_control';control.mkdir(parents=True,exist_ok=True)
    (control/f'stop_{datetime.now():%Y%m%d_%H%M%S}.json').write_text(json.dumps(records,indent=2))
    arguments={r['pid']:r['args'] for r in records}
    controllers=[p for p in targets if '--run' not in arguments[p.pid]]
    workers=[p for p in targets if '--run' in arguments[p.pid]]
    for group in (controllers,workers):
        for p in reversed(group):
            try:p.terminate()
            except psutil.NoSuchProcess:pass
        _,alive=psutil.wait_procs(group,timeout=10)
        if alive:raise RuntimeError(f'Could not stop {[p.pid for p in alive]}')
    lock=control/'start.lock'
    if lock.exists():
        try:
            owner=json.loads(lock.read_text())
            if owner['pid'] in {r['pid'] for r in records}:lock.unlink()
        except (ValueError,KeyError):pass
    print('Stopped all project training and queue processes. Saved checkpoints retained.',flush=True)

def startup_limit(active, loading, limit):
    return min(limit, active + max(0, 2-loading))


def start_all(limit=DEFAULT_WORKERS):
    existing=managed_processes()
    if existing:
        print('Training or a queue is already running. No duplicate was started.',flush=True)
        print('PIDs', [p.pid for p in existing],flush=True)
        return
    # O_EXCL prevents two start controls launching simultaneously.
    control=ROOT/'work/uav92_control';control.mkdir(parents=True,exist_ok=True)
    lock=control/'start.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        try:
            owner=json.loads(lock.read_text())
            stale=not psutil.pid_exists(owner['pid'])
            if not stale:
                stale=psutil.Process(owner['pid']).create_time()!=owner['created']
        except (ValueError,KeyError,psutil.AccessDenied):
            stale=False
        except psutil.NoSuchProcess:
            stale=True
        if stale:
            lock.unlink()
            return start_all(limit)
        print('Another start is being prepared. No duplicate was started.',flush=True);return
    os.write(fd,json.dumps(dict(pid=os.getpid(),created=psutil.Process().create_time())).encode())
    os.close(fd)
    try:
        from tools.continuous_uav92 import Queue, jobs, completed_folders
        from uav92.train_eval import DEFAULT_OUTPUT
        plan=jobs();finished=completed_folders(plan)
        session=ROOT/'work/uav92_sessions'/f'{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}'
        session.mkdir(parents=True)
        print('Session',session,flush=True)
        def log(s):
            line=f'[{datetime.now().isoformat(timespec="seconds")}] {s}'
            with loglock:
                print(line,flush=True);combined.write(line+'\n');combined.flush()
        loglock=threading.Lock()
        ready=set()
        combined=(session/'controller.log').open('x',encoding='utf8')
        def pump(i,attempt,p):
            with (session/f'run_{i}_attempt_{attempt}.log').open('x',encoding='utf8') as f:
                for line in p.stdout:
                    if '任务预算' in line:ready.add(i)
                    f.write(line);f.flush();log(f'run {i} | {line.rstrip()}')
        def launch(i,attempt):
            drone,radius,algo,seed=plan[i]
            device='cpu' if algo=='Greedy' else 'cuda'
            cmd=[sys.executable,'-u','-B',str(ROOT/'tools/resume_one_uav92.py'),
                 '--run',str(i),'--device',device]
            if algo!='Greedy':
                candidates=list((ROOT/DEFAULT_OUTPUT).glob(f'{drone}_{radius}_{algo}_{seed}_*/latest.pt'))
                if candidates:
                    source=max(candidates,key=lambda p:p.stat().st_mtime)
                    target=session/f'resume_{i}_{attempt}.pt'
                    shutil.copy2(source,target)
                    cmd+=['--resume',str(target)]
                    log(f'Resume run {i} from {source}')
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     PYTHONUTF8='1',MPLBACKEND='Agg')
            p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,encoding='utf8')
            threading.Thread(target=pump,args=(i,attempt,p),daemon=True).start()
            return p
        queue=Queue(plan,finished,{},launch,limit=limit)
        status_path=session/'status.json'
        (control/'current_session.json').write_text(json.dumps(dict(pid=os.getpid(),path=str(session))))
        log(f'Skipping {len(finished)} completed experiments; queued {len(queue.pending)}')
        while not queue.done:
            loading=sum(w.poll() is None and i not in ready for i,w in queue.active.items())
            queue.limit=startup_limit(len(queue.active),loading,limit)
            for event,i in queue.tick():log(f'{event} run {i} {plan[i]}')
            status_path.write_text(json.dumps(dict(time=str(datetime.now()),pid=os.getpid(),
                completed=sorted(queue.completed),pending=queue.pending,failed=queue.failed,
                active={str(i):w.pid for i,w in queue.active.items()}),indent=2))
            time.sleep(2)
        log(f'Finished. Completed {len(queue.completed)}; failed {queue.failed}')
    finally:
        if 'combined' in locals():combined.close()
        lock.unlink(missing_ok=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('start','stop'))
    parser.add_argument('--dry-run',action='store_true')
    add_limit(parser)
    args=parser.parse_args()
    if args.action=='stop':stop_all(args.dry_run)
    elif args.dry_run:print('Start dry-run is unnecessary; use start to detect an existing queue safely.')
    else:start_all(args.workers)

