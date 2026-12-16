"""Fill up to eighteen experiment slots until all 104 planned jobs have been handled."""
import argparse
import os, sys, json, csv, time, threading, subprocess, shutil
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
from uav92.train_eval import jobs, DEFAULT_OUTPUT
from uav92.config import environment_config
import psutil
from uav92.concurrency import DEFAULT_WORKERS, MAX_WORKERS, add_limit

class Queue:
    def __init__(self, plan, completed, inherited, launch, limit=DEFAULT_WORKERS, max_retries=2):
        self.plan=plan
        self.completed=set(completed)
        self.active=dict(inherited)
        self.pending=[i for i in range(len(plan)) if i not in self.completed and i not in self.active]
        self.failed={}
        self.attempts={}
        self.launch=launch
        if not 1 <= limit <= MAX_WORKERS:
            raise ValueError("Invalid worker limit")
        self.limit=limit
        self.max_retries=max_retries

    def tick(self):
        events=[]
        for i,worker in list(self.active.items()):
            code=worker.poll()
            if code is None:continue
            del self.active[i]
            if code==0:
                self.completed.add(i);events.append(('complete',i))
            elif self.attempts.get(i,0)<self.max_retries:
                self.attempts[i]=self.attempts.get(i,0)+1
                self.pending.insert(0,i);events.append(('retry',i))
            else:
                self.failed[i]=code;events.append(('failed',i))
        while self.pending and len(self.active)<self.limit:
            i=self.pending.pop(0)
            try:
                self.active[i]=self.launch(i,self.attempts.get(i,0))
            except Exception as exc:
                self.failed[i]=repr(exc);events.append(('launch_failed',i));continue
            events.append(('start',i))
        return events

    @property
    def done(self):
        return not self.active and not self.pending

def read_json(path):
    for _ in range(5):
        try:return json.loads(path.read_text(encoding='utf8'))
        except (json.JSONDecodeError,PermissionError):time.sleep(.05)
    raise RuntimeError(f'Cannot read {path}')

def completed_folders(plan):
    found={}
    lookup={tuple(job):i for i,job in enumerate(plan)}
    output=ROOT/DEFAULT_OUTPUT
    if not output.exists():return found
    for folder in output.iterdir():
        config=folder/'config.json'
        if not config.is_file() or not (folder/'eval_latest.json').is_file():continue
        meta=read_json(config)
        if meta.get('environment')!=environment_config():continue
        key=tuple(meta[k] for k in ('drone','radius','algorithm','seed'))
        if key not in lookup:continue
        if key[2]!='Greedy':
            if meta['config']['steps']!=500000:continue
            with (folder/'train_log.csv').open() as f:rows=list(csv.DictReader(f))
            if not rows or int(rows[-1]['step'])!=500000:continue
        found[lookup[key]]=str(folder)
    return found

def main():
    parser = argparse.ArgumentParser()
    add_limit(parser)
    args = parser.parse_args()
    work=ROOT/'work/uav92_continuous'
    work.mkdir(exist_ok=True)
    # An existing lock is retained for review, never overwritten.
    with (work/'started.json').open('x',encoding='utf8') as f:
        json.dump(dict(pid=os.getpid(),time=str(datetime.now())),f)
    plan=jobs()
    source=ROOT/'work/uav92_restart01/status.json'
    old=read_json(source)
    finished=completed_folders(plan)
    loglock=threading.Lock()
    logfile=(work/'controller.log').open('x',encoding='utf8')
    def log(text):
        with loglock:
            line=f"[{datetime.now().isoformat(timespec='seconds')}] {text}"
            print(line,flush=True);logfile.write(line+'\n');logfile.flush()
    class Attached:
        def __init__(self,index,pid):
            self.index=index;self.pid=pid
            try:self.created=psutil.Process(pid).create_time()
            except psutil.NoSuchProcess:self.created=None
        def poll(self):
            status=read_json(source)['workers'][str(self.index)]
            if status['exit'] is not None:return status['exit']
            try:
                p=psutil.Process(self.pid)
                if self.created is not None and p.create_time()==self.created and p.is_running():
                    return None
            except psutil.NoSuchProcess:pass
            return 0 if self.index in completed_folders(plan) else 1
    attached={int(i):Attached(int(i),w['pid']) for i,w in old['workers'].items() if w['exit'] is None}
    # Keep live inherited workers in their slots, even during their final output.
    finished={i:p for i,p in finished.items() if i not in attached}
    def stream(index,attempt,proc):
        with (work/f'run_{index}_attempt_{attempt}.log').open('x',encoding='utf8') as f:
            for line in proc.stdout:
                f.write(line);f.flush()
                log(f'run {index} | {line.rstrip()}')
    def launch(index,attempt):
        device='cpu' if plan[index][2]=='Greedy' else 'cuda'
        cmd=[sys.executable,'-u','-B',str(ROOT/'tools/resume_one_uav92.py'),
             '--run',str(index),'--device',device]
        if attempt:
            drone,radius,algo,seed=plan[index]
            paths=list((ROOT/DEFAULT_OUTPUT).glob(f'{drone}_{radius}_{algo}_{seed}_*/latest.pt'))
            if paths:
                path=max(paths,key=lambda p:p.stat().st_mtime)
                target=work/f'recovery_{index}_{attempt}.pt'
                shutil.copy2(path,target)
                cmd+=['--resume',str(target)]
                log(f'Retry run {index} from checkpoint {path}')
            else:log(f'Retry run {index} from zero; no saved checkpoint')
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 PYTHONUTF8='1',MPLBACKEND='Agg')
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,text=True,encoding='utf8')
        threading.Thread(target=stream,args=(index,attempt,p),daemon=True).start()
        return p
    queue=Queue(plan,finished,attached,launch,limit=args.workers)
    def snapshot():
        data=dict(time=str(datetime.now()),pid=os.getpid(),limit=queue.limit,
             total=len(plan),completed=sorted(queue.completed),pending=queue.pending,
             failed=queue.failed,attempts=queue.attempts,
             active={str(i):dict(job=plan[i],pid=w.pid,inherited=isinstance(w,Attached))
                     for i,w in queue.active.items()})
        (work/'status.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
    log(f'Attached {len(attached)} workers; completed {len(finished)}; pending {len(queue.pending)}; total {len(plan)}')
    snapshot()
    while not queue.done:
        for event,index in queue.tick():log(f'{event} run {index} {plan[index]}')
        snapshot()
        time.sleep(2)
    log(f'Queue finished. Completed {len(queue.completed)}; failed {queue.failed}')
    snapshot()
    return int(bool(queue.failed))

if __name__=='__main__':
    sys.exit(main())

