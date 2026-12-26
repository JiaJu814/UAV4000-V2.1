"""E06 seed-42-only launcher. One process per independent arm."""
import argparse
import json
import os
import sys
import time
import hashlib
from pathlib import Path
import torch
from . import queue,monitor
from .sense import SenseConfig
from .runner import Job
from .replay_checkpoint import read_file
from .report import generate

BASE=queue.HOME/'E06'
DOC=queue.PROJECT/'experiments/V2.2/E06_sensing'
ARMS=('A','DE0','DE')


def make(arm,quick):
    return Job(SenseConfig('bilinear',observation=arm),quick=quick,seed=42)


def plan(code):
    arm,mode=code.split('_')
    if arm not in ARMS or mode not in ('pilot','continuous','split'):
        raise ValueError(code)
    job=make(arm,mode!='pilot')
    raw=monitor.encode(job.identity()).encode()
    if json.loads(raw)!=monitor.read(DOC/'config.yaml')[code]:
        raise ValueError('identity changed')
    return {arm+'-42':job},hashlib.sha256(raw).hexdigest()


def digest(code):
    jobs,_=plan(code)
    key,job=next(iter(jobs.items()))
    root=BASE/code
    status=monitor.read(root/'logs/status.json')
    if status['state']!='finished':
        raise ValueError(code+' incomplete')
    folder=root/'checkpoints'/key
    state=read_file(folder/'resume.pt',job.identity())
    packet=read_file(folder/'final.pt',job.identity(),'actor')
    if state['steps']!=job.budget or state['status']!='finished':
        raise ValueError('incomplete snapshot')
    return dict(steps=state['steps'],updates=state['learner']['updates'],
                actor=packet['actor_sha256'],validation=packet['metrics'],
                probe=monitor.read(folder/'tick8016.json'),
                loss=[json.loads(line)['loss'] for f in sorted(folder.glob('attempt-*.jsonl'))
                      for line in f.open(encoding='utf8') if '"event": "update"' in line])


def compare(arm):
    a,b=[digest(arm+'_'+suffix) for suffix in ('continuous','split')]
    ok={k:a[k]==b[k] for k in a}
    if a['probe'] is None or len(a['loss'])!=6:
        raise ValueError('missing replay evidence')
    evidence=dict(arm=arm,matched=ok,continuous=a,split=b)
    monitor.atomic(BASE/(arm+'_verification.json'),evidence)
    print(arm,ok,flush=True)
    if not all(ok.values()):
        raise RuntimeError('recovery divergence')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['start','resume','stop','compare','report'])
    ap.add_argument('code')
    ap.add_argument('--authorized',action='store_true')
    args=ap.parse_args()
    code=args.code
    if args.action=='compare' and code in ARMS:
        return compare(code)
    jobs,sha=plan(code)
    root=BASE/code
    status=root/'logs/status.json'
    if args.action=='stop':
        return queue.request_stop(root)
    if args.action=='report':
        return print(generate(root))
    if not args.authorized or sys.platform!='win32' or torch.version.cuda!='12.8' or not torch.cuda.is_available():
        raise RuntimeError('requires authorized Windows CUDA 12.8')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if code.endswith('_pilot'):
        for a in ARMS:
            compare(a)
    with queue.exclusive():
        if args.action=='start' and (status.exists() or (root/'checkpoints').exists()):
            raise FileExistsError(root)
        tb,writer=monitor.tensorboard(root)
        with monitor.live(root,8765) as web:
            try:
                queue.dispatch(root,jobs,sha,resume=args.action=='resume',expand=False,
                               quick=False,writer_cls=writer,urls=dict(web=web,tensorboard=tb),
                               experiment='V2.2-E06-'+code)
            finally:
                if status.exists():
                    print(generate(root),flush=True)
            state=monitor.read(status)
            if state['state']!='finished':
                if not (code.endswith('_split') and state['state']=='paused'
                        and state['steps']==8000 and args.action=='start'):
                    raise SystemExit(3)


if __name__=='__main__':
    main()
