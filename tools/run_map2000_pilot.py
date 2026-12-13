"""Two 50k-step DQN trials plus non-learning energy reference on a 2km map."""
import os, sys, json, argparse, subprocess, threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.train_eval import execute, TrainConfig, DEFAULT_OUTPUT
from uav92.config import environment_config, RADII
from uav92.maps import TEST_SEEDS, make_map
from uav92.evaluate import evaluate
from uav92.baselines import Greedy
from uav92.display import Tracks
WORK=ROOT/'work/uav2000_pilot'
DRONES=('DJI M4E','DJI M3E')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',type=int,choices=(0,1))
    args=parser.parse_args()
    assert environment_config()['coordinate_span_m']==2000
    if args.worker is not None:
        run=execute((DRONES[args.worker],0,'DQN',42),DEFAULT_OUTPUT/'pilot',
                    device='cuda',cfg=TrainConfig(steps=50000),detailed=True)
        (WORK/f'worker_{args.worker}_result.json').write_text(json.dumps(dict(folder=str(run))))
        return
    WORK.mkdir(exist_ok=True)
    with (WORK/'started.json').open('x') as f:
        json.dump(dict(pid=os.getpid(),environment=environment_config(),steps=50000,
                       algorithms=['DQN'],radius=0,seed=42),f)
    maps=[make_map(s) for s in TEST_SEEDS]
    baselines=[]
    for index,drone in enumerate(DRONES):
        for radius in RADII:
            stats=evaluate(Greedy(),maps,drone,radius)
            baselines.append(dict(drone=drone,radius=radius,**stats))
            print('BASELINE',drone,radius,'success',stats['success_rate'],
                  'battery_pct',stats['battery_remaining_pct'],flush=True)
        preview=WORK/f'baseline_{index}'
        preview.mkdir()
        evaluate(Greedy(),[maps[0]],drone,0,
                 trace=Tracks(preview,[TEST_SEEDS[0]],'Greedy',0))
    (WORK/'baselines.json').write_text(json.dumps(dict(environment=environment_config(),results=baselines),indent=2))
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',MPLBACKEND='Agg')
    processes=[];threads=[];lock=threading.Lock()
    combined=(WORK/'controller.log').open('x',encoding='utf8')
    def pump(index,p):
        with (WORK/f'worker_{index}.log').open('x',encoding='utf8') as f:
            for line in p.stdout:
                f.write(line);f.flush()
                with lock:
                    message=f'[{DRONES[index]}] {line.rstrip()}'
                    print(message,flush=True);combined.write(message+'\n');combined.flush()
    for index in (0,1):
        p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(index)],
            cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
        processes.append(p)
        t=threading.Thread(target=pump,args=(index,p),daemon=True);t.start();threads.append(t)
    codes=[p.wait() for p in processes]
    for t in threads:t.join()
    combined.close()
    summary=dict(environment=environment_config(),steps=50000,radius=0,seed=42,algorithm='DQN',exit_codes=codes,results=[])
    for index,code in enumerate(codes):
        if code:continue
        folder=Path(json.loads((WORK/f'worker_{index}_result.json').read_text())['folder'])
        summary['results'].append(dict(drone=DRONES[index],folder=str(folder),
                                      **json.loads((folder/'eval_latest.json').read_text())))
    (WORK/'summary.json').write_text(json.dumps(summary,indent=2))
    print('PILOT_FINISHED',json.dumps(summary),flush=True)
    sys.exit(int(any(codes)))

if __name__=='__main__':main()
