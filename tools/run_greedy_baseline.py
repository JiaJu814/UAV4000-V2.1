"""Evaluate only the non-learning Greedy baseline on the current geometry."""
import sys, json, csv, argparse, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from uav92.config import environment_config, RADII
from uav92.maps import make_map, TEST_SEEDS
from uav92.uav_env import UAVEnv
from uav92.baselines import Greedy
from uav92.metrics import episode, summarize
from uav92.evaluate import evaluate
from uav92.display import Tracks

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-span',type=float,required=True)
    args=parser.parse_args()
    geometry=environment_config()
    assert geometry['coordinate_span_m']==args.expected_span,'Unexpected map size'
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    out=ROOT/f'outputs/uav{args.expected_span:g}'/f'greedy_{stamp}'
    out.mkdir(parents=True,exist_ok=False)
    maps=[make_map(seed) for seed in TEST_SEEDS]
    (out/'maps.json').write_text(json.dumps(dict(seeds=TEST_SEEDS,targets_grid=[m.tolist() for m in maps]),indent=2))
    all_cases=[]
    for drone in ('DJI M4E','DJI M3E'):
        for radius in RADII:
            folder=out/f'{drone.replace(" ","_")}_R{radius}'
            folder.mkdir()
            records=[]
            for seed,targets in zip(TEST_SEEDS,maps):
                env=UAVEnv(drone,radius);obs,_=env.reset(targets=targets)
                reward=0.;policy=Greedy()
                while True:
                    obs,r,term,trunc,info=env.step(policy.act(obs))
                    reward+=r
                    if term or trunc:break
                records.append(dict(seed=seed,**episode(info,reward),
                    collected_all=int(info['collected_nodes']==20),returned_to_base=int(env.pos==(0,0)),
                    end_x_m=env.pos[0]*geometry['step_m'],end_y_m=env.pos[1]*geometry['step_m']))
            with (folder/'per_map.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
            metrics=summarize([{k:r[k] for k in episode(info,reward)} for r in records])
            worst=min(records,key=lambda r:r['battery_remaining_pct'])
            case=dict(drone=drone,radius=radius,maps=len(records),
                collected_all_count=sum(r['collected_all'] for r in records),
                success_count=sum(int(r['success_rate']) for r in records),
                mean_collection_pct=5*metrics['collected_nodes'],
                battery_min_pct=min(r['battery_remaining_pct'] for r in records),
                battery_max_pct=max(r['battery_remaining_pct'] for r in records),
                failed_seeds=[r['seed'] for r in records if not r['success_rate']],
                minimum_battery_seed=worst['seed'],folder=str(folder.relative_to(ROOT)),**metrics)
            (folder/'summary.json').write_text(json.dumps(case,indent=2))
            # Clearly selected minimum-battery example, not the dataset mean.
            verify=evaluate(Greedy(),[make_map(worst['seed'])],drone,radius,
                trace=Tracks(folder,[worst['seed']],'Greedy',0))
            assert abs(verify['battery_remaining_pct']-worst['battery_remaining_pct'])<1e-9
            all_cases.append(case)
            print(json.dumps({k:case[k] for k in ('drone','radius','maps','collected_all_count','success_count',
                  'mean_collection_pct','battery_remaining_pct','battery_min_pct','failed_seeds')},ensure_ascii=False),flush=True)
    result=dict(created=datetime.now().isoformat(),environment=geometry,algorithm='Greedy',
                training_steps=0,test_seeds=TEST_SEEDS,results=all_cases,
                source_sha256={name:hashlib.sha256((ROOT/'uav92'/name).read_bytes()).hexdigest()
                  for name in ('config.py','maps.py','baselines.py','uav_env.py','terminal.py')})
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    report=ROOT/f'reports/UAV{args.expected_span:g}-baseline.md'
    lines=[f'# {args.expected_span:g} m地图Greedy基线结果','',
      f"本次只运行Greedy，没有启动DQN或其他学习算法。地图0～{args.expected_span:g}m、每轴{geometry['grid_size']}个位置、步长{geometry['step_m']:g}m，其他能耗及采集参数沿用原值。",
      '使用种子1000～1049的50张地图，每张图两机型和四档半径共用同一节点布局。格数改变后节点会重新生成，不能把它理解为2000m图的简单等比例放大。','',
      '|机型|半径m|采齐20点|全采返航成功|平均采集率|平均剩电|最低剩电|最高剩电|',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in all_cases:
        lines.append(f"|{c['drone']}|{c['radius']}|{c['collected_all_count']}/50|{c['success_count']}/50|{c['mean_collection_pct']:.2f}%|{c['battery_remaining_pct']:.2f}%|{c['battery_min_pct']:.2f}%|{c['battery_max_pct']:.2f}%|")
    lines+=['','采齐仅指20节点均采集，全采返航成功还要求回基地、扣降落能量后任务预算非负。剩余电量按额定总能量百分比计算，包含预留20%。',
       '每种配置保存了50图CSV、汇总JSON及最低剩电地图的轨迹PNG/CSV。最低剩电示例图不代表平均结果。',
       f'结果目录为 {out.relative_to(ROOT)}。','',
       '本次地图是当前版本，之前尺寸的报告保留为历史记录。除地图尺寸外，电池、功率、采集和奖励参数沿用原值，全部50张固定种子地图均纳入统计。']
    report.write_text('\n'.join(lines)+'\n',encoding='utf8')
    work=ROOT/f'work/uav{args.expected_span:g}_change'
    work.mkdir(exist_ok=True)
    (work/'result.json').write_text(json.dumps(dict(folder=str(out),report=str(report))))
    print('BASELINE_FINISHED',out,flush=True)

if __name__=='__main__':main()
