"""Independent serial evaluation and report of the boundary-policy pilot."""
import sys,json,hashlib,csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.compare_boundary_fix import WORK,make_agent
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.goal_direction import encode_direction
from uav92.baselines import Greedy
from uav92.boundary_policy import legal_mask


def evaluate(agent,run,mode):
    episodes=[]
    for seed in range(2000,2020):
        env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(seed))
        history=[(env.pos,env.mask.copy())];cycle=walls=0;actions=[]
        while True:
            a=agent.act(encode_direction(obs),explore=False)
            obs,r,t,u,info=env.step(a);actions.append(a);walls+=int(info['hit_wall'])
            if len(history)>=2 and env.pos==history[-2][0] and np.array_equal(env.mask,history[-2][1]):cycle+=1
            history.append((env.pos,env.mask.copy()))
            if t or u:break
        episodes.append(dict(run=run,mode=mode,map_seed=seed,steps=env.steps,
            collected=info['collected_nodes'],success=bool(info['success']),battery_pct=info['battery_remaining_pct'],
            cycle=cycle,walls=walls,final_position=env.pos,unique_positions=len({p for p,m in history}),
            positions_grid=[p for p,m in history],action_sha256=hashlib.sha256(bytes(actions)).hexdigest()))
    metrics=dict(collection_pct=5*np.mean([r['collected'] for r in episodes]),
        success_pct=100*np.mean([r['success'] for r in episodes]),battery_pct=np.mean([r['battery_pct'] for r in episodes]),
        two_step_return_pct=100*sum(r['cycle'] for r in episodes)/sum(r['steps']-1 for r in episodes),
        wall_pct=100*sum(r['walls'] for r in episodes)/sum(r['steps'] for r in episodes),
        unique_positions=np.mean([r['unique_positions'] for r in episodes]))
    return metrics,episodes


def direction_probe(agents):
    # Actual reachable Greedy-trajectory states; no gradient updates or labels
    # enter the trained models. A move making positive progress is a correct
    # local direction, allowing either axis on diagonal goals.
    states=[]
    for seed in range(2000,2020):
        env=UAVEnv('DJI M4E',0);obs,_=env.reset(targets=make_map(seed))
        while True:
            states.append(encode_direction(obs))
            obs,r,t,u,info=env.step(Greedy().act(obs))
            if t or u:break
    states=np.array(states);directions=states[:,64:];out={}
    for name,agent in agents.items():
        actions=agent.act_batch(states)
        legal=legal_mask(torch.tensor(states)).numpy()[np.arange(len(states)),actions]
        dxdy=np.array([(1,0),(0,-1),(-1,0),(0,1)])[actions]
        progress=(dxdy*directions).sum(axis=1)>0
        rows=[]
        for direction in sorted({tuple(d) for d in directions}):
            selected=np.all(directions==direction,axis=1)
            rows.append(dict(direction=list(map(int,direction)),states=int(selected.sum()),
                progress_pct=100*float(progress[selected].mean()),illegal_pct=100*float((~legal[selected]).mean())))
        out[name]=rows
    return dict(scope='Local direction classification on Greedy-reachable states; not UAV episode performance',
                states=len(states),results=out)


def main():
    torch.set_num_threads(1)
    dest=ROOT/'reports/boundary_fix_4000m';dest.mkdir(exist_ok=True)
    protocol=json.loads((WORK/'protocol.json').read_text())
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest()==h for f,h in protocol['core_sha256'].items()}
    variants={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in protocol['variant_sha256'].items()}
    assert all(core.values()) and all(variants.values())
    frozen=json.loads((WORK/'frozen_comparison.json').read_text())
    runs=[json.loads(p.read_text()) for p in sorted(WORK.glob('*/result.json'))];assert len(runs)==4
    serial=[];checks={};agents={}
    for d in runs:
        saved=torch.load(WORK/d['name']/'weights.pt',map_location='cpu',weights_only=False)
        agent=make_agent(d['mask'],d['seed']);agent.online.load_state_dict(saved['online']);agents[d['name']]=agent
        measured,episodes=evaluate(agent,d['name'],'fresh_training')
        serial+=episodes
        checks[d['name']]=all(abs(measured[k]-d['final'][k])<1e-10 for k in measured)
        assert checks[d['name']]
        if not d['mask']:
            previous=json.loads((ROOT/f"work/goal_direction_4000m/G1E1_seed{d['seed']}/result.json").read_text())['final']
            assert all(abs(measured[k]-previous[k])<1e-10 for k in measured)
        print(d['name'],'SERIAL_MATCH',flush=True)
    for d in frozen:
        seed=d['seed'];name=f"frozen_M{int(d['mask'])}_seed{seed}"
        agent=make_agent(d['mask'],seed)
        saved=torch.load(ROOT/f'work/goal_direction_4000m/G1E1_seed{seed}/weights.pt',map_location='cpu',weights_only=False)
        agent.online.load_state_dict(saved['online'])
        metrics,episodes=evaluate(agent,name,'frozen_weights');serial+=episodes
        checks[name]=all(abs(metrics[k]-d[k])<1e-10 for k in metrics);assert checks[name]
    (dest/'per_map_serial.json').write_text(json.dumps(serial,indent=2))
    probe=direction_probe({k:agents[k] for k in ('M0_seed43','M1_seed43')})
    (dest/'direction_probe.json').write_text(json.dumps(probe,indent=2))
    summary=[];table=[]
    for mask in (0,1):
        for seed in (42,43):
            d=next(d for d in runs if d['mask']==bool(mask) and d['seed']==seed)
            assert d['config']==protocol['config']
            row=dict(mask=mask,seed=seed,**{k:d['final'][k] for k in ('collection_pct','success_pct','battery_pct','two_step_return_pct','wall_pct')})
            summary.append(row)
            table.append(f"| {'修复后重训' if mask else '修复前重训'} | {seed} | {row['collection_pct']:.2f}% | {row['success_pct']:.1f}% | {row['two_step_return_pct']:.2f}% | {row['wall_pct']:.2f}% | {row['battery_pct']:.3f}% |")
    with (dest/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    means={m:{k:float(np.mean([r[k] for r in summary if r['mask']==m])) for k in
            ('collection_pct','success_pct','battery_pct','two_step_return_pct','wall_pct')} for m in (0,1)}
    (dest/'means.json').write_text(json.dumps(means,indent=2))
    verification=dict(core_sources_unchanged=core,variant_hashes_match=variants,
        all_training_configs_equal=True,serial_episodes=len(serial),serial_checks=checks,
        unmasked_controls_exactly_reproduce_previous=True,total_training_steps=160000)
    (dest/'verification.json').write_text(json.dumps(verification,indent=2))
    # Same failed map and seed, compare the original, inference-only patch and
    # consistent training patch. The example is not selected for improvement.
    examples=[('M0_seed43','Original'),('frozen_M1_seed43','Old weights + mask'),('M1_seed43','Retrained + mask')]
    fig,axs=plt.subplots(1,3,figsize=(15,5),layout='constrained');targets=make_map(2011)*50
    for ax,(name,label) in zip(axs,examples):
        ep=next(ep for ep in serial if ep['run']==name and ep['map_seed']==2011);xy=np.array(ep['positions_grid'])*50
        ax.scatter(targets[:,0],targets[:,1],c='gray',s=20);ax.plot(xy[:,0],xy[:,1],lw=1.3)
        ax.scatter([0],[0],marker='s',c='green',s=55)
        ax.scatter([xy[-1,0]],[xy[-1,1]],facecolors='none',edgecolors='red',s=100)
        ax.set(xlim=(-80,4080),ylim=(-80,4080),xlabel='x (m)',ylabel='y (m)',
            title=f"{label}\n{ep['collected']}/20, success={ep['success']}, battery {ep['battery_pct']:.3f}%")
        ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.suptitle('4000 m, seed43, failed map 2011; red circle = final position',fontsize=12)
    fig.savefig(dest/'trajectories.png',dpi=160);plt.close(fig)
    failures=[dict(run=ep['run'],map_seed=ep['map_seed'],collected=ep['collected'],cycle=ep['cycle'],walls=ep['walls'],
                   final_position=ep['final_position']) for ep in serial if ep['mode']=='fresh_training' and not ep['success']]
    (dest/'failed_maps.json').write_text(json.dumps(failures,indent=2))
    report='''# 种子43边界故障检查、修复与4000 m小规模对照

## 实际原因

原模型的地图2011、2013、2019均在x=4000 m边界，目标在正西方向，方向编码正确为(-1,0)。网络仍把越界向东的Q值排在第一，三图连续撞墙200、200、124步，直到任务预算耗尽。

例如地图2011首次撞墙前位置(4000,2350)m，目标(400,2350)m；Q值按东、南、西、北排列为[-2.759669,-2.975495,-2.951177,-2.855309]。向东奖励−2.537625，向西−0.337625。环境坐标与奖励都正确，错误来自模型动作排序。确定性策略重复选择最高Q值，位置和目标不变，电量持续下降仍未改变排序。

原策略的随机探索已避开越界方向，但贪心动作与TD目标最大值未避开越界，约束不一致。种子43本轮旧训练记录撞墙0次，表明没有实际执行这些越界动作并学习其处罚。非法方向的Q值仍参与贪心和自举，这是已核实的实现行为；训练样本稀少与函数近似泛化误差是成因解释，不能仅据此认定唯一根因。

## 针对性修复

新增 uav92/boundary_policy.py，在贪心动作、批量评估、TD下一状态最大Q值中统一排除越界方向。随机持续探索继续使用原可行方向规则。约束仅依赖位置与地图边界，不筛掉远离目标的合法方向，不强迫最近目标移动，也不自动返航。合法动作间的循环仍会如实统计。

环境仍保留4个动作。越界请求若直接送给环境，原地不动、耗电和撞墙−2处罚均不变。本次修改是策略可选动作约束，必须作为方法的一部分记录，不能声称只改显示或完全未改算法。

## 固定实验协议与检查

- M4E、0 m通信半径；4000×4000 m、步长50 m、20节点。
- 保持近邻排序＋目标方向66维状态、66→256→256→4网络、持续8步探索。
- ε=1→0.05、200000步衰减；γ=0.99、lr=0.0001、batch256、warmup10000、train_freq4、target_every1000、buffer100000、梯度裁剪10。
- 原奖励距离系数0.2、20%预留、物理能耗、返航与降落条件均不变。
- 修复前后各两个种子42、43，从头初始化，各40000步、7500次更新；共4个短训练、160000步。没有断点续训或挑选中途最好模型。
- 训练地图0—99，验证2000—2019，与上一轮相同。此验证集已反复用于诊断，不能作为独立最终测试；原测试1000—1049没有用于本轮调试。
- 20项检查通过，包含所有81×81位置的方向约束与实际几何规则一致、随机/贪心选动作、TD目标、状态方向和原环境检查。13个核心文件哈希与前轮一致。
- 修复前对照精确复现上轮两个种子的全部指标。保存模型逐步评估结果与批量评估一致，详见verification.json。

## 不重训，仅旧模型推理加约束

种子42结果不变。种子43撞墙率5.419%→0%，但采集率仍98.50%、成功率仍55%、两步循环仍5.40%。原地撞墙变成合法相邻格往返，说明只屏蔽越界没有修复Q值排序和循环问题。

## 相同预算从头重训结果

每种子在相同20张图上验证。循环要求两步位置和采集掩码相同，含原地撞墙。剩余电量是额定总电量比例。

| 方案 | 种子 | 采集率 | 返航降落成功率 | 两步循环 | 撞墙 | 剩余电量 |
|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+f'''

两个种子的平均采集率 {means[0]['collection_pct']:.3f}%→{means[1]['collection_pct']:.3f}%，成功率 {means[0]['success_pct']:.1f}%→{means[1]['success_pct']:.1f}%，循环 {means[0]['two_step_return_pct']:.2f}%→{means[1]['two_step_return_pct']:.2f}%。

本次约束消除了撞墙，但没有提高采集率或成功率，合法格之间的往返仍存在，不能把撞墙率0当作故障整体解决。修复组指标反而较差，不建议据此替换现有默认方案或启动全部训练。

direction_probe.json是在真实Greedy可达状态上检查模型的局部方向选择，不进行梯度更新，也不是新的无人机性能评估。它用于继续定位轴向动作选择错误；不使用方向强制行动将模型变成Greedy。

该探针在9536个Greedy轨迹状态中，两模型局部朝目标前进的比例均为100%，但两者自行形成的轨迹仍有失败。这说明不能把问题泛化为所有“正西方向”均识别错误，失败依赖位置、剩余节点、能量等联合状态。Greedy轨迹状态的检查不能替代实际策略轨迹检查。

修复后种子43在地图2008、2009、2011、2013、2019仍未采完；地图2011末段在(4000,2350)m与(3950,2350)m之间往返，撞墙为0，但合法动作循环持续。种子42也新增地图2011未采完。残留问题是合法动作的Q值排序与泛化，并非环境把无人机错误地阻挡在边界。

## 文件与状态

所有短训练已结束，全部训练队列未启动。变体只由独立入口tools/compare_boundary_fix.py调用，主训练默认行为保留。原始诊断、Q值和日志在work/boundary_fix_4000m，逐图序列在per_map_serial.json，汇总在summary.csv与means.json。轨迹图固定使用种子43、地图2011，红圈只表示终点。保留本次负结果，后续需继续检查合法动作Q值排序与轴对齐状态的学习问题。
'''
    (dest/'检查与对照结果.md').write_text(report,encoding='utf-8')
    print('MEANS',json.dumps(means),flush=True)
    print('DIRECTION_PROBE',json.dumps(probe),flush=True)
    print(dest,flush=True)


if __name__=='__main__':main()
