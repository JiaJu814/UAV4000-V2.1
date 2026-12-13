"""Summarize isolated diagnostic runs and draw a common-map comparison."""
import sys,json,csv,hashlib,itertools
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.diagnose_dqn_factors import WORK,transform
from uav92.agents.networks import QNet
from uav92.uav_env import UAVEnv
from uav92.maps import make_map
from uav92.baselines import Greedy

def main():
    torch.set_num_threads(1)
    dest=ROOT/'reports/dqn_factors_4000m';dest.mkdir(exist_ok=True)
    runs=[json.loads(p.read_text()) for p in sorted(WORK.glob('*/result.json'))]
    assert len(runs)==16
    protocol=json.loads((WORK/'protocol.json').read_text())
    checks={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest()==h
            for f,h in protocol['source_sha256'].items()}
    assert all(checks.values())
    fields=['name','collection_pct','success_pct','battery_pct','two_step_return_pct','wall_pct','unique_positions','training_nodes']
    with (dest/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for d in runs:
            s=d['final'];writer.writerow(dict(name=d['name'],training_nodes=s['training']['nodes'],**{k:s[k] for k in fields[1:-1]}))
    rows=[]
    for s,r,e in itertools.product((0,1),repeat=3):
        group=[d['final'] for d in runs if (int(d['state_sorted']),int(d['reward_strength']==1),int(d['short_exploration']))==(s,r,e)]
        rows.append(f"| {'近邻排序' if s else '原始'} | {1.0 if r else 0.2:g} | {20000 if e else 200000} | {np.mean([d['collection_pct'] for d in group]):.3f}% | {np.mean([d['two_step_return_pct'] for d in group]):.2f}% | {sum(d['training']['nodes'] for d in group)} |")
    probe=json.loads((WORK/'state_reward_probe.json').read_text())
    durations=sum(d['seconds'] for d in runs)
    # Same validation map, no new training; endpoints are explicitly not return flags.
    fig,axs=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    traces=[]
    for ax,label,name in zip(axs,['Original DQN','Sorted + stronger shaping DQN','Greedy'],['S0R0E0_seed43','S1R1E0_seed43',None]):
        env=UAVEnv('DJI M4E',0);targets=make_map(2000);obs,_=env.reset(targets=targets)
        net=None
        if name:
            net=QNet();net.load_state_dict(torch.load(WORK/name/'weights.pt',map_location='cpu',weights_only=False)['online']);net.eval()
        points=[env.pos]
        while True:
            if net is None:a=Greedy().act(obs)
            else:
                with torch.no_grad():a=int(net(torch.tensor(transform(obs,name.startswith('S1')),dtype=torch.float32)).argmax())
            obs,r,t,u,info=env.step(a);points.append(env.pos)
            if t or u:break
        xy=np.array(points)*50
        ax.scatter(targets[:,0]*50,targets[:,1]*50,c='gray',s=22,label='Targets')
        ax.plot(xy[:,0],xy[:,1],lw=1.3,label='Actual path')
        ax.scatter([0],[0],marker='s',c='green',s=55,label='Base')
        ax.scatter([xy[-1,0]],[xy[-1,1]],facecolors='none',edgecolors='red',s=100,label='Final position')
        ax.set(xlim=(-80,4080),ylim=(-80,4080),xlabel='x (m)',ylabel='y (m)',title=f"{label}\n{info['collected_nodes']}/20, battery {info['battery_remaining_pct']:.3f}%")
        ax.set_aspect('equal');ax.grid(alpha=.25)
        traces.append(dict(name=name or 'Greedy',points_grid=points,final=info))
    axs[0].legend(fontsize=8,loc='upper left')
    fig.savefig(dest/'trajectory_comparison.png',dpi=160);plt.close(fig)
    (dest/'trajectory_data.json').write_text(json.dumps(traces,indent=2),encoding='utf-8')
    result=dict(core_source_unchanged=checks,training_interactions=640000,per_run_updates=7500,
                runs=16,all_successes_zero=all(d['final']['success_pct']==0 for d in runs),
                all_training_full_states_zero=all(d['final']['training']['full_states']==0 for d in runs),
                accumulated_worker_seconds=durations)
    (dest/'verification.json').write_text(json.dumps(result,indent=2))
    report='''# 4000 m 地图 DQN 小规模诊断与修改方案

本次已完成诊断，没有启动全部训练。主实验的状态编码、奖励、算法与终止规则保持原样，诊断变体只在独立脚本内生效。源码哈希核对记录见 verification.json。

## 范围与协议

- 地图 4000×4000 m，81×81 个位置，步长 50 m，20 个节点。
- 仅 M4E、0 m 通信半径。训练种子 42、43，每组 40000 环境步，7500 次优化更新。
- 2×2×2 对照共16组，总计640000环境步。4个CPU单线程工作进程，未使用GPU、未启动104组队列。
- 训练地图种子0—99，验证种子2000—2019。未用原测试集1000—1049挑选方案。
- S 为64维原始节点顺序或按未采节点曼哈顿距离稳定排序。排序保持节点坐标与掩码配对，等距按原编号，网络大小相同。
- R 为原距离项系数0.2或诊断系数1.0。后者改变训练奖励，物理耗能与其他项不变。
- E 为ε从1降到0.05所需200000步或20000步，其余超参数相同。评估均关闭随机探索，用原物理任务指标比较。

## DQN 实测结果

每行是两个种子、各20张验证地图的均值。训练采集数为两个种子的累计节点获取次数，不能当作不同节点总数。循环指标是相隔两步位置和采集掩码均相同的比例，包含原地撞墙。返航成功率所有组均为0%。

| 状态 | 距离系数 | ε衰减步数 | 验证采集率 | 两步回到原位比例 | 训练累计采集数 |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(rows)+'''

同一验证集 Greedy 采集率100%，任务成功率70%，平均剩余额定电量26.459%，两步回到原位比例0%。成功要求全采集并回基地完成降落，不能把采集完成等同于任务成功。此处验证集与此前50张基线测试集不同，数值不应混用。

所有16组训练均没有到达全采集状态。最好的两种组合采集率也不足5%，且仍严重循环。不能据此宣布已修复，也不能据此认定延长训练无效。

## 状态表示

原64维观察包含位置、电量、返航成本、全部未采节点相对坐标与掩码，未发现缺失目标坐标或掩码错配。但节点按随机编号排列，MLP必须自己在20个槽位中学习比较距离、选择目标及方向。跨地图相同槽位没有稳定的任务意义。

独立监督探针使用4835个Greedy轨迹训练状态和1201个验证状态，同一个64→256→256→4网络、每种表示两个种子各1000次更新。原始表示验证动作准确率52.37%、51.87%，近邻排序后94.00%、93.51%。多数类基准26.14%。标签规则经核对排序前后相同。

这表明原表示明显增加了学习难度。探针使用了Greedy动作标签，属于监督学习，准确率不是DQN采集率，也不能证明排序单项足以解决循环。短程DQN中仅排序没有明显改善。

## 奖励检查

原奖励按既定公式实现。M4E一次无采集移动耗537.625 J，对应能耗惩罚−0.537625；靠近当前目标一步距离奖励+0.2，合计−0.337625，远离一步为−0.737625。负的单步奖励本身不是实现错误。

20张验证地图上无采集的往返两步奖励均为−1.07525，奖励没有直接鼓励无限循环。诊断系数1.0使靠近一步变为+0.462375，但单独增强该项仍未解决循环。不能把失败简单归因为奖励正负号写错。

γ=0.99时，400步后的终局奖励权重约0.01795，150分成功奖励折现后约2.69。长航程中远期完成信号较弱，且本次所有组都没有全采样本，无法从这些经验学习完整采集后的返航阶段。这里是训练信号不足的证据，不是已证实的唯一根因。

## 探索检查与综合判断

原探索日程在40000步末ε仍为0.81，平均随机动作概率约90.5%。这种逐步随机游走在81×81地图上难以持续走向稀疏节点，经验中采集事件很少。快速衰减虽然降低随机性，却没有单独消除循环，也可能过早固定错误动作。因此不能直接把ε调低作为最终修复。

当前证据支持一组相互影响的问题：随机节点顺序增加状态学习难度，逐步随机探索缺乏持续目标方向，采集与全完成经验不足；在此条件下，近似Q值选出的确定性动作可能在相邻格之间反复切换。动作、回放、TD目标与终止处理的现有检查没有发现足以解释该现象的直接实现错误。不能凭两个种子、4万步将唯一根因定死。

## 建议的修改方案，尚未应用于主实验

1. 优先实现可开关的近邻排序观察，保持64维与原等距规则。保留全目标坐标和掩码，统一训练与推理的变换，并检查置换一致性。为避免把状态接口变更混入旧模型，使用新实验版本。
2. 下一次小试比较“排序”和“排序＋显式当前目标向量”，目标耗尽后该向量指向基地。新增字段需明确维度，不能伪装成真实传感数据。它只提供可由原状态计算的信息，不替代策略动作、不自动返航。
3. 探索单独比较原ε策略与有持续方向的探索，例如短时保持探索方向，设置固定步数和边界规则；或者明确标注Greedy示范初始化作为独立对照。示范会引入基线知识，不能与从零训练混写。不建议直接采用本次20000步快速衰减。
4. 状态、探索稳定后再分别比较γ=0.99与0.995，以及原距离系数0.2与候选1.0。奖励系数属于实验设定变更，必须记录并保持算法间一致。先不引入循环惩罚，以免掩盖状态或探索问题。
5. 仍只做M4E、0 m半径、固定验证地图的小预算试验。除采集率、电量和成功率，还记录两步循环、撞墙、有效采集事件、全采状态与Q值误差。先确认循环下降、采集跨地图改善，再验证M3E和其他半径，随后才考虑全部训练。

地图、能耗、固定20%预留、四个移动动作、节点数和任务终止条件均不在本次建议中暗改。独立报告中的轨迹图是验证地图2000的一张示例，红圈只表示终点，不表示成功返航。
'''
    (dest/'诊断与修改方案.md').write_text(report,encoding='utf-8')
    print(json.dumps(result,indent=2))
    print(dest)

if __name__=='__main__':main()
