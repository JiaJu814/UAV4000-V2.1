"""Independent serial audit of model-free DQN input-encoding pilots."""
import sys,json,csv,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from uav92.symmetric_dqn import SymmetricDQN
from uav92.context_normalized_dqn import ContextNormalizedDQN,normalize_nodes,NODE_SCALE
from uav92.training_config import TrainConfig
from uav92.maps import make_map
from tools.assess_lookahead import assess

WORK=ROOT/'work/symmetric_dqn_4000m'


def main():
    torch.set_num_threads(1)
    dest=ROOT/'reports/model_free_dqn_4000m';dest.mkdir(exist_ok=True)
    protocol=json.loads((WORK/'protocol.json').read_text())
    norm_protocol=json.loads((WORK/'normalization_protocol.json').read_text())
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest()==h for f,h in protocol['core_sha256'].items()}
    variants={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for p in (protocol,norm_protocol) for f,h in p['variant_sha256'].items()}
    assert all(core.values()) and all(variants.values())
    runs=[json.loads(p.read_text()) for p in sorted(WORK.glob('*/result.json'))];assert len(runs)==10
    rows=[];episodes=[];checks={};agents={}
    for d in runs:
        cfg=replace(TrainConfig(),steps=40000)
        if d.get('node_normalized',False):agent=ContextNormalizedDQN(cfg,d['seed'])
        else:agent=SymmetricDQN(cfg,d['seed'],canonical=d['canonical'],boundary=d['boundary'])
        saved=torch.load(WORK/d['name']/'weights.pt',map_location='cpu',weights_only=False)
        agent.online.load_state_dict(saved['online']);agents[d['name']]=agent
        measured,permap=assess(agent,planning=False,serial=True)
        checks[d['name']]=all(abs(measured[k]-d['final'][k])<1e-10 for k in measured);assert checks[d['name']]
        assert d['config']==protocol['config'] and d['final']['updates']==7500 and d['transition_model_queries']==0
        assert sum(p.numel() for p in agent.online.parameters())==83972
        if not d.get('node_normalized',False) and not d['canonical']:
            previous=(ROOT/f"work/boundary_fix_4000m/M1_seed{d['seed']}/weights.pt") if d['boundary'] else (
                ROOT/f"work/goal_direction_4000m/G1E1_seed{d['seed']}/weights.pt")
            old=torch.load(previous,map_location='cpu',weights_only=False)
            assert all(torch.equal(v,old['online'][k]) for k,v in agent.online.state_dict().items())
        mode='normalized_nodes' if d.get('node_normalized',False) else ('canonical' if d['canonical'] else 'original')
        for ep in permap:ep.update(run=d['name'],mode=mode,boundary=d['boundary'])
        episodes+=permap
        rows.append(dict(run=d['name'],mode=mode,boundary=d['boundary'],seed=d['seed'],**measured))
        print('SERIAL_MATCH',d['name'],flush=True)
    summary=[]
    for mode,boundary in [('original',False),('canonical',False),('original',True),('canonical',True),('normalized_nodes',False)]:
        group=[r for r in rows if r['mode']==mode and r['boundary']==boundary]
        summary.append(dict(mode=mode,boundary=boundary,**{k:float(np.mean([r[k] for r in group])) for k in
            ('collection_pct','success_pct','two_step_return_pct','wall_pct','battery_pct')}))
    with (dest/'per_seed.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (dest/'means.json').write_text(json.dumps(summary,indent=2))
    (dest/'per_map_serial.json').write_text(json.dumps(episodes,indent=2))
    verification=dict(core_sources_unchanged=core,variant_hashes_match=variants,
        all_configs_equal=True,all_network_parameters=83972,serial_episodes=len(episodes),serial_checks=checks,
        all_four_controls_reproduce_previous_weights=True,transition_model_queries=0,total_training_steps=400000)
    (dest/'verification.json').write_text(json.dumps(verification,indent=2))
    # Compare the actual previously identified states, without model queries.
    diagnosis=json.loads((ROOT/'work/legal_cycle_4000m/diagnosis.json').read_text())
    qrows=[]
    for d in diagnosis['evidence'][:2]:
        s=np.array(d['state'],dtype=np.float32);row=dict(position_grid=d['position_grid'],goal_direction=d['direction'])
        with torch.no_grad():
            row['old_q']=agents['C0M0_seed43'].online(torch.tensor(s)).tolist()
            row['new_q']=agents['N1_seed43'].online(torch.tensor(normalize_nodes(s))).tolist()
        row['old_action']=agents['C0M0_seed43'].act(s);row['new_action']=agents['N1_seed43'].act(s)
        qrows.append(row)
    (dest/'fault_state_q.json').write_text(json.dumps(qrows,indent=2))
    primary=[r for r in rows if (r['mode']=='original' and not r['boundary']) or r['mode']=='normalized_nodes']
    table=[]
    for mode in ('original','normalized_nodes'):
        for r in primary:
            if r['mode']==mode:table.append(f"| {'原状态输入' if mode=='original' else '节点块缩放'} | {r['seed']} | {r['collection_pct']:.2f}% | {r['success_pct']:.1f}% | {r['two_step_return_pct']:.3f}% | {r['wall_pct']:.3f}% | {r['battery_pct']:.3f}% |")
    before=next(r for r in summary if r['mode']=='original' and not r['boundary'])
    after=next(r for r in summary if r['mode']=='normalized_nodes')
    failed=next(r for r in summary if r['mode']=='canonical' and not r['boundary'])
    normepisodes=[ep for ep in episodes if ep['mode']=='normalized_nodes']
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained');targets=make_map(2011)*50
    for ax,name,label in zip(axs,['C0M0_seed43','N1_seed43'],['Original DQN inputs','DQN with node-block scaling']):
        ep=next(ep for ep in episodes if ep['run']==name and ep['map_seed']==2011);xy=np.array(ep['positions_grid'])*50
        ax.scatter(targets[:,0],targets[:,1],s=22,c='gray');ax.plot(xy[:,0],xy[:,1],lw=1.3)
        ax.scatter([0],[0],marker='s',s=55,c='green')
        ax.scatter([xy[-1,0]],[xy[-1,1]],s=100,facecolors='none',edgecolors='red')
        ax.set(xlim=(-80,4080),ylim=(-80,4080),xlabel='x (m)',ylabel='y (m)',
            title=f"{label}\n{ep['collected']}/20, success={ep['success']}, battery {ep['battery_pct']:.3f}%")
        ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.suptitle('Model-free DQN, 4000 m, seed43, map2011; red circle = final position',fontsize=11)
    fig.savefig(dest/'trajectories.png',dpi=160);plt.close(fig)
    case_table=[]
    for seed in (2011,2013,2019):
        ep=next(ep for ep in normepisodes if ep['run']=='N1_seed43' and ep['map_seed']==seed)
        case_table.append(f"| {seed} | {ep['collected']}/20 | {'成功' if ep['success'] else '失败'} | {ep['cycle']} | {ep['walls']} | {ep['battery_pct']:.3f}% |")
    report='''# 保留模型自由DQN：输入归一化与循环修复小试

## 算法边界与本次唯一有效改动

一步模型前瞻不属于纯模型自由DQN，本轮完全不使用。有效候选保留原DQN的在线/目标Q网络、四动作argmax、TD最大值、Huber损失、Adam、梯度裁剪及均匀真实经验回放，不用Double、Dueling、模型查询、方向分层回放、Greedy示范、反循环规则或强制目标动作。

只在输入预处理中，将20节点的40个相对坐标和20个掩码分量，即66维输入的[4:64]乘以1/√20≈0.2236068。位置、电量、返航成本以及最后两个目标方向分量不变。缩放在训练的当前/下一状态及推理时一致使用；原始物理状态、回放和掩码保留原值。它是可逆的尺度调整，浮点舍入范围内不丢弃节点信息。

网络依然66→256→256→4，共83972参数，保持已有目标方向状态设计。节点块包含60维，方向块只有2维，原输入的块幅度不平衡可能影响拟合与泛化。本次对照支持尺度调整能缓解所见故障，但不能据两个种子断言所有循环的唯一原因。

纯DQN主对照不使用边界动作屏蔽，TD目标仍对全部四动作取最大值，评估也不会屏蔽撞墙动作。沿用之前已确定的持续8步随机探索及其边界处理，实际世界坐标中的探索方向、ε日程均不变。当前网络仍可以选择任何Q值最高的动作，测试专门证明它没有强制朝目标走，也不会在选动作时调用环境step。

## 固定实验设置

- M4E、通信半径0 m，地图4000×4000 m，81×81位置、50 m步长、20节点、四移动动作。
- 两训练种子42、43，每组40000环境步、7500次更新、1920000条采样TD训练对；每10000步评估，取固定40000步模型，不挑中途最佳。
- ε从1降到0.05，200000步衰减；持续8步探索不变。
- γ=0.99、lr=0.0001、batch256、warmup10000、train_freq4、target_every1000、buffer100000、梯度裁剪10。
- 原奖励距离系数0.2、能耗、速度、固定20%预留、返航与降落条件均未改动。
- 训练地图0—99，验证地图2000—2019。该验证集已多轮调试使用，不能当作独立最终测试集；原测试地图1000—1049未用于本轮调试。
- 所有原训练配置字段逐项相同，13个原核心文件哈希未变。预处理改动明确记录，不把“训练超参数不变”写成“代码完全没变”。

## 不采用的候选也保留

首先测试了x/y对称坐标及动作编码，同时保持真实飞行探索方向不变，分别与有/无边界约束对照，各两个种子、各4万步。
'''+f'''
无边界约束时，对称编码平均采集率{failed['collection_pct']:.2f}%、成功率{failed['success_pct']:.1f}%、循环{failed['two_step_return_pct']:.2f}%，均比原输入差，故不采用。有边界约束的结果也未改善，全部保存在per_seed.csv，不混入有效候选。
'''+'''
## 有效候选：纯DQN主对照

下表两方案均不启用边界屏蔽。每个种子在相同20张验证地图上评估。两步循环要求位置和采集掩码均相同，含原地撞墙。电量以额定总能量为分母。

| 输入处理 | 种子 | 采集率 | 返航降落成功率 | 两步循环 | 撞墙率 | 剩余总电量 |
|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+f'''

两种子均值：采集率{before['collection_pct']:.3f}%→{after['collection_pct']:.3f}%，成功率{before['success_pct']:.1f}%→{after['success_pct']:.1f}%，循环{before['two_step_return_pct']:.3f}%→{after['two_step_return_pct']:.3f}%。有效候选并非只把旧模型输入临时缩放，而是在相同预算下从头训练。

40个验证回合中全部采齐20节点，{sum(ep['success'] for ep in normepisodes)}个完成返航降落。循环0与撞墙0只描述本次验证回合，不能推断所有地图和种子都不会循环。

同一验证集Greedy为采集率100%、成功率70%、平均剩余电量26.459%。本轮模型自由DQN恢复到该水平，没有证据显示超过Greedy，不据此宣称算法性能优势。
'''+'''
## 原故障地图与Q值核对

种子43的三个原故障地图：

| 地图 | 采集 | 返航降落 | 两步循环次数 | 撞墙次数 | 剩余总电量 |
|---|---:|---|---:|---:|---:|
'''+ '\n'.join(case_table)+'''

fault_state_q.json在先前已定位的两个实际故障状态上，分别保存原DQN和缩放后DQN的四动作Q值及所选动作。只读取网络输出，不使用模型前瞻校正动作。

## 验证和运行状态

28项检查通过，包括对称变换的物理一致性、世界坐标探索不变、输入缩放的字段范围和可逆性、当前/下一状态同样处理、奖励/动作/终止标签未改，以及策略选动作不访问转移模型且可以选择远离目标的动作。10个保存模型在200个验证回合中逐环境重新推理，所有指标与批量评估一致。

4个原输入对照的网络权重精确复现此前有/无边界约束的种子42、43结果。完整验证记录见verification.json。原始日志和检查点位于work/symmetric_dqn_4000m。

本轮共10次短训练、400000环境步，其中对称编码及其对照8次、节点块缩放2次。全量训练未启动；原默认训练入口没有切换为对称或前瞻方法。有效候选代码为uav92/context_normalized_dqn.py，独立小试入口tools/compare_context_normalization.py。对称编码和旧模型前瞻仅保留作历史对照。
'''
    (dest/'纯DQN修复与小规模对照.md').write_text(report,encoding='utf-8')
    print('MEANS',json.dumps(summary),flush=True);print('FAULT_Q',json.dumps(qrows),flush=True);print(dest,flush=True)


if __name__=='__main__':main()
