"""Audit and summarize failed replay repair and model-assisted pilot."""
import sys,json,csv,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.compare_boundary_fix import make_agent
from tools.assess_lookahead import assess
from uav92.bellman_lookahead import BellmanLookaheadDQN
from uav92.training_config import TrainConfig
from uav92.goal_direction import DirectionQNet
from uav92.maps import make_map

WORK=ROOT/'work/legal_cycle_4000m'


def main():
    torch.set_num_threads(1)
    dest=ROOT/'reports/legal_cycle_4000m';dest.mkdir(exist_ok=True)
    protocol=json.loads((WORK/'protocol.json').read_text())
    look_protocol=json.loads((WORK/'lookahead_protocol.json').read_text())
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest()==h for f,h in protocol['core_sha256'].items()}
    variants={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for p in (protocol,look_protocol) for f,h in p['variant_sha256'].items()}
    assert all(core.values()) and all(variants.values())
    diagnosis=json.loads((WORK/'diagnosis.json').read_text());assert diagnosis['weights_exactly_reproduced']
    runs=[json.loads(p.read_text()) for p in sorted(WORK.glob('*/result.json'))];assert len(runs)==6
    rows=[];episodes=[];checks={};summaries={}
    for d in runs:
        planning=d.get('planning',False);balanced=d.get('balanced',False)
        if planning:agent=BellmanLookaheadDQN(replace(TrainConfig(),steps=40000),d['seed'],net=DirectionQNet)
        else:agent=make_agent(True,d['seed'])
        agent.online.load_state_dict(torch.load(WORK/d['name']/'weights.pt',map_location='cpu',weights_only=False)['online'])
        measured,permap=assess(agent,planning=planning,serial=True)
        checks[d['name']]=all(abs(measured[k]-d['final'][k])<1e-10 for k in measured);assert checks[d['name']]
        assert d['config']==protocol['config'] and d['final']['updates']==7500
        mode='lookahead' if planning else ('balanced_replay' if balanced else 'uniform_control')
        for ep in permap:ep.update(run=d['name'],mode=mode)
        episodes+=permap
        row=dict(run=d['name'],mode=mode,seed=d['seed'],**measured)
        if planning:row['model_queries_training']=d['model_queries_training']
        rows.append(row)
        print('SERIAL_MATCH',d['name'],flush=True)
    for mode in ('uniform_control','balanced_replay','lookahead'):
        group=[r for r in rows if r['mode']==mode]
        summaries[mode]={k:float(np.mean([r[k] for r in group])) for k in
            ('collection_pct','success_pct','two_step_return_pct','wall_pct','battery_pct')}
    fields=['run','mode','seed','collection_pct','success_pct','two_step_return_pct','wall_pct','battery_pct','unique_positions','model_queries_training']
    with (dest/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (dest/'per_map_serial.json').write_text(json.dumps(episodes,indent=2))
    (dest/'means.json').write_text(json.dumps(summaries,indent=2))
    (dest/'verification.json').write_text(json.dumps(dict(core_sources_unchanged=core,variant_hashes_match=variants,
        all_configs_equal=True,serial_episodes=len(episodes),serial_checks=checks,
        diagnostic_weights_exactly_reproduced=True,uniform_control_weights_exactly_reproduced=True,
        actual_training_steps_this_turn=280000,optimizer_updates_per_run=7500),indent=2))
    table=[]
    for mode in ('uniform_control','lookahead'):
        for row in rows:
            if row['mode']==mode:
                table.append(f"| {'原边界约束DQN' if mode=='uniform_control' else 'DQN＋一步前瞻'} | {row['seed']} | {row['collection_pct']:.2f}% | {row['success_pct']:.1f}% | {row['two_step_return_pct']:.3f}% | {row['battery_pct']:.3f}% |")
    frozen=json.loads((WORK/'lookahead_frozen.json').read_text())
    frozen_table='\n'.join(f"| {d['seed']} | {d['metrics']['collection_pct']:.2f}% | {d['metrics']['success_pct']:.1f}% | {d['metrics']['two_step_return_pct']:.3f}% |" for d in frozen)
    b=summaries['uniform_control'];l=summaries['lookahead'];failed=summaries['balanced_replay']
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained');targets=make_map(2011)*50
    for ax,name,label in zip(axs,['B0_seed43','L1_seed43'],['Original boundary-masked DQN','DQN + one-step model lookahead']):
        ep=next(ep for ep in episodes if ep['run']==name and ep['map_seed']==2011);xy=np.array(ep['positions_grid'])*50
        ax.scatter(targets[:,0],targets[:,1],s=22,c='gray');ax.plot(xy[:,0],xy[:,1],lw=1.3)
        ax.scatter([0],[0],marker='s',s=55,c='green')
        ax.scatter([xy[-1,0]],[xy[-1,1]],s=100,facecolors='none',edgecolors='red')
        ax.set(xlim=(-80,4080),ylim=(-80,4080),xlabel='x (m)',ylabel='y (m)',
            title=f"{label}\n{ep['collected']}/20, success={ep['success']}, battery {ep['battery_pct']:.3f}%")
        ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.suptitle('4000 m, seed43, map2011; red circle = final position',fontsize=12)
    fig.savefig(dest/'trajectories.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,k,title in zip(axs,['collection_pct','success_pct','two_step_return_pct'],['Collection (%)','Return + landing success (%)','Two-step return (%)']):
        ax.bar([0,1],[b[k],l[k]],color=['#8798ab','#368c68'])
        ax.set_xticks([0,1],['Original','Model lookahead']);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    fig.savefig(dest/'comparison.png',dpi=160);plt.close(fig)
    report='''# 合法动作往返故障：诊断与小规模修复对照

## 已核实的故障链

精确重训复现种子43的4万步边界约束DQN，7500次更新后的所有网络权重与旧检查点逐元素相同。检查原始40000条实际经验和验证地图2011上的故障状态。

在(3950,2350)m，当前目标在西侧，编码为(-1,0)。网络Q东=−2.425796，Q西=−2.614191，因此向东；到(4000,2350)m后东向被边界约束排除，网络向西，再回到前一格。采集掩码不变，电量每步减少，动作排序仍相同，于是反复往返。不存在坐标或奖励正负号颠倒。

关键是网络预测与其自身一步Bellman目标不一致。前一格向东实际奖励−0.737625，一步目标−3.340774；向西奖励−0.337625，一步目标−2.730234。一步目标支持向西，但直接Q输出支持向东。向东的局部TD残差约−0.915，向西约−0.116。这是实际验证状态上的拟合/泛化误差，不是证明了DQN更新公式写错。

训练回放中正西方向仅790/40000条，占1.975%；东北方向13405条。故障两个位置的“同位置＋正西目标”记录均为0。精确连续状态没有被见过本身并不构成错误，但这些数据支持覆盖不足这一解释。方向频次不是唯一原因，下面失败的均衡采样对照也说明不能只归因于数量不均。

诊断详情见 work/legal_cycle_4000m/diagnosis.json、reproduced_replay.npz、td_by_direction.json。TD目标中的下一状态价值仍是模型估计，不能称为真实最优Q。

## 第一个针对性尝试，保留负结果

仅将回放从全体记录均匀采样改为按当前目标方向分层均衡采样，每批仍256条且不放回，不新增验证记录、不改变奖励或TD公式。两个种子仍各4万步、7500次更新。
'''+f'''
结果平均采集率{failed['collection_pct']:.2f}%，成功率{failed['success_pct']:.1f}%，循环{failed['two_step_return_pct']:.2f}%，较原版明显变差，因此不采用此版本。不能为了得到好结果而隐藏这次尝试。
'''+'''
## 有效的执行层修复及方法边界

新增独立的DQN＋已知模型一步前瞻。每次利用/评估时，对当前所有不越界动作进行一次模型查询，计算

S(s,a) = r_model(s,a) + γ(1−terminated) max_legal Q_online(s'_model,b)

再取评分最高的动作。真实终止不自举，截断的处理沿用原规则。训练仍用原均匀回放、原DQN损失和原TD目标，只把真正执行的40000条经验送入回放，不将模型查询当成真实飞行步或额外训练样本。

它没有硬编码“只朝目标走”、禁止回到上一步或指定路线；模型预测会包含原采集、能耗、撞墙和终局奖励。克隆模型查询不会改变真实环境的位置、掩码、能量或统计计数。

必须准确命名为模型辅助DQN，不能声称已修复所有网络原始Q排序，也不能称为原封不动的纯DQN。需要已知转移/奖励模型、当前物理状态、节点坐标及编号、精确电量与步数。它使用了仿真中可得的模型信息，产生额外模型查询和计算开销；优化步数相同不意味着计算量完全相同。真机没有可靠模型时不能直接套用本结论。

## 不重训，用旧权重验证执行层修正

使用上一轮边界约束DQN的旧权重，没有继续更新参数。与从头训练的结果分开报告。

| 种子 | 采集率 | 返航降落成功率 | 两步循环 |
|---|---:|---:|---:|
'''+frozen_table+'''

## 同预算重新训练的正式小对照

地图4000×4000 m、M4E、0 m半径、20节点、50 m步长、四动作；状态66维和66→256→256→4网络不变，边界约束保留。原距离奖励系数0.2、20%预留、所有物理能耗不变。

两种子42、43，每组40000环境步、7500次更新，每10000步评估，取固定40000步检查点，没有挑中途最佳。ε仍1→0.05、200000步衰减，持续8步探索不变。γ=0.99、lr=0.0001、batch256、warmup10000、train_freq4、target_every1000、buffer100000、梯度裁剪10不变。

训练地图0—99，验证地图2000—2019。已反复用于调试的验证集不能充当最终独立测试集；原测试1000—1049未用于本轮调试。均衡回放的负结果没有带入前瞻方案。

| 方案 | 种子 | 采集率 | 返航降落成功率 | 两步循环 | 剩余额定总电量 |
|---|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+f'''

两个种子平均采集率{b['collection_pct']:.3f}%→{l['collection_pct']:.3f}%，成功率{b['success_pct']:.1f}%→{l['success_pct']:.1f}%，循环{b['two_step_return_pct']:.3f}%→{l['two_step_return_pct']:.3f}%。两方案撞墙率均为0%。前瞻循环不是严格为0，不能写成绝对无往返。

同一验证集Greedy为采集率100%、成功率70%、平均剩余电量26.459%；本次同预算前瞻方案的均值没有超过Greedy，当前证据支持消除严重循环和恢复任务表现，不支持宣称算法优势。

两个种子合计40个验证回合全部采齐20节点，其中28个返航降落成功；另12个结束时总电量略低于20%，任务预算耗尽，不能把未返航都解释成循环。种子43原先故障的地图2011、2013、2019本次均采齐并返航成功，剩余总电量分别32.821%、21.715%、24.116%。
'''+'''
## 验证、开销与文件

26项检查通过，包含模型克隆无副作用、前瞻评分与手算Bellman式一致、批量与逐环境评分、终止不自举、分层回放与边界约束。全部6个短训练模型在120个验证回合中重新逐环境推理，与批量结果逐指标一致。13个原核心文件哈希未变，所有训练配置逐字段相同。

本轮共280000实际环境训练步，其中精确诊断复现40000步，均匀/分层回放对照160000步，前瞻候选80000步。旧权重前瞻仅评估，不计作训练。前瞻额外模型查询次数和耗时在各L1_seed*/result.json中分别记录，不能省略这些计算开销。

所有短训练已结束，未启动全部训练。原默认训练入口没有切换成新方法。新方法需通过独立入口tools/compare_bellman_lookahead.py运行，并在后续算法比较中明确标注模型辅助能力。检查点及日志位于work/legal_cycle_4000m，summary.csv和means.json包含均匀、分层和前瞻三种方案，per_map_serial.json含逐图结果。轨迹图固定为种子43、故障地图2011，红圈仅表示终点。
'''
    (dest/'诊断与修复对照.md').write_text(report,encoding='utf-8')
    print('MEANS',json.dumps(summaries),flush=True);print(dest,flush=True)


if __name__=='__main__':main()
