"""Produce the completed 2x2 pilot report without further training."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.compare_state_exploration import WORK
from uav92.diagnostic_variants import nearest_first
from uav92.agents.networks import QNet
from uav92.uav_env import UAVEnv
from uav92.maps import make_map


def main():
    torch.set_num_threads(1)
    dest=ROOT/'reports/state_exploration_4000m';dest.mkdir(exist_ok=True)
    paths=sorted(WORK.glob('*/result.json'));assert len(paths)==8
    runs=[json.loads(p.read_text()) for p in paths]
    protocol=json.loads((WORK/'protocol.json').read_text())
    core={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest()==h
          for f,h in protocol['core_sha256'].items()}
    assert all(core.values())
    same_config=all(d['config']==protocol['config'] for d in runs);assert same_config
    # IID controls should exactly reproduce the preceding pilot, not merely
    # achieve approximately similar scores with a different implementation.
    reproduced={}
    for d in runs:
        if d['persistent']:continue
        old=ROOT/'work/dqn_factors_4000m'/f"S{int(d['sorted_state'])}R0E0_seed{d['seed']}"/'result.json'
        previous=json.loads(old.read_text())['final']
        reproduced[d['name']]=all(abs(d['final'][k]-previous[k])<1e-10 for k in
                       ('collection_pct','success_pct','battery_pct','two_step_return_pct','wall_pct','unique_positions'))
    assert all(reproduced.values())
    summary=[]
    labels=['Original','State only','Exploration only','State + exploration']
    bits=[(0,0),(1,0),(0,1),(1,1)]
    chinese=['原始配置','仅近邻排序','仅持续方向探索','近邻排序＋持续方向探索']
    for s,e in bits:
        group=[d for d in runs if (int(d['sorted_state']),int(d['persistent']))==(s,e)]
        row=dict(state_sorted=s,persistent=e)
        for key in ('collection_pct','success_pct','battery_pct','two_step_return_pct','wall_pct','unique_positions'):
            values=[d['final'][key] for d in group]
            row[key]=float(np.mean(values));row[key+'_min']=min(values);row[key+'_max']=max(values)
        row['training_nodes']=sum(d['final']['training']['nodes'] for d in group)
        row['training_full_states']=sum(d['final']['training']['full_states'] for d in group)
        row['random_steps']=[d['final'].get('exploration',{}).get('random_steps') for d in group]
        summary.append(row)
    with (dest/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    (dest/'all_results.json').write_text(json.dumps(runs,indent=2))
    verify=dict(core_sources_unchanged=core,identical_training_configs=same_config,
                previous_iid_controls_reproduced=reproduced,total_steps=320000,
                steps_per_run=40000,updates_per_run=7500,
                variants_sha256=hashlib.sha256((ROOT/'uav92/diagnostic_variants.py').read_bytes()).hexdigest())
    (dest/'verification.json').write_text(json.dumps(verify,indent=2))
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,key,title in zip(axs,['collection_pct','two_step_return_pct'],['Collection (%)','Two-step return incl. wall (%)']):
        means=np.array([r[key] for r in summary]);lo=np.array([r[key+'_min'] for r in summary]);hi=np.array([r[key+'_max'] for r in summary])
        ax.bar(np.arange(4),means,yerr=np.array([means-lo,hi-means]),capsize=4,color=['#778899','#3984bc','#d18f30','#368b64'])
        ax.set_xticks(np.arange(4),labels,rotation=15,ha='right');ax.set_title(title)
        ax.set_ylim(0,max(5,float(hi.max()*1.12)));ax.grid(axis='y',alpha=.2)
    fig.suptitle('4000 m, M4E, radius 0 m; 2 seeds x 40k steps\nError bars show seed range, not confidence intervals',fontsize=11)
    fig.savefig(dest/'comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(17,4.6),layout='constrained');traces=[]
    for ax,label,(s,e) in zip(axs,labels,bits):
        name=f'S{s}E{e}_seed42';net=QNet()
        net.load_state_dict(torch.load(WORK/name/'weights.pt',map_location='cpu',weights_only=False)['online']);net.eval()
        env=UAVEnv('DJI M4E',0);targets=make_map(2000);obs,_=env.reset(targets=targets)
        positions=[env.pos]
        while True:
            encoded=nearest_first(obs) if s else obs
            with torch.no_grad():a=int(net(torch.tensor(encoded,dtype=torch.float32)).argmax())
            obs,r,t,u,info=env.step(a);positions.append(env.pos)
            if t or u:break
        xy=np.array(positions)*50
        ax.scatter(targets[:,0]*50,targets[:,1]*50,c='gray',s=16)
        ax.plot(xy[:,0],xy[:,1],lw=1.3)
        ax.scatter([0],[0],marker='s',c='green',s=50)
        ax.scatter([xy[-1,0]],[xy[-1,1]],facecolors='none',edgecolors='red',s=90)
        ax.set(xlim=(-80,4080),ylim=(-80,4080),xlabel='x (m)',ylabel='y (m)',title=f"{label}\n{info['collected_nodes']}/20, battery {info['battery_remaining_pct']:.3f}%")
        ax.set_aspect('equal');ax.grid(alpha=.2)
        traces.append(dict(name=name,map_seed=2000,positions_grid=positions,final=info))
    fig.suptitle('Deterministic evaluation, map 2000; red circle = final position, not successful return',fontsize=11)
    fig.savefig(dest/'trajectories.png',dpi=160);plt.close(fig)
    (dest/'trajectory_data.json').write_text(json.dumps(traces,indent=2))
    table=[]
    for label,row in zip(chinese,summary):
        table.append(f"| {label} | {row['collection_pct']:.3f}% | {row['collection_pct_min']:.2f}–{row['collection_pct_max']:.2f}% | {row['two_step_return_pct']:.2f}% | {row['wall_pct']:.2f}% | {row['battery_pct']:.3f}% | {row['training_nodes']} |")
    report='''# 状态表示与探索策略修改后的小规模对照

## 修改范围

新增 uav92/diagnostic_variants.py，采用显式调用的试验入口 tools/compare_state_exploration.py，不会自动启动或影响全部训练队列。没有改动原状态函数和DQN默认行为，旧检查点不会被当成新版本继续训练。

状态改动为原始64维观察的近邻排序。未采节点按曼哈顿距离升序，等距稳定保持原编号；坐标与掩码同时排序，采完的节点放后面。位置、电量、返航成本不变。全部采完后仍为全零节点掩码，没有伪造目标。没有追加目标字段或改变网络结构，本轮专门检验排序这一项。

探索改动为8步固定块。每块开始按原ε日程决定探索或利用，两种模式都持续8步，以避免长探索块提高随机步占比。探索块随机选择一个可行方向并保持，遇边界重新随机选择可行方向；利用块每步根据当前Q值重新选动作。每局清空块状态。它只使用位置及边界，不使用Greedy标签、目标方向或示范数据。

评估时完全关闭探索，不执行方向保持，也不屏蔽网络选出的撞墙动作。循环指标来自学到的确定性策略，不能依赖评估时强制保持方向降低循环。

## 不变的实验设置

- 地图4000×4000 m，步长50 m，20个节点，4个移动动作，M4E、通信半径0 m。
- 原奖励距离系数0.2，γ=0.99，学习率0.0001，batch256，warmup10000，train_freq4，target_every1000，buffer100000，梯度裁剪10。
- ε仍为1→0.05、200000步衰减，没有使用上一轮20000步的快速衰减。
- 能耗、额定电池、固定20%预留、终止与降落规则不变。
- 训练种子42、43，每种配置各40000环境步、7500次更新，每10000步评估。总共8次短训练、320000环境步。
- 训练地图0—99，验证地图2000—2019，与上一轮一致；本轮没有使用原测试地图1000—1049选方案。
- CPU四个单线程进程，独立输出目录；没有启动全部训练。

## 验证结果

新增状态/探索单元检查3项通过，DQN数学、episode及地图检查11项通过。同一动作序列的新旧环境奖励、物理状态、能耗与终止逐项相等。所有组训练配置完全相同，原始探索下的两个状态对照精确复现上一轮对应结果。13个原有核心文件SHA256未变，详见 verification.json。

## 对照结果

采集率以20个节点为分母，各均值来自两个训练种子、每种子20张验证地图。种子范围不是置信区间。循环指相隔两步位置和采集掩码相同，含原地撞墙。训练采集数为两个种子累计，可能包含跨局重复节点。

| 配置 | 平均采集率 | 两种子采集率范围 | 两步循环 | 撞墙比例 | 平均剩余额定电量 | 训练累计采集数 |
|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+'''

所有配置的验证任务成功率均为0%。图中红圈只是终点，不是成功返航。剩余电量是额定总电量的百分比，低于20%的少量偏差来自最后一个动作允许越过任务预算，并不表示取消了20%预留。

组合修改的平均采集率从1.50%变为2.25%，只增加0.75个百分点；两个种子分别为1.00%与3.50%，表现不稳定。两步循环从88.51%升到94.44%，没有改善。单独更换探索策略的采集率反而下降到0.875%。本轮不能认定修改有效，不应据此启动全部训练或替换默认策略。

组合修改虽使训练累计采集数从99增加到169，但没有转化为稳定的验证策略；仍无全采训练状态。确定性策略在局部往返的问题尚未解决。保留可开关的试验模块和结果，主训练入口继续保持原默认配置。

## 如何使用这些结果

本次只比较规定的两项改动，不能把监督探针准确率或训练累计采集数替代验证采集率。没有使用奖励增强或修改其他训练超参数来争取更好的结果。两个种子、4万步只能检验短程表现，不能给出大样本性能结论。

结果评价应同时看采集率和循环。即使训练接触了更多节点，只要确定性评估仍反复原地往返，就不能认定循环解决。下一步如需继续，应保持奖励与能耗不变，先在小范围比较显式目标方向编码与当前排序编码；不应直接扩大为全部训练。

文件：summary.csv 为配置均值与范围，all_results.json 含逐种子曲线，comparison.png 为均值对照，trajectories.png 为预先固定的地图2000与种子42示例。原始模型与逐组日志保存在 work/state_exploration_4000m。
'''
    (dest/'对照结果.md').write_text(report,encoding='utf-8')
    print(json.dumps(summary,indent=2));print(dest)


if __name__=='__main__':main()
