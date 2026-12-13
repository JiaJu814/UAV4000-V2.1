"""Report the goal-direction pilot, without starting any training."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.compare_goal_direction import WORK
from uav92.goal_direction import DirectionQNet,encode_direction
from uav92.uav_env import UAVEnv
from uav92.maps import make_map


def main():
    torch.set_num_threads(1)
    runs=[json.loads(p.read_text()) for p in sorted(WORK.glob('*/result.json'))]
    assert len(runs)==8
    dest=ROOT/'reports/goal_direction_4000m';dest.mkdir(exist_ok=True)
    protocol=json.loads((WORK/'protocol.json').read_text())
    checks={f:hashlib.sha256((ROOT/'uav92'/f).read_bytes()).hexdigest()==h
            for f,h in protocol['core_sha256'].items()}
    variant_checks={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
                    for f,h in protocol['variant_sha256'].items()}
    assert all(checks.values()) and all(variant_checks.values())
    assert all(d['config']==protocol['config'] and d['replay_encoding_checked'] for d in runs)
    summary=[];table=[]
    bits=[(0,0),(1,0),(0,1),(1,1)]
    labels=['Zero pads / IID','Direction / IID','Zero pads / persistent','Direction / persistent']
    chinese=['零填充＋原探索','目标方向＋原探索','零填充＋持续探索','目标方向＋持续探索']
    for (g,e),label in zip(bits,chinese):
        group=[d for d in runs if (int(d['direction_enabled']),int(d['persistent']))==(g,e)]
        row=dict(label=label,goal=g,persistent=e)
        for k in ('collection_pct','two_step_return_pct','wall_pct','success_pct','battery_pct','unique_positions'):
            v=[d['final'][k] for d in group]
            row[k]=float(np.mean(v));row[k+'_min']=min(v);row[k+'_max']=max(v)
        row['training_nodes']=sum(d['final']['training']['nodes'] for d in group)
        row['training_full_states']=sum(d['final']['training']['full_states'] for d in group)
        summary.append(row)
        table.append(f"| {label} | {row['collection_pct']:.3f}% | {row['collection_pct_min']:.2f}–{row['collection_pct_max']:.2f}% | {row['two_step_return_pct']:.2f}% | {row['success_pct']:.1f}% | {row['battery_pct']:.3f}% | {row['training_nodes']} |")
    paired=[]
    for e in (0,1):
        for seed in (42,43):
            base=next(d for d in runs if not d['direction_enabled'] and d['persistent']==bool(e) and d['seed']==seed)
            goal=next(d for d in runs if d['direction_enabled'] and d['persistent']==bool(e) and d['seed']==seed)
            paired.append(dict(persistent=e,seed=seed,
                collection_change_pp=goal['final']['collection_pct']-base['final']['collection_pct'],
                cycle_change_pp=goal['final']['two_step_return_pct']-base['final']['two_step_return_pct']))
    with (dest/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    (dest/'all_results.json').write_text(json.dumps(runs,indent=2))
    (dest/'paired_changes.json').write_text(json.dumps(paired,indent=2))
    (dest/'verification.json').write_text(json.dumps(dict(core_sources_unchanged=checks,
        variant_hashes_match=variant_checks,all_training_configs_equal=True,
        replay_encoding_checked_all_runs=True,training_steps_total=320000),indent=2))
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,k,title in zip(axs,['collection_pct','two_step_return_pct'],['Collection (%)','Two-step returns incl. wall (%)']):
        mean=np.array([r[k] for r in summary]);lo=np.array([r[k+'_min'] for r in summary]);hi=np.array([r[k+'_max'] for r in summary])
        ax.bar(range(4),mean,yerr=np.array([mean-lo,hi-mean]),capsize=4,color=['#8291a3','#348a69','#8291a3','#348a69'])
        ax.set_xticks(range(4),labels,rotation=18,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2)
        ax.set_ylim(0,max(5,float(hi.max()*1.12)))
    fig.suptitle('4000 m, M4E, 0 m radius; same 66-input network in all groups\n2 seeds x 40k steps; error bars = seed range',fontsize=11)
    fig.savefig(dest/'comparison.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(17,4.6),layout='constrained');traces=[]
    for ax,(g,e),label in zip(axs,bits,labels):
        name=f'G{g}E{e}_seed42';net=DirectionQNet()
        net.load_state_dict(torch.load(WORK/name/'weights.pt',map_location='cpu',weights_only=False)['online']);net.eval()
        env=UAVEnv('DJI M4E',0);targets=make_map(2000);obs,_=env.reset(targets=targets)
        positions=[env.pos]
        while True:
            with torch.no_grad():a=int(net(torch.tensor(encode_direction(obs,bool(g)),dtype=torch.float32)).argmax())
            obs,r,t,u,info=env.step(a);positions.append(env.pos)
            if t or u:break
        xy=np.array(positions)*50
        ax.scatter(targets[:,0]*50,targets[:,1]*50,c='gray',s=16)
        ax.plot(xy[:,0],xy[:,1],lw=1.2)
        ax.scatter([0],[0],marker='s',c='green',s=50)
        ax.scatter([xy[-1,0]],[xy[-1,1]],facecolors='none',edgecolors='red',s=85)
        ax.set(xlim=(-80,4080),ylim=(-80,4080),xlabel='x (m)',ylabel='y (m)',
               title=f"{label}\n{info['collected_nodes']}/20, battery {info['battery_remaining_pct']:.3f}%")
        ax.set_aspect('equal');ax.grid(alpha=.2)
        traces.append(dict(name=name,map_seed=2000,positions_grid=positions,final=info))
    fig.suptitle('Map 2000, seed42; no exploration during evaluation; red circle = final position',fontsize=11)
    fig.savefig(dest/'trajectories.png',dpi=160);plt.close(fig)
    (dest/'trajectory_data.json').write_text(json.dumps(traces,indent=2))
    contrasts=[]
    for e in (0,1):
        b=next(r for r in summary if r['goal']==0 and r['persistent']==e)
        g=next(r for r in summary if r['goal']==1 and r['persistent']==e)
        contrasts.append(f"- {'持续方向探索' if e else '原逐步探索'}下，加入目标方向后采集率变化 {g['collection_pct']-b['collection_pct']:+.3f} 个百分点，两步循环变化 {g['two_step_return_pct']-b['two_step_return_pct']:+.2f} 个百分点。")
    report='''# 当前目标方向状态：4000 m 小规模对照

## 本轮改动

在近邻排序64维状态后追加两个方向分量 sign(dx)、sign(dy)，每个取−1、0、1。目标为最近的未采节点，按曼哈顿距离比较，等距原编号最小；采完后指向基地，在基地为(0,0)。信息由原状态计算，没有使用未来信息、Greedy示范或自动返航控制。

全部组都采用66→256→256→4网络，隐藏层和输出不变。相对于旧64维网络，第一层必要地增加512个参数，不能称网络完全未变。为隔离新方向信息本身，配对对照也采用同一个66维网络，只把新增两维固定为0，初始化在相同种子下相同。旧64维组不充当本轮严格配对对照。

代码 uav92/goal_direction.py 为独立试验模块。PersistentDQN只新增了可选网络构造参数，默认仍使用原QNet。全部训练入口没有开启本轮变体。

## 固定协议

- M4E、0 m通信半径，4000×4000 m地图、81×81位置、50 m步长、20节点、四移动动作。
- 原逐步ε探索和上一轮持续8步探索分别配对比较，探索本身没有再次调整。ε仍1→0.05、200000步衰减。
- 两训练种子42、43；每组40000环境步、7500次更新；每10000步评估。共8次短训练，320000步，CPU四个单线程进程。
- 训练地图0—99，验证地图2000—2019。没有使用原测试地图1000—1049选模型。
- 奖励系数0.2、γ=0.99、lr=0.0001、batch256、warmup10000、train_freq4、target_every1000、buffer100000、梯度裁剪10，均与上一轮一致。
- 物理能耗、20%预留、飞行速度、动作定义、任务结束和降落规则不变。评估关闭探索，不屏蔽网络撞墙动作，也不强制执行目标方向。

## 检查

17项检查通过，见原始 checks.log。方向与物理目标选择核对300个状态，包含等距、采集后目标切换、全部采完及基地情况。逐动作核对新旧环境奖励、能耗与终止完全相同。训练及评估使用同一编码；每组抽查256对回放状态与下一状态，编码一致。13个原核心文件SHA256与上一轮一致，训练配置逐字段相同。见 verification.json 和原始 protocol.json。

## 结果

每行是两个训练种子在相同20张验证地图上的均值，范围为两个种子的采集率范围，不是置信区间。循环指相隔两步位置和采集掩码均相同，含原地撞墙。训练采集数是跨局累计，不能当作不同节点数。

| 配置 | 平均采集率 | 两种子范围 | 两步循环 | 任务成功率 | 剩余额定电量 | 训练累计采集数 |
|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+'\n\n'+ '\n'.join(contrasts)+'''

应以同探索策略下的零填充组作直接比较。两个种子与4万步只能评价本轮短程表现；不能据此推断长训练收敛或两款无人机的最终性能。训练累计采集增加不等于验证策略改善，成功要求全采并回基地完成降落。

## 本轮判断与残留问题

目标方向＋持续探索的平均采集率99.25%，两步循环2.70%，同探索下的零填充组为3.00%和94.21%。本轮两个种子均显示采集明显提高、循环明显减少，支持显式目标方向能缓解先前的状态学习困难。

种子42采集率100%、循环0%、任务成功率70%；种子43采集率98.50%、循环5.40%、任务成功率55%。两者平均剩余额定电量25.987%。40个验证回合中37个完成全部节点采集，25个成功返航降落；99.25%是节点采集比例，不是全采回合比例。

加载8个保存模型，在160个验证回合中重新逐步推理，采集、成功、电量、循环、撞墙及不同位置数均与批量评估完全一致，见 serial_verification.json。种子43仍有三张地图未采完，地图2011、2013、2019分别采到18、17、19个节点，均在x=4000 m边界反复撞墙。本轮没有通过动作屏蔽掩盖此问题，也没有改动边界或奖励规则。

同一验证集Greedy为采集率100%、任务成功率70%、平均剩余额定电量26.459%。新表示已大幅改善短程DQN，但没有证据显示超过Greedy。目标方向编码显式加入了最近目标选择这一任务先验，应在方法中说明，不应把改进全部归因于通用DQN本身。

因此保留此版本作为后续小范围验证候选，暂不启动全部训练；仍需核验其他训练种子、M3E及其他半径，尤其检查边界失效。当前结果不是对旧64维模型的无条件替换结论。

剩余电量以额定总电量为分母；最后动作允许略超任务预算，因此可能略低于20%。图中红圈只是终点，不代表成功返航。

## 文件与运行状态

本轮短训练结束，不启动全部训练，不覆盖旧结果。原始模型、曲线和日志位于 work/goal_direction_4000m；summary.csv、all_results.json、paired_changes.json 可逐组核对；comparison.png 为均值与种子范围，trajectories.png 使用预先固定的地图2000、种子42。
'''
    (dest/'对照结果.md').write_text(report,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(dest)


if __name__=='__main__':main()
