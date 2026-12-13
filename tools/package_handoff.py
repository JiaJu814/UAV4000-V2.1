"""Build a concise, portable conversation handoff; do not train or delete data."""
import sys,json,hashlib,shutil,zipfile,platform
from pathlib import Path
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch,numpy,matplotlib
from uav92.config import get_spec,environment_config
from uav92.training_config import TrainConfig

NAME='UAV4000_DQN_交接_20261214'
STAGE=ROOT/'exports'/NAME


def put(relative,text):
    dest=STAGE/relative;dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(text,encoding='utf-8')


def copy(relative):
    source=ROOT/relative;dest=STAGE/relative
    if not source.is_file():raise FileNotFoundError(source)
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)


def build():
    if STAGE.exists():raise RuntimeError('Handoff stage already exists; do not overwrite')
    STAGE.mkdir(parents=True)
    for folder in ('uav92','tools'):
        for p in (ROOT/folder).rglob('*.py'):copy(p.relative_to(ROOT))
    for p in (ROOT/'reports').rglob('*'):
        if not p.is_file():continue
        if 'model_free_dqn_4000m' in p.parts:
            copy(p.relative_to(ROOT))
        elif p.suffix.lower() in ('.md','.csv') or (p.suffix=='.json' and p.stat().st_size<1000000):
            copy(p.relative_to(ROOT))
        elif p.name in ('trajectories.png','comparison.png','trajectory_comparison.png'):
            copy(p.relative_to(ROOT))
    for p in (ROOT/'work/symmetric_dqn_4000m').rglob('*'):
        if p.is_file() and p.suffix in ('.pt','.json','.log'):copy(p.relative_to(ROOT))
    for folder in ('goal_direction_4000m/G1E1_seed42','goal_direction_4000m/G1E1_seed43',
                   'boundary_fix_4000m/M1_seed42','boundary_fix_4000m/M1_seed43'):
        for name in ('weights.pt','result.json','curve.json'):copy(Path('work')/folder/name)
    selected={'protocol.json','normalization_protocol.json','lookahead_protocol.json',
              'diagnosis.json','td_by_direction.json','state_reward_probe.json','greedy_validation.json',
              'frozen_comparison.json'}
    for group in ('dqn_factors_4000m','state_exploration_4000m','goal_direction_4000m',
                  'boundary_fix_4000m','legal_cycle_4000m'):
        for p in (ROOT/'work'/group).rglob('*.json'):
            if p.name in selected or p.name in ('result.json','curve.json'):copy(p.relative_to(ROOT))
    for p in (ROOT/'outputs/uav4000/greedy_20261213_213558').rglob('*'):
        if p.is_file() and p.suffix in ('.json','.csv'):copy(p.relative_to(ROOT))
    put('README.md','''# UAV 4000 m 实验会话精简交接包

整理日期：2026-12-14（北京时间）。这是压缩整理，不是完整逐字聊天记录。

建议阅读顺序：

1. [01_会话精简.md](01_会话精简.md)：目标、决策与方案演变。
2. [02_当前参数与结论.md](02_当前参数与结论.md)：当前模型、指标、有效/失败方案。
3. [03_换机复现.md](03_换机复现.md)：安装依赖、打开PyCharm、加载权重验证。
4. [04_给新会话的接续提示词.md](04_给新会话的接续提示词.md)：可直接粘贴给另一台电脑上的助手。
5. [最新详细对照](reports/model_free_dqn_4000m/纯DQN修复与小规模对照.md)。

最新有效版本是 `uav92/context_normalized_dqn.py`。它是模型自由DQN，只调整节点输入块尺度；没有一步模型前瞻。默认主批训练入口尚未接入该版本，不能把旧默认入口当作新版本。

本包包含源码、全部10个最新小试模型、必要旧对照模型、关键报告、逐图结果、配置与哈希。没有复制虚拟环境、1.23GB早期训练归档或启动任何训练。

本包中的权重用于分析和推理。未保存优化器/回放/完整随机状态，不支持精确断点续训。最后工作状态是仅完成小试，全部训练尚未启动。
''')
    put('01_会话精简.md','''# 本会话精简记录

## 研究目标与约束

用户研究DJI M4E/M3E在离散二维地图上的节点采集与电量约束，先做仿真和算法对照，后续再考虑二维到三维实验。用户关心真实物理参数依据、采集率、预算内返航降落、剩余电量、轨迹图、PyCharm运行和终端详细日志。

用户要求保留DQN算法，不能将模型前瞻后的结果包装成纯DQN，不能暗改地图、奖励、能耗或其他参数；目前只做小规模诊断，不跑全部训练。曾计划让本地Qwen3.8-27B UD-IQ4_XS分段编程以避免输出截断。其部署和模型命名不属于本包已验证内容。

## 主要决策演变

1. 最初讨论两机型参数、采集器重量/功耗、电池与20%预留。预留是任务预算之外保留的电量，不是降落动作一次消耗20%。负任务预算允许保留，最终应报告额定总电量百分比，如19.953%。
2. 原通信半径0/5/10/15m在50m离散网格上无法区分覆盖效果，后续实际代码改为0/50/75/100m。它们是仿真水平采集半径，不是遥控图传距离；不要称官方无线通信半径。
3. 曾讨论400m地图；实际旧训练使用更大地图，用户发现图轴4000m，要求停止并归档，之后依次测试2000、2500、3000、3500、4000m。最终保留4000m以形成电量无法完成任务的风险。当前代码为81×81个位置、80段50m间隔，跨度4000m。
4. 多算法框架包含DQN、DoubleDQN、DuelingDQN、PPO及Greedy。整套计划104项。过去曾运行多个并行训练并做推理/日志提速，但这些记录不代表当前新设置已完成全部训练。
5. 早期大地图和400m结果归档到原电脑桌面，项目保留源码。详见reports/训练结果归档记录.md。旧归档不包含在精简包中。
6. 4000m Greedy测试表明节点大多可采完，但部分地图不足以全采后返回并降落。采集完成不等于任务成功，不能把轨迹红圈当作返航成功标志。
7. DQN出现只采一两点并长期循环，实际往往耗尽预算停机，并非主动返航。检查了地图、状态掩码、坐标、回放、TD及终止处理，未发现一个足以解释全部失败的简单符号错误。
8. 原64维节点输入按随机编号排列，近邻排序改善监督探针的学习难度，但单项排序、增强距离奖励、快速ε衰减和持续方向探索均未单独解决循环。
9. 追加当前目标方向sign(dx)、sign(dy)，形成66维状态。采完后方向指向基地。结合持续8步探索，小试采集率升至99.25%，但种子43在三张地图东边界持续撞墙。
10. 目标在西侧、方向编码正确，网络却把向东Q值排第一。统一边界动作约束消除撞墙，却变成合法相邻格往返，平均结果反而下降。
11. 精确复现训练及回放，确认故障状态中原Q排序与其一步TD目标相反，存在局部拟合/泛化误差。方向分层回放效果更差，不采用。
12. 加入已知模型的一步前瞻可明显改善，但这属于模型辅助DQN。用户明确要求回到纯DQN，此方案只保留作历史对照。
13. 最新一轮尝试x/y对称编码，效果变差，不采用。有效方案仅将20节点的坐标与掩码输入块乘1/√20，在相同预算下重新训练，保留原DQN、均匀回放和直接Q值动作选择。两个种子小试均100%采集、70%任务成功、0循环/撞墙。

## 最新结论与不能混淆的地方

- 有效候选：`context_normalized_dqn.py`，不是前瞻、不是Double/Dueling，也没有靠强制朝目标移动或反循环规则得到0循环。
- 最新小试仅M4E、0m半径、两个种子42/43、各4万步、20张验证图。M3E及其他半径尚未验证有效修复。
- 改进后达到同验证集Greedy水平，没有证据证明超过Greedy。
- 验证地图2000—2019已多轮调试使用，不是独立最终测试集。1000—1049也已经用于Greedy/地图规模选择；最终论文应另定未用于选择的新地图种子。
- 原默认批训练代码仍是旧路径，尚未将最新预处理统一接入四种RL算法。开始正式实验前必须明确统一的状态接口与公平比较方式，目前没有执行该变更或全部训练。
''')
    specs={name:asdict(get_spec(name)) for name in ('DJI M4E','DJI M3E')}
    put('parameters_snapshot.json',json.dumps(dict(environment=environment_config(),drones=specs,
        training_defaults=asdict(TrainConfig()),pilot_overrides=dict(steps=40000,seeds=[42,43],drone='DJI M4E',radius_m=0)),ensure_ascii=False,indent=2))
    physics='\n'.join(f"| {key} | {specs['DJI M4E'][key]} | {specs['DJI M3E'][key]} |" for key in
        ['initial_full_energy_j','task_available_energy_j','reserve_energy_j','cruise_power_20ms_w',
         'hover_power_w','step_energy_j','collection_energy_j','takeoff_energy_j','landing_energy_j'])
    put('02_当前参数与结论.md','''# 当前代码参数与实验结论

以本包源码和最新报告为准。历史设计稿不等于当前配置。以下是仿真冻结值，不将20m/s功率、外挂起降等未经真机验证的量写成官方实测性能。

地图4000×4000m，步长50m，20节点，基地(0,0)，动作东/南/西/北。训练地图种子0—99；最近诊断验证2000—2019。半径0/50/75/100m。水平速度20m/s，固定操作高度50m，采集时间2s，电量预留20%，最大600步。

| 代码字段（能量J、功率W） | M4E | M3E |
|---|---:|---:|
'''+physics+'''

任务预算先排除20%预留，起飞再扣能量。每移动50m耗时2.5s，扣移动能量；采集额外扣2s悬停及采集器能耗。降落扣固定起降模型计算出的能量。最后动作允许略超任务预算，因此总电量可能略低于20%，并不表示降落扣了20%。

成功：全采20节点、回到基地、扣降落能量后任务预算非负。没有部分采集后自主提前返航动作。第五动作没有加入，仍四个移动动作。

奖励：20×本次采集数 −0.001×本步移动/采集能耗 +0.2×到移动前选定最近目标的网格距离减少量；撞墙−2，成功+150，失败−100。没有循环惩罚。等距目标取原编号最小者，已采节点相对坐标置零。Greedy先走横轴。

当前有效状态：位置2、电量/返航成本2、目标相对坐标40、掩码20、最近目标方向2，共66维。仅节点块[4:64]乘1/√20；位置、电量、返航成本和最后两个方向值不缩放。

网络66→256→256→4，83972参数。gamma=.99、lr=.0001、batch256、回放100000、warmup10000、每4环境步更新、每1000步同步目标网络、梯度裁剪10。epsilon1→.05、200000步衰减；世界坐标持续8步探索。每组小试40000环境步、7500次更新、每10000步评估。

整套默认每RL任务500000步，训练种子42/43/44；2机型×4半径×(4算法×3种子＋1Greedy)=104项，96个RL训练任务。PPO参数见parameters_snapshot.json和uav92/training_config.py，本轮未重训PPO。

| 同20张验证图、两个种子均值 | 采集率 | 任务成功率 | 两步循环 | 平均剩余总电量 |
|---|---:|---:|---:|---:|
| 原66维纯DQN输入 | 99.25% | 62.5% | 2.699% | 25.987% |
| 仅节点块缩放，纯DQN | 100% | 70% | 0% | 26.459% |
| Greedy，供参考 | 100% | 70% | 0% | 26.459% |

缩放后两个种子各20回合均采齐；总40回合28回合全采返航成功。种子43原地图2011/2013/2019均成功，剩电32.821%/21.715%/24.116%。零循环只限当前验证，不能保证所有地图。

4000m的两机型、四半径Greedy的50地图结果另见reports/UAV4000-baseline.md，地图种子1000—1049；不要与上述20图均值混用。
''')
    put('03_换机复现.md','''# 换机分析与复现

## 先建新环境

将整个ZIP解压。在PyCharm中打开解压后的根目录。新建Python3.11虚拟环境并选择它作为解释器，不复制原机.venv-gpu或.idea。原虚拟环境借用了D盘另一项目的site-packages，在新电脑不能直接使用。

Windows PowerShell示例，在包根目录执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_handoff.txt
.\.venv\Scripts\python.exe tools\handoff_evaluate.py --seed 43
.\.venv\Scripts\python.exe tools\handoff_evaluate.py --seed 42
```

这些命令需要网络安装依赖，本包不含离线安装轮子。CPU即可评估；无需CUDA。若另行选择CPU版PyTorch，只需保持兼容的2.9.1版本。原环境版本见environment_observed.json。

## 验证脚本只推理、不训练

`tools/handoff_evaluate.py`默认载入已保存的有效纯DQN种子43，在20张验证图上逐步推理；输出终端详细指标、analysis_outputs/seed43/summary.json、per_map.json和trajectory.png。seed42同理。

预期两种子均采集率100%、任务成功率70%、循环0%、撞墙0%、平均剩电约26.45943%。summary中的all_reference_metrics_match应为true。模型和数据路径均相对本包根目录，不需要E:/DSH或D盘历史目录。

地图由代码种子生成，不依赖外部图像或传感器数据。两个有效权重在work/symmetric_dqn_4000m/N1_seed42与N1_seed43。它们仅含online权重和元数据，没有优化器、回放、目标网络或完整随机状态，不能精确断点续训。

## 如需后续训练

本包没有启动任何训练。先核对最新方案与公平比较接口，再单独授权下一轮训练。原uav92/train_eval.py及队列工具默认仍为旧实现，不会自动采用节点块缩放；其104项队列不应被当成“最新方案一键复现”。

历史小试工具有拒绝覆盖的保护，且可能依赖未带齐的历史结果，不是全部都可直接重新运行。跨机可直接运行并已验证的是handoff_evaluate.py；最新4万步小试源码compare_context_normalization.py可供审查，重新试训应指定新结果目录并核对配置，不能覆盖已有证据。

requirements_handoff.txt覆盖最新DQN评估与核心数值代码，不承诺历史PDF/Excel/本地模型部署工具的全部可选依赖。

## 包的范围

包含uav92、tools源码，最新10个小试模型及4个必要旧对照权重，关键报告、配置、逐图结果、Greedy4000数据。
未包含原机虚拟环境、IDE配置、完整聊天逐字稿、旧PDF、外部本地LLM、早期1.23GB训练ZIP、2000m旧试训权重及所有历史失败候选权重/回放NPZ。因此不宣称可独立精确重现全部历史训练。

早期大归档原位置D:/Desktop/UAV_training_results_20261213_202007.zip，SHA256为6259c2619c83905d3cead72b2692ce22e9ef7183254a497a9f2a72cfdeba83f9；如需这些旧实验须另行复制。
''')
    put('04_给新会话的接续提示词.md','''请先阅读本交接包README.md、01_会话精简.md、02_当前参数与结论.md和reports/model_free_dqn_4000m/纯DQN修复与小规模对照.md，再检查当前源码与保存结果，暂不修改或启动全部训练。

项目研究DJI M4E/M3E离散节点采集。当前4000×4000m地图，81×81位置、50m步长、20节点、20%电量预留，4动作，采集完还须回基地并支付降落能量。半径是0/50/75/100m仿真采集半径，不是遥控图传距离。

我要求保留模型自由DQN，不能用模型前瞻或Greedy动作替换后称纯DQN，不能暗改地图、奖励、能耗或其他超参数。最新有效候选是context_normalized_dqn.py，只把66维输入的节点坐标和掩码[4:64]乘1/√20。原DQN更新、均匀真实回放、网络和已确定的持续8步探索不变；没有模型查询、边界贪心屏蔽或反循环规则。

最新小试仅M4E、R0，种子42/43各4万步，在验证种子2000—2019上均100%采集、70%返航降落成功、0循环/撞墙，平均剩电26.459%。已修复种子43的三张原故障图。该验证集被反复调参，不能当最终独立测试集，也未证明超过Greedy或适用于M3E/其他半径。

可先运行tools/handoff_evaluate.py加载权重验证，明确这是推理而非重新训练。主批训练入口尚未接入最新预处理，不能直接开104项队列。请先根据现有数据分析下一步验证计划，保持方案改动透明；先不要跑全部训练。
''')
    put('requirements_handoff.txt','torch==2.9.1\nnumpy==2.2.6\nmatplotlib==3.10.3\n')
    put('environment_observed.json',json.dumps(dict(python=sys.version,platform=platform.platform(),
        torch=torch.__version__,numpy=numpy.__version__,matplotlib=matplotlib.__version__,
        note='Observed original environment only; dependencies must be installed on the new computer'),indent=2))
    print(json.dumps(dict(stage=str(STAGE),files=sum(1 for p in STAGE.rglob('*') if p.is_file()),
        bytes=sum(p.stat().st_size for p in STAGE.rglob('*') if p.is_file())),ensure_ascii=False))


def finish():
    receipt=STAGE/'PORTABILITY_CHECK.json'
    if not receipt.exists():raise RuntimeError('Verify staged checkpoint evaluation before finalizing')
    records=[]
    for p in sorted(STAGE.rglob('*')):
        if p.is_file() and p.name!='MANIFEST.json' and '__pycache__' not in p.parts:
            data=p.read_bytes();records.append(dict(path=p.relative_to(STAGE).as_posix(),size=len(data),sha256=hashlib.sha256(data).hexdigest()))
    put('MANIFEST.json',json.dumps(dict(date='2026-12-14',description='Condensed conversation handoff, not verbatim transcript',files=records),ensure_ascii=False,indent=2))
    archive=ROOT/'exports'/f'{NAME}.zip'
    if archive.exists():raise RuntimeError('Refusing to overwrite final ZIP')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rec in records:z.write(STAGE/rec['path'],f"{NAME}/{rec['path']}")
        z.write(STAGE/'MANIFEST.json',f'{NAME}/MANIFEST.json')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for rec in records:
            data=z.read(f"{NAME}/{rec['path']}")
            assert len(data)==rec['size'] and hashlib.sha256(data).hexdigest()==rec['sha256']
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix('.zip.sha256').write_text(f'{digest}  {archive.name}\n',encoding='utf-8')
    print(json.dumps(dict(archive=str(archive),size_bytes=archive.stat().st_size,files=len(records)+1,
        sha256=digest,crc_and_all_member_hashes_verified=True),ensure_ascii=False,indent=2))


if __name__=='__main__':
    finish() if '--finalize' in sys.argv else build()
