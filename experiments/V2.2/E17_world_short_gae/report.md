# V2.2-E17 世界系短 GAE/rollout 单因素对照

2026-12-30 UTC+8，承 E15/E16，基线 1dfd691。Codex 编码，Hermes 在 Colab T4 执行；相对 E15 只把整回合 GAE/rollout 改回原 PPO（γ=0.99、rollout=2000、λ=0.95、mini-batch=100、epochs=5），其余同 E15，无课程。见 [方案](plan.md)、[配置](config.yaml)、[冻结](freeze.txt)、[汇总](results/summary.json)。

**结论：两次严重告警暂停后停止，未达 160k，无 160k 门禁评估；已评估 40k/80k 均 W=0/50。** 不续跑、不扩种子、未启封。

环境：Colab T4，Python 3.13.18，torch 2.14.1+cu130，numpy 锁定 2.2.6；9/9 单测 3.889 s。attempt 1 在 67040 步触发 2 路 circling 严重告警暂停；核对后 resume 1 次，attempt 2 在 104848 步再次触发 2 路 circling 严重告警暂停（累计 5200 更新，峰值 CUDA 31.1 MiB）；按无上限重试禁令停止，未作第 3 次恢复。累计 0.15 CU（198.64→198.49），已 stop Active 0。

|dev50|W|F|collection|discovery|coverage|覆盖450|平均发现|D20@450|末段触边|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|40k|0/50|0/50|0.382|0.383|0.3732|0.373|7.64|0|99.97%|
|80k|0/50|0/50|0.388|0.389|0.3784|0.378|7.76|0|56.75%|

160k 未到达，G1/G2 记为未通过/停止（paused）；无可评 best final 160k。

**2×2 对照（seed42；均未过 G1）**：

|动作空间 × GAE|长 GAE（γ.995/9600）|短 GAE（γ.99/2000）|
|---|---|---|
|极坐标|E13 0/50：cover .439 / 发现 9.00 / 触边 92.15%|E16 0/50：cover .689 / 发现 14.02 / 触边 56.97%|
|世界系|E15 0/50：cover .385 / 发现 8.04 / 触边 67.83%|E17 0/50（80k 暂停）：80k cover .378 / 发现 7.76 / 触边 56.75%|

短 GAE 对极坐标明显改善搜索，对世界系未见改善并在 67k/105k 触发严重 circling 暂停（与历史 E01 世界系短 GAE 66,592 步绕圈暂停一致）；四格均未过 G1，动作空间与 GAE 的交互存在但单种子单臂不能定量分解。

限制：paused 结果保留；离线报告/权重/逐步数据留本地运行目录（哈希见 local_only.txt），未入 Git。

~~~sh
python -B -m unittest v22_fog.test_e17
python -B -m v22_fog.e17 train --authorized --cloud --out outputs/V22/E17
python -B -m v22_fog.e17 report --quick --out outputs/V22/E17
~~~
