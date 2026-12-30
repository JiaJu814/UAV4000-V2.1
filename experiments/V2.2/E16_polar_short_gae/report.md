# V2.2-E16 · 极坐标短 GAE/rollout 单因素对照

2026-12-30 UTC+8，承 E13/E15，基线 ac40f29。Codex 编码，Hermes 在 Colab T4 执行；仅把 E13 的整回合 GAE/rollout 改回原 PPO（γ=0.99、rollout=2000、λ=0.95、mini-batch=100、epochs=5），保留 E12 极坐标映射与其余配置，无课程。见 [方案](plan.md)、[配置](config.yaml)、[冻结](freeze.txt)、[汇总](results/summary.json)、[门禁](results/gates.json)。

**结论：G1 四项全未过、W=0/50，G2=停止。** 相比 E13 长 GAE 极坐标明显改善搜索（cover450 0.689 vs 0.439、发现 14.02 vs 9.00、末段触边 56.97% vs 92.15%），但未达 G1；未续 320k、未扩种子、未启封。

环境：Colab T4，Python 3.13.18，torch 2.14.1+cu130，numpy 锁定 2.2.6；8/8 单测 1.950 s。1 attempt 完成 160000 步 / 8000 更新 / 无严重告警暂停（513 no_rx，0 severe），峰值 CUDA 31.1 MiB；累计 0.15 CU（198.79→198.64），已 stop Active 0。

|dev50|W|F|collection|discovery|coverage|failed|
|---|---:|---:|---:|---:|---:|---|
|40k|0/50|0/50|0.366|0.366|0.3695|50 not_found_all|
|80k|0/50|0/50|0.480|0.480|0.4583|50 not_found_all|
|160k|0/50|0/50|0.760|0.760|0.7479|50 not_found_all|

160k 门禁：cover450 0.6890（要求≥0.80）、mean_found450 14.02（≥17）、d20_450 0.0（≥0.20）、tail_wall_pct 56.97%（<5%）全 FAIL；best_step=160000，actor_sha256 `fffb51c55da97c5f...`（完整见 summary.json）。

三臂对照（均 seed42/160k/0/50）：E13 极坐标+长 GAE（cover .439 / 发现 9.00 / 触边 92.15%）→ E16 极坐标+短 GAE（.689 / 14.02 / 56.97%）→ E15 世界系+长 GAE（.385 / 8.04 / 67.83%）。长 GAE/rollout 对极坐标明显有害；短 GAE 仍出现 57% 末段触边与 0 找齐，瓶颈不止一个因素，单种子单臂不能单独归因。

限制：离线报告/权重/逐步数据留本地运行目录（哈希见 local_only.txt），未入 Git。

~~~sh
python -B -m unittest v22_fog.test_e16
python -B -m v22_fog.e16 train --authorized --cloud --out outputs/V22/E16
python -B -m v22_fog.e16 report --quick --out outputs/V22/E16
~~~
