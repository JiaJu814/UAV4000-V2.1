# V2.2-E15 世界系单因素先导

2026-12-30 UTC+8，承 E14，基线 2ac9fa0。Codex 编码，Hermes 在 Colab T4 执行；仅把 E13 的机体系极坐标换回世界系（tanh 输出直接作 world action），其余同 E13：PPO/M3E/R600/85 维/seed42/16 路/160k/γ=0.995/rollout=9600/λ=0.95/无课程。见 [方案](plan.md)、[配置](config.yaml)、[冻结](freeze.txt)、[汇总](results/summary.json)、[门禁](results/gates.json)。

**结论：G1 四项全未过、W=0/50，G2=停止。** 未续 320k、未扩种子、未启封。

环境：Colab T4，Python 3.13.18，torch 2.14.1+cu130，numpy 锁定 2.2.6；6/6 单测 4.654 s。1 次自动暂停（153376 步，严重告警：2 路 circling），核对原因后 `--resume` 1 次完成 160000 步 / 7680 更新 / 2 attempts，峰值 CUDA 47.6 MiB；累计 0.16 CU（198.95→198.79），已 stop Active 0。

|dev50|W|F|collection|discovery|coverage|failed|
|---|---:|---:|---:|---:|---:|---|
|40k|0/50|0/50|0.289|0.289|0.2844|50 not_found_all|
|80k|0/50|0/50|0.359|0.360|0.3408|50 not_found_all|
|160k|0/50|0/50|0.402|0.402|0.3849|50 not_found_all|

160k 门禁：cover450 0.3849（要求≥0.80）、mean_found450 8.04（≥17）、d20_450 0.0（≥0.20）、tail_wall_pct 67.83%（<5%）全 FAIL；best_step=160000，actor_sha256 `fff9251f8be76bce51f3360f3132b54c5836c4483532b10ce5809632a20ca108`。

对照：与 E13 极坐标相比，世界系 160k 末段触边较低（67.8% vs 92.2%），但 cover450 更低（0.385 vs 0.439）、发现更少（8.04 vs 9.00），同样 0/50 且发现后基本采完（collection=discovery）。两臂在相同长 GAE/rollout 配置下都失败并出现贴边绕圈/钉墙，说明 E13 塌缩不能单独归因极坐标映射；极坐标与长 GAE/默认动作叠加使钉墙更严重（E14：pinned 极坐标外向率 1.0）。单种子单臂，不能分解 γ/rollout/基线差异。

限制：自动告警暂停后手动 resume 一次，非自动重试；离线报告/权重/逐步数据留本地运行目录（哈希见 local_only.txt），未入 Git。

~~~sh
python -B -m unittest v22_fog.test_e15
python -B -m v22_fog.e15 train --authorized --cloud --out outputs/V22/E15
python -B -m v22_fog.e15 report --quick --out outputs/V22/E15
~~~
