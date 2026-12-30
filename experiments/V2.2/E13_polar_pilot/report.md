# V2.2-E13 · 机体系极坐标纯 RL 先导

2026-12-30 UTC+8，承 E12，基线 df94941。Codex 编码，Hermes 在 Colab T4 执行；保留 E12 冻结映射，无课程。见 [方案](plan.md)、[配置](config.yaml)、[冻结](freeze.txt)、[汇总](results/summary.json)、[门禁](results/gates.json)。

**结论：G1 四项全未过、W=0/50，G2=停止。** 未续 320k、未扩种子、未启封。

环境：Colab T4，Python 3.13.18，torch 2.14.1+cu130，CUDA 13.0；镜像 numpy 2.4.6，运行前锁定 2.2.6。6/6 单测通过（2.019 s）；monitor 8765 与 TensorBoard 正常。1 attempt 完成 160000 步、7680 更新，357.7 s，455.55 steps/s，峰值 CUDA 47.6 MiB，无异常退出；累计 0.19 CU（199.14→198.95），结束后 Active 0。

|dev50|W|F|collection|discovery|coverage|failed|
|---|---:|---:|---:|---:|---:|---|
|40k|0/50|0/50|0.498|0.498|0.4818|50 not_found_all|
|80k|0/50|0/50|0.402|0.402|0.4043|50 not_found_all|
|160k|0/50|0/50|0.456|0.456|0.4479|50 not_found_all|

160k 门禁：cover450 0.4389（要求 ≥0.80）、mean_found450 9.00（≥17）、d20_450 0.0（≥0.20）、tail_wall_pct 92.15%（<5%），全部 FAIL；best_step=160000，actor_sha256 `11989bb46005114d7af9d3a43a96674306b5ffaf94d9ba07c9462a4b1dd7e512`。

失败形态：50/50 超时且 not_found_all；160k 每图平均 discovered=collected 9.12/20（发现后基本采完），walls 均 364/600 步；47/50 终点在边界，43/50 末 120 步全触边（多图停在角点如 (0,4000)）。训练早期即钉墙（40k 末段触边已 90.2%），非仅末段退化。

限制与下一步：单种子单臂、无世界系同期对照，不能分解极坐标映射/整回合 GAE 各自贡献；160k 未收敛/早钉墙的机制（默认动作 10 m/s 前飞、相对航向与边界清零的组合）待零训练诊断。建议先查 160k 权重动作/航向分布与钉墙轨迹，再决定是否改参数化或回到世界系单因素。训练/监控/断点/报告格式已验证；离线交互报告与权重留在本地运行目录（哈希见 local_only.txt），未入 Git。

~~~sh
python -B -m unittest v22_fog.test_e13
python -B -m v22_fog.e13 train --authorized --cloud --out outputs/V22/E13
python -B -m v22_fog.e13 report --quick
~~~
