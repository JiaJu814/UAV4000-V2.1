# 接手 UAV4000

## 2026-12-31 · 未审查 · 257 · V2.2-E24 奖励重平衡 + 机体系探索/边界感知（101 维 + H3）160k 突破

[报告](../experiments/V2.2/E24_ego_frontier_obs/report.md) · [汇总](../experiments/V2.2/E24_ego_frontier_obs/results/summary.json)。Colab T4 本轮 E23+E24 共 0.33 CU（196.90→196.57，Active 0；0 circling、0 暂停）：160k 实现 `cover450 0.8731`、`发现450 17.38`、`末段触边 1.07%`、终局覆盖 `94.8%`、采集 `97.5%`、`31/50` 全采、`0/50` 角点终停、`r_eval +107.1`；G1 通过 3/4，仅 `d20_450 0.08` 与全采后返航（`no_return=31`）待补齐机体系目标/返航方向。E23+E24 归档本地待推（回复 `推`）。

## 2026-12-31 · 未审查 · 256 · V2.2-E23 探索奖励重平衡（85 维 + H0）160k 单因素对照（G1 FAIL）

[报告](../experiments/V2.2/E23_reward_rebalance/report.md) · [汇总](../experiments/V2.2/E23_reward_rebalance/results/summary.json)。仅放大 `r_train` 覆盖/发现权重（`80/1.5/30`），160k `cover450 0.5451`、`末段触边 85.48%`，G1 未过。本地待推。

## 2026-12-31 · 未审查 · 255 · V2.2-E22 E16 极坐标短 GAE 320k 单因素对照（G1 FAIL）

[报告](../experiments/V2.2/E22_e16_320k/report.md) · [汇总](../experiments/V2.2/E22_e16_320k/results/summary.json)。Colab T4 本轮 E21+E22 共 0.78 CU（197.68→196.90，Active 0）：E16 延至 320k 在 160k 达峰值（`0.5242 / 5.92% / -48.6`）、240k `0.4428 / 5.37%`（94.2% 内区飞 16 km）、320k 退化至 `0.4192 / 68.65%`，G1 未过。证伪步数不足，锁定内区避墙兜圈奖励错配与全局探索规划瓶颈。E21+E22 归档本地待推（回复 `推`）。

## 2026-12-31 · 未审查 · 254 · V2.2-E21 混合航向解锁（H3 + 87 维）160k 验证（G1 FAIL）

[报告](../experiments/V2.2/E21_polar_h3_boundary/report.md) · [汇总](../experiments/V2.2/E21_polar_h3_boundary/results/summary.json)。0 CU 预检：H3 全过探针；E16 单面贴墙 `79.26%` 仍在往外飞。160k 实跑 `cover450 0.4872`、末段触边 `24.05%`、`0/50` 角点终停、`r_eval -461.9`，G1 未过。本地待推。

## 2026-12-31 · 未审查 · 253 · V2.2-E20 极坐标马尔可夫化（H2 + 87 维）160k 验证（G1 FAIL）

[报告](../experiments/V2.2/E20_polar_markov/report.md) · [汇总](../experiments/V2.2/E20_polar_markov/results/summary.json)。Colab T4 本轮 E19+E20 共 0.27 CU（197.95→197.68，Active 0）：8/8 单测、160k/80 更新、294.4s、0 暂停。40k `0.312` → 80k `0.380` → 160k 退化至 `cover450 0.1805`、发现 `3.88`、末段触边 `100.0%`（50/50 终停东南角），G1 未过、G2 停止。证伪全局无锚定指令轴 `H2`（内区相位滑脱）。E19+E20 归档本地待推（回复 `推`）。

## 2026-12-31 · 未审查 · 252 · V2.2-E19 极坐标航向解锁与 E16 冻结诊断

[报告](../experiments/V2.2/E19_heading_unlock/report.md) · [汇总](../experiments/V2.2/E19_heading_unlock/results/summary.json)。零训练 450 回合：三规则动力学等价；东北角与单面北墙探针唯 `H2` 双通；E16 160k 触边 `56.97%` 拆解为单面贴墙 `47.32%` + 角点锁死 `9.65%`。本地待推。

## 2026-12-30 · 未审查 · 251 · V2.2-E18 零中心极坐标零训练诊断

[报告](../experiments/V2.2/E18_zero_center_polar/report.md) · [汇总](../experiments/V2.2/E18_zero_center_polar/results/summary.json)。7/7 单测、零训练回放 E14 原始动作：M1 消 pinned 外向但全步零速 69%/死区半轴；M2 无死区、pinned 均速 9.57→0.86 但外向仍 1.0。E18 归档本地待推（回复 `推`）。

## 2026-12-30 · 未审查 · 250 · V2.2-E17 世界系短 GAE/rollout 单因素对照（暂停终止）

[报告](../experiments/V2.2/E17_world_short_gae/report.md) · [汇总](../experiments/V2.2/E17_world_short_gae/results/summary.json)。Colab T4 0.15 CU（198.64→198.49，Active 0）：9/9 单测；67,040 与 104,848 步两次 2 路 circling 严重告警暂停后停止（未达 160k）。40k/80k 均 0/50；2×2 四格均未过 G1。E17 归档本地待推（回复 `推`）。

## 2026-12-30 · 未审查 · 249 · V2.2-E16 极坐标短 GAE/rollout 单因素对照（G1 FAIL）

[报告](../experiments/V2.2/E16_polar_short_gae/report.md) · [汇总](../experiments/V2.2/E16_polar_short_gae/results/summary.json)。Colab T4 0.15 CU（198.79→198.64，Active 0）：8/8 单测、160k/8000 更新、无严重告警暂停。160k cover450 0.689、发现 14.02、末段触边 56.97%，G1 全未过、G2 停止；较 E13 长 GAE 明显改善但仍钉墙。E16 归档本地待推（回复 `推`）。

## 2026-12-30 · 未审查 · 248 · V2.2-E15 世界系先导完成（G1 FAIL）

[报告](../experiments/V2.2/E15_world_control/report.md) · [汇总](../experiments/V2.2/E15_world_control/results/summary.json)。Colab T4 0.16 CU（198.95→198.79，Active 0）：暂停 1 次（153376 步 circling）后 resume 1 次完成 160k/7680 更新。dev50 40k/80k/160k 均 0/50；160k cover450 0.385、发现 8.04、D20 0、末段触边 67.83%，G1 全未过、G2 停止；与 E13 极坐标同败，极坐标钉墙更重。E14+E15 归档本地待推（回复 `推` 提交推送）。

## 2026-12-30 · 未审查 · 247 · V2.2-E14 E13 冻结策略诊断

[报告](../experiments/V2.2/E14_e13_diag/report.md) · [汇总](../experiments/V2.2/E14_e13_diag/results/summary.json)。Colab T4 零训练 3 档×dev50：动作近零不饱和，零速 21/50/43%，碰壁率 61%（末段 92%），45/50 终点角点；零速时转向但不改航向，pinned 极坐标外向 1.0。本地待推。

## 2026-12-30 · 未审查 · 246 · V2.2-E13 极坐标纯 RL 先导完成（G1 FAIL）

[报告](../experiments/V2.2/E13_polar_pilot/report.md) · [方案](../experiments/V2.2/E13_polar_pilot/plan.md) · [配置](../experiments/V2.2/E13_polar_pilot/config.yaml) · [汇总](../experiments/V2.2/E13_polar_pilot/results/summary.json)。Colab T4 0.19 CU（199.14→198.95，Active 0）：6/6 单测、160k 步、7680 更新、357.7 s。dev50 40k/80k/160k 均 0/50 找齐与全采；160k cover450 0.439、mean_found 9.00、D20 0.0、末段触边 92.15%，G1 全未过、G2 停止；47/50 终点在边界、43/50 末 120 步全触边；平均 found=collected 9.12/20。未续 320k、未扩种子。E13 归档与对 docs 改动本地待推（回复 `推` 提交推送）。

## 2026-12-30 · 未审查 · 245 · V2.2-E12 零训练动作等价检查

[报告](../experiments/V2.2/E12_action_space/report.md) · [方案](../experiments/V2.2/E12_action_space/plan.md) · [配置](../experiments/V2.2/E12_action_space/config.yaml) · [冻结](../experiments/V2.2/E12_action_space/freeze.txt)。Colab T4 CPU 复算（0.11 CU），7/7 单测通过；A/B/C/E 通过，D 记录动作分布差异（world 饱和 21.7% vs polar 0；PPO tanh 中位 9.45 vs 6.99 m/s）。Agy 只读 PASS。研究者批示「推，保留 E12 映射，云上跑 E13 160k」；本轮已推送 E12，E13 单种子 160k 云端待执行（≤2.0 CU）。

## 2026-12-30 · 未审查 · 244 · V2.2-E11 零训练搜索与询问审计

[报告](../experiments/V2.2/E11_search_audit/report.md) · [方案](../experiments/V2.2/E11_search_audit/plan.md) · [配置](../experiments/V2.2/E11_search_audit/config.yaml) · [复核](../experiments/V2.2/E11_search_audit/verify.txt) · [E01 结项](../experiments/V2.2/E01_position_channel/report.md)。M3E、600 步，主基准 dev50 的 P0、固定扫描、Frontier、固定找齐后切 P0 均成功 50/50，聚簇压力池分别成功 49/50、10/50、50/50、50/50。历史 DE0 160k 零触边仍 0/50 找齐。闭环 Q2 在均匀额外漏 2 图，Q3 在聚簇额外漏 2 图。 按 §22 回归 V2.2 纯自主 RL，示范和规则单列。E01 结项，D10 延后，V2.2.1 继续暂停，V2.3 以 C3 和 E140–142 阴性边界封板，D11 停止，D12 只保留极坐标。建议审阅后仅进入 E12 零训练等价检查，E13 暂缓。 本机未提交，0 CU，无训练授权。

## 2026-12-30 00:10 UTC+8 · 研究者批示 1A/2B/3C/4B/5B：V2.2 复盘重制 · 未审查

[本轮问答](dialogues/20261230-0010-Mac-Hermes-v22-replan-decisions.md)。双 AI 复盘 `~/.hermes/uav4000-runs/20261229-2334-v22-diagnosis/summary.md`。回归 V2.2（新实验从 E11 起）；E01 以 1/9 先导 66,592 步暂停+8/9 取消结项；V2.2.1 暂停并入 E11；V2.3 以 C3+阴性边界封板。主问题=纯自主 RL；主基准原均匀 dev50 + 并列聚簇 50 图；分表底线（纯 RL 主表 vs 示范/分层辅助）；先 E11 零训练（0 CU）→E12 极坐标对照→E13 160k 单种子（过门条件续 320k，≤480k/≤2.0 CU）。本轮未提交/推送，未授权训练。

## 2026-12-29 21:20 UTC+8 · 研究者批示：推 + 开 D11 预检 · 未审查

[本轮问答](dialogues/20261229-2120-Mac-Hermes-d11-approval.md)。E140/E141-A/Agy 复核已推 `21f8333`（`a3b8561..21f8333`）。E141-A 门禁 1 项 FAIL → 停 E141-B/C，C3 收官同半径 V2.3；批准启动 D11（600/300 m 双半径）零训练信息增量预检（预备 E142，本机 CPU 0 CU）；正式改题参数待 E142 plan 冻结并与研究者确认。

## 2026-12-29 21:00 UTC+8 · E141-A 预检门禁 1 项 FAIL → 停止 E141-B/C · 未审查

[E141 报告](../experiments/V2.3/E141_hold/report.md) · [门禁](../experiments/V2.3/E141_hold/gates.csv) · Agy 复核 `~/.hermes/uav4000-runs/20261229-1845-e141-discussion/agy_review_e141a_r1.md`（PASS WITH MINOR）。E140 收口归档完成（report/html/ZIP、笔误修正、colab_usage 留存；D04 C3 23.5266 vs E140 22.0899）。E141-A：138 图×16 臂 2208 回合本机 CPU 0 CU；A0==C3 138/138；新 40 图有效动作差异 36/40、oracle 上界 +2.2121、但「≥2 动作各 ≥4 图独占最优」仅 1 个 → **A 阶段 FAIL**。按 §20 停 E141-B/C，保留 C3；无防重刹 H/B 族 oracle 增益 0.0000（B2/H2 40/40 且 D04 41.11/41.09，仅记规则观察、未替换冻结 C3）。141006 失败=活跃批 3 帧窗口闪烁 + 旧批永久豁免叠加。D11 待另批；本轮未提交/推送。

## 2026-12-29 20:35 UTC+8 · 研究者批示 1A/2A/3A/4B/5A：E140 归档 + E141 封顶验证 · 未审查

[本轮问答](dialogues/20261229-2035-Mac-Hermes-e141-decisions.md) · 双 AI 互审 `~/.hermes/uav4000-runs/20261229-1845-e141-discussion/summary.md`。E140 不重跑，按探索性试训+阴性诊断归档；E141 分阶段：A 零训练动作价值预检（本机 CPU，0 CU）→ B 单决策解除等待阈值（独立双网，先 seed 42）→ C 新 100 图确认；云端上限 ≤2.0 CU；失败则 C3 收官转 D11。维持 P1 禁直返。上轮归档推 `a3b8561`；本轮归档与 E140/E141 未提交。

## 2026-12-29 18:15 UTC+8 · 研究者批示：P1 + Colab 试训 C1-RL · 未审查

[本轮问答](dialogues/20261229-1815-Mac-Hermes-p1-c1rl-colab.md)。P1（不改环境，C3 保底）；Colab T4 探针通过（余额 199.43 CU、T4/torch 2.14.1+cu130），授权 E140 C1-RL 小预算试训。上轮归档已推 `a3b8561`。

## 2026-12-29 17:55 UTC+8 · 研究者批示 选1：V2.3 规则线冻结 · 未审查

[本轮问答](dialogues/20261229-1755-Mac-Hermes-rule-freeze.md)。C3 无直返全扫描＝保底基线；P3 记带已知残余风险变体不设默认；不再做 E140。下一轮待拍板：① 协议层 float32 公开/严格双口径根治；② 是否进入 C1-RL 训练。E137/E138/E139 已推送 `6365ba6`/`ca15843`/`dece678`；本轮归档未推送。

## 2026-12-29 17:41 UTC+8 · 未审查 · 235 · E139 零训练修补与消融预检

[E139 报告](../experiments/V2.3/E139_ablation/report.md) · [预注册](../experiments/V2.3/E139_ablation/plan.md) · [配置](../experiments/V2.3/E139_ablation/config.yaml)　§17 继续有效。21/21 门通过。C3、P3 在开发、原压力、随机聚簇和完整夹具上各为 50/50、20/20、20/20、8/8。P3 开发均耗 188.133 kJ，均时 1369.85 s。比 P2+ 省 8.95 s，比 P0+ 多用 20.45 s。137005 与 P0+ 同时返抵但多耗 0.051 kJ。137012 误锁，比 P2+ 多用 752.5 s。CE4 的 C3 仍仅余一步。请 Antigravity 只读复核后续线孤立残余、同批误激活、137012 误锁及 CE4 时间余量。是否采用 L2 待研究者裁决。仅基于 ca15843 的本机工作区，E136 继续冻结，未训练、改版本、提交或推送。

## 2026-12-29 16:50 UTC+8 · 未审查 · 234 · E138 零训练修补预检

[E138 报告](../experiments/V2.3/E138_repair/report.md) · [预注册](../experiments/V2.3/E138_repair/plan.md) · [配置](../experiments/V2.3/E138_repair/config.yaml)　§17 继续有效。12 项门禁均通过。C2、P2+ 在开发、原压力、随机聚簇上分别严格成功 50/50、20/20、20/20，独立列示的五张诊断图各 5/5。P2+ 开发均耗 189.320 kJ、均时 1378.80 s，比 B 省 11.55 s，比 P0+ 多用 29.40 s。CE4 首停仍滑出十个，靠复访补齐，C2 仅余一步。CE5 公开比严格早 108 步。请 Antigravity 只读复核夹具与审核原文的数值差异、CE4 复访预算、非短接触残余与 23049 退化。研究者另决是否接受直返收益下降。仅本机工作区，未训练、未改物理参数、奖励、网络、版本或断点格式，E136 仍冻结，未提交、未推送。

## 2026-12-29 16:11 UTC+8 · 未审查 · 233 · E137 零训练强规则预检

[E137 报告](../experiments/V2.3/E137_precheck/report.md) · [预注册](../experiments/V2.3/E137_precheck/plan.md) · [配置](../experiments/V2.3/E137_precheck/config.yaml)　C 保留开发 50/50、原压力 20/20，随机聚簇由 B 的 7/20 提至 20/20，开发均耗 +0.0352%。P0+ 开发均耗 185.414 kJ、均时 1349.40 s，均优于 B 的 190.797 kJ、1390.35 s。六项门禁通过。本机原函数 1930 字段全同，历史 CSV 有 52 项末位差异，逐位复现未全过。 仅传统规则，未测独立图。下一步只读复核，未批准训练。

## 2026-12-29 13:22 UTC+8 · 未审查 · E136 暂停，四项验证待执行

[Antigravity 任务书](unreviewed/ANTIGRAVITY_E126_MEMORY.md) · [讨论依据](dialogues/20261229-1322-Mac-Codex-E126-memory.md)。研究者先查 E126 奖励与探索记忆，按 R1、M1、M2、R2 顺序，重点分辨地图是否改变方向并改善闭环搜索。尚无本轮实测，接收端运行前分配正式编号。禁训，自动任务保持停止，旧 E136 接续提示暂停。

**V2.3 止损与零训练预检授权 · 2026-12-29**　[本轮问答](dialogues/20261229-1545-Mac-Hermes-v23-stop-precheck.md)与[双 AI 决策卡](dialogues/20261229-1545-Mac-Hermes-v23-stop-precheck.md)。研究者批示 `选A，第2题2A，第3题3A，然后继续`：D 现主线继续微调/原样执行 E136 否决；A 零训练强规则预检立项（修 E95/E96 完工语义，对比 E102/E108/直返/C 直线减速±微偏航/P0+，50 开发+20 原压力+预注册随机聚簇图）；E136 原方案冻结归档（2A）；仅授权在 `research/unreviewed-20261227` 做零训练预检（3A），不训练、不合并 main。无审核分支基线 `f964139`；本地 main `e5ab724` 未动。

[231 · E135 持续头少数节点的定位误差差值超过百米](../experiments/V2.3/E135_tail/report.md) · 当前接续 [E136_silence](../experiments/V2.3/E136_silence/plan.md)。


[230 · E134 固定航迹后定位误差仍随噪声升高](../experiments/V2.3/E134_fixed/report.md) · 当前接续 [E135_tail](../experiments/V2.3/E135_tail/plan.md)。


[229 · E133 三档噪声定位样本逐节点完全匹配](../experiments/V2.3/E133_matched/report.md) · 当前接续 [E134_fixed](../experiments/V2.3/E134_fixed/plan.md)。


[228 · E132 噪声显著拉大定位误差，但两头采完数逐图不变](../experiments/V2.3/E132_noise/report.md) · 当前接续 [E133_matched](../experiments/V2.3/E133_matched/plan.md)。


[227 · E131 相关采样下仍有 44 至 45 图末段没有接收](../experiments/V2.3/E131_progress/report.md) · 当前接续 [E132_noise](../experiments/V2.3/E132_noise/plan.md)。


[226 · E130 相关采样减少循环候选，但未稳定减少触壁](../experiments/V2.3/E130_cross/report.md) · 当前接续 [E131_progress](../experiments/V2.3/E131_progress/plan.md)。


[225 · E129 采样解除了末段停滞，但产生大量循环候选](../experiments/V2.3/E129_sample/report.md) · 当前接续 [E130_cross](../experiments/V2.3/E130_cross/plan.md)。


[224 · E128 即使缺失位置全贴远边，训练占比仍低于开发评估](../experiments/V2.3/E128_exposure/report.md) · 当前接续 [E129_sample](../experiments/V2.3/E129_sample/plan.md)。


[223 · E127 全部先导轨迹末段持续向边界外发令](../experiments/V2.3/E127_pin/report.md) · 当前接续 [E128_exposure](../experiments/V2.3/E128_exposure/plan.md)。


[222 · E126 两组无辅助先导完成，隐藏显式时间未解决触壁](../experiments/V2.3/E126_actor_pilot/report.md) · 当前接续 [E127_pin](../experiments/V2.3/E127_pin/plan.md)。


[221 · E125 策略隐藏显式时钟的无辅助候选通过恢复预检](../experiments/V2.3/E125_actor_check/report.md) · 当前接续 [E126_actor_pilot](../experiments/V2.3/E126_actor_pilot/plan.md)。


[220 · E124 隐藏时间后东界多转向，北界仍多向外](../experiments/V2.3/E124_clock/report.md) · 当前接续 [E125_actor_check](../experiments/V2.3/E125_actor_check/plan.md)。


[219 · E123 北界坐标项最大，东界时间项最大](../experiments/V2.3/E123_own/report.md) · 当前接续 [E124_clock](../experiments/V2.3/E124_clock/plan.md)。


[218 · E122 边界外向均值由自机与偏置项主导，节点项反向](../experiments/V2.3/E122_terms/report.md) · 当前接续 [E123_own](../experiments/V2.3/E123_own/plan.md)。


[217 · E121 在原触壁状态隐藏已确认节点仍会全部触壁](../experiments/V2.3/E121_outward/report.md) · 当前接续 [E122_terms](../experiments/V2.3/E122_terms/plan.md)。


[216 · E120 只隐藏已确认节点复现了全屏蔽触壁降幅的 96.2%](../experiments/V2.3/E120_retire/report.md) · 当前接续 [E121_outward](../experiments/V2.3/E121_outward/plan.md)。


[215 · E119 屏蔽回包后持续头触壁减半但仍遍及全部地图](../experiments/V2.3/E119_blind/report.md) · 当前接续 [E120_retire](../experiments/V2.3/E120_retire/plan.md)。


[214 · E118 持续头全部触壁发生在首答输入之后](../experiments/V2.3/E118_boundary/report.md) · 当前接续 [E119_blind](../experiments/V2.3/E119_blind/plan.md)。


[213 · E117 持续头固定强度后仍频繁触壁，完成数只在三图改变](../experiments/V2.3/E117_closed/report.md) · 当前接续 [E118_boundary](../experiments/V2.3/E118_boundary/plan.md)。


[212 · E116 固定强度对首次决策后单步接近的影响很小](../experiments/V2.3/E116_value/report.md) · 当前接续 [E117_closed](../experiments/V2.3/E117_closed/plan.md)。


[211 · E115 重复发现前的指令也能解释绝大多数下一步接近](../experiments/V2.3/E115_repeat/report.md) · 当前接续 [E116_value](../experiments/V2.3/E116_value/plan.md)。


[210 · E114 原 PPO 发现后多数下一步已经靠近节点](../experiments/V2.3/E114_motion/report.md) · 当前接续 [E115_repeat](../experiments/V2.3/E115_repeat/plan.md)。


[209 · E113 首次应答时的飞行方向在 945/947 个样本指向目标半平面](../experiments/V2.3/E113_bearing/report.md) · 当前接续 [E114_motion](../experiments/V2.3/E114_motion/plan.md)。


[208 · E112 单链路竞争覆盖全部 41 个圈内延迟样本](../experiments/V2.3/E112_queue/report.md) · 当前接续 [E113_bearing](../experiments/V2.3/E113_bearing/plan.md)。


[207 · E111 首次弱信号对五秒未完成的区分能力有限](../experiments/V2.3/E111_first/report.md) · 当前接续 [E112_queue](../experiments/V2.3/E112_queue/plan.md)。


[206 · E110 二次回复后仅 24 个节点仍待采](../experiments/V2.3/E110_early/report.md) · 当前接续 [E111_first](../experiments/V2.3/E111_first/plan.md)。


[205 · E109 三档噪声下四次应答均晚于有效采集窗口](../experiments/V2.3/E109_timing/report.md) · 当前接续 [E110_early](../experiments/V2.3/E110_early/plan.md)。


[204 · E108 回执不增长即放行，开发图空等从 120 步降至 3 步](../experiments/V2.3/E108_progress/report.md) · 当前接续 [E109_timing](../experiments/V2.3/E109_timing/plan.md)。


[203 · E107 开发图上 122 步等待中 120 步没有接收](../experiments/V2.3/E107_cost/report.md) · 当前接续 [E108_progress](../experiments/V2.3/E108_progress/plan.md)。


[202 · E106 回执等待消除东北角合成场景的 17 次失败](../experiments/V2.3/E106_hold/report.md) · 当前接续 [E107_cost](../experiments/V2.3/E107_cost/plan.md)。


[201 · E105 东北角四节点竞争即可导致未全采](../experiments/V2.3/E105_cluster/report.md) · 当前接续 [E106_hold](../experiments/V2.3/E106_hold/plan.md)。


[200 · E104 单节点发现后至少可用 19.73 秒](../experiments/V2.3/E104_dwell/report.md) · 当前接续 [E105_cluster](../experiments/V2.3/E105_cluster/plan.md)。


[199 · E103 固定扫描对全图有发现覆盖保证](../experiments/V2.3/E103_grid/report.md) · 当前接续 [E104_dwell](../experiments/V2.3/E104_dwell/plan.md)。


[198 · E102 传统扫描静止入圈，50 张开发图全部通过](../experiments/V2.3/E102_stop/report.md) · 当前接续 [E103_grid](../experiments/V2.3/E103_grid/plan.md)。


[197 · E101 噪声复核通过，扫描在非零速度时结算](../experiments/V2.3/E101_verify/report.md) · 当前接续 [E102_stop](../experiments/V2.3/E102_stop/plan.md)。


[196 · E100 传统无坐标扫描在 50 张开发图全部全采返航](../experiments/V2.3/E100_scan/report.md) · 当前接续 [E101_verify](../experiments/V2.3/E101_verify/plan.md)。


[195 · E99 按距离切换减少悬停，仍受发现不足限制](../experiments/V2.3/E99_deadline/report.md) · 当前接续 [E100_scan](../experiments/V2.3/E100_scan/plan.md)。


[194 · E98 全部回到基地范围，均未全采或降落](../experiments/V2.3/E98_timed/report.md) · 当前接续 [E99_deadline](../experiments/V2.3/E99_deadline/plan.md)。


[193 · E97 预留 130 步的返航几何检查通过](../experiments/V2.3/E97_home/report.md) · 当前接续 [E98_timed](../experiments/V2.3/E98_timed/plan.md)。


[192 · E96 实际接收积分证实公开 ACK 无法严格验收](../experiments/V2.3/E96_semantics/report.md) · 当前接续 [E97_home](../experiments/V2.3/E97_home/plan.md)。


[191 · E95 公开 ACK 存在舍入歧义，未接入控制](../experiments/V2.3/E95_release/report.md) · 当前接续 [E96_semantics](../experiments/V2.3/E96_semantics/plan.md)。


[190 · E94 全程提前反射将阻断角点返航](../experiments/V2.3/E94_return/report.md) · 当前接续 [E95_release](../experiments/V2.3/E95_release/plan.md)。


[189 · E93 独立组路程增加依赖闭环策略反馈](../experiments/V2.3/E93_feedback/report.md) · 当前接续 [E94_return](../experiments/V2.3/E94_return/plan.md)。


[188 · E92 两组辅助覆盖增量来源不同](../experiments/V2.3/E92_prefix/report.md) · 当前接续 [E93_feedback](../experiments/V2.3/E93_feedback/plan.md)。


[187 · E91 提前保持反射增加采完数，仍无全采返航](../experiments/V2.3/E91_margin/report.md) · 当前接续 [E92_prefix](../experiments/V2.3/E92_prefix/plan.md)。


[186 · E90 独立组全部完整询问都靠近边界](../experiments/V2.3/E90_departure/report.md) · 当前接续 [E91_margin](../experiments/V2.3/E91_margin/plan.md)。


[185 · E89 独立组近半询问足迹位于图外](../experiments/V2.3/E89_outside/report.md) · 当前接续 [E90_departure](../experiments/V2.3/E90_departure/plan.md)。


[184 · E88 持续组仅 42 图越过半覆盖必要路程](../experiments/V2.3/E88_area/report.md) · 当前接续 [E89_outside](../experiments/V2.3/E89_outside/plan.md)。


[183 · E87 六次入圈落在最后一次询问之后](../experiments/V2.3/E87_windows/report.md) · 当前接续 [E88_area](../experiments/V2.3/E88_area/plan.md)。


[182 · E86 六种条件均有超过 99% 的漏采节点未进入范围](../experiments/V2.3/E86_misses/report.md) · 当前接续 [E87_windows](../experiments/V2.3/E87_windows/plan.md)。


[181 · E85 四次应答到齐当步末已采完，噪声大幅放大定位误差](../experiments/V2.3/E85_signal/report.md) · 当前接续 [E86_misses](../experiments/V2.3/E86_misses/plan.md)。


[180 · E84 持续组停滞减少主要来自沿墙滑动](../experiments/V2.3/E84_wall/report.md) · 当前接续 [E85_signal](../experiments/V2.3/E85_signal/plan.md)。


[179 · E83 归一化先导完成，全部超时](../experiments/V2.3/E83_norm_pilot/report.md) · 当前接续 [E84_wall](../experiments/V2.3/E84_wall/plan.md)。


[178 · E82 归一化模型的采样与更新恢复通过](../experiments/V2.3/E82_norm_check/report.md) · 当前接续 [E83_norm_pilot](../experiments/V2.3/E83_norm_pilot/plan.md)。


[177 · E81 归一化消除饱和，角点动作仍朝外](../experiments/V2.3/E81_norm/report.md) · 当前接续 [E82_norm_check](../experiments/V2.3/E82_norm_check/plan.md)。


[176 · E80 两个动作头在持续组角点同时朝外](../experiments/V2.3/E80_endpoint/report.md) · 当前接续 [E81_norm](../experiments/V2.3/E81_norm/plan.md)。


[175 · E79 扣掉空白编码仍有 45 图双轴朝外](../experiments/V2.3/E79_direction/report.md) · 当前接续 [E80_endpoint](../experiments/V2.3/E80_endpoint/plan.md)。


[174 · E78 空白覆盖图编码足以维持独立组饱和](../experiments/V2.3/E78_blank/report.md) · 当前接续 [E79_direction](../experiments/V2.3/E79_direction/plan.md)。


[173 · E77 覆盖图编码主导独立组饱和](../experiments/V2.3/E77_parts/report.md) · 当前接续 [E78_blank](../experiments/V2.3/E78_blank/plan.md)。


[172 · E76 独立组隐藏层饱和与节点响应衰减](../experiments/V2.3/E76_swap/report.md) · 当前接续 [E77_parts](../experiments/V2.3/E77_parts/plan.md)。


[171 · E75 独立组跨图轨迹几乎重合](../experiments/V2.3/E75_spread/report.md) · 当前接续 [E76_swap](../experiments/V2.3/E76_swap/plan.md)。


[170 · E74 独立组末段低速且无服务](../experiments/V2.3/E74_slow/report.md) · 当前接续 [E75_spread](../experiments/V2.3/E75_spread/plan.md)。


[169 · E73 零均值持续组有采集增益，独立组搜索退化](../experiments/V2.3/E73_zero_pilot/report.md) · 当前接续 [E74_slow](../experiments/V2.3/E74_slow/plan.md)。


## 2026-12-28 06:12 UTC+8 · 168 · E73 启动前核验

独立组 2016 步切点已登记，持续组与外部停止均拒绝自动恢复。42 项测试通过，两组各 16 路采样恢复到 32 步与连续一致，零参数更新。共享入口继承项目解释器，本机另选已注册 GPU SDK。预检 python -B -m v23_fog.zero_live preflight。原 E65 不重跑。接续仅 PyCharm V23 E73 04 Start，05 Resume 只续接，08 Status 查看，09 Stop 停止。


[167 · E72 零均值双头通过合成预检](../experiments/V2.3/E72_zero/report.md) · 当前接续 [E73_zero_pilot](../experiments/V2.3/E73_zero_pilot/plan.md)。


[166 · E71 两种策略到达东界后几乎不再采集](../experiments/V2.3/E71_east/report.md) · 当前接续 [E72_zero](../experiments/V2.3/E72_zero/plan.md)。


[165 · E70 北界停滞消失，东界仍占约半程](../experiments/V2.3/E70_closed/report.md) · 当前接续 [E71_east](../experiments/V2.3/E71_east/plan.md)。


[164 · E69 持续组在北界出现向内的策略增量](../experiments/V2.3/E69_center/report.md) · 当前接续 [E70_closed](../experiments/V2.3/E70_closed/plan.md)。


[163 · E68 两组北向偏置的来源不同](../experiments/V2.3/E68_factor/report.md) · 当前接续 [E69_center](../experiments/V2.3/E69_center/plan.md)。


[162 · E67 双头近正交，整网同向程度很弱](../experiments/V2.3/E67_trunk/report.md) · 当前接续 [E68_factor](../experiments/V2.3/E68_factor/plan.md)。


[161 · E66 离线恢复补查通过，原在线缺项保留](../experiments/V2.3/E66_restore/report.md) · 当前接续 [E67_trunk](../experiments/V2.3/E67_trunk/plan.md)。


[160 · E65 完成两组训练，任务失败，在线恢复缺项](../experiments/V2.3/E65_axis_pilot/report.md) · 当前接续 [E66_restore](../experiments/V2.3/E66_restore/plan.md)。


## 2026-12-28 01:45 UTC+8 · 未审查 · 158 · E65 真实环境预检通过

两组本机 CUDA 16 路采样 16 步保存到临时目录，恢复至 32 步与连续采样一致，零参数更新。40 项测试通过。实验配置与计划摘要按 UTF-8 LF。独立目录与状态格式，PyCharm V23 E65 04 Start、05 Resume、08 Status、09 Stop。只运行已登记的种子 42 两个短作业。结果待验。


[157 · E64 双输出头通过本机预检](../experiments/V2.3/E64_axis_head/report.md) · 当前接续 [E65_axis_pilot](../experiments/V2.3/E65_axis_pilot/plan.md)。


[156 · E63 起点与北界的动作头梯度高度同向](../experiments/V2.3/E63_coupling/report.md) · 当前接续 [E64_axis_head](../experiments/V2.3/E64_axis_head/plan.md)。


[155 · E62 高龄应答集中在两张图](../experiments/V2.3/E62_stale/report.md) · 当前接续 [E63_coupling](../experiments/V2.3/E63_coupling/plan.md)。


[154 · E61 公开未完成目标稀少，部分应答已陈旧](../experiments/V2.3/E61_public_contact/report.md) · 当前接续 [E62_stale](../experiments/V2.3/E62_stale/plan.md)。


[153 · E60 北界部分接收机会稀少](../experiments/V2.3/E60_opportunity/report.md) · 当前接续 [E61_public_contact](../experiments/V2.3/E61_public_contact/plan.md)。


[152 · E59 少停滞的 21 图全部沿墙移动](../experiments/V2.3/E59_slide/report.md) · 当前接续 [E60_opportunity](../experiments/V2.3/E60_opportunity/plan.md)。


[151 · E58 新支路减小向北动作，未改方向](../experiments/V2.3/E58_edge_terms/report.md) · 当前接续 [E59_slide](../experiments/V2.3/E59_slide/plan.md)。


[150 · E57 边界特征先导结束，贴边加重](../experiments/V2.3/E57_edge_pilot/report.md) · 当前接续 [E58_edge_terms](../experiments/V2.3/E58_edge_terms/plan.md)。


[148 · E56 可学习边界支路合成恢复通过](../experiments/V2.3/E56_edge_head/report.md) · 当前接续 [E57_edge_pilot](../experiments/V2.3/E57_edge_pilot/plan.md)。


[147 · E55 末轮采样减少近边步，仍未成功](../experiments/V2.3/E55_train_gap/report.md) · 当前接续 [E56_edge_head](../experiments/V2.3/E56_edge_head/plan.md)。


[146 · E54 两次未完成均无并发接收竞争](../experiments/V2.3/E54_budget/report.md) · 当前接续 [E55_train_gap](../experiments/V2.3/E55_train_gap/plan.md)。


[145 · E53 两例均有有效应答，入圈时长不能代替可服务时长](../experiments/V2.3/E53_contact/report.md) · 当前接续 [E54_budget](../experiments/V2.3/E54_budget/plan.md)。


[144 · E52 采完数相同的配对没有更换节点](../experiments/V2.3/E52_node_pairs/report.md) · 当前接续 [E53_contact](../experiments/V2.3/E53_contact/plan.md)。


[143 · E51 首次应答后动作改变，强度收益未证实](../experiments/V2.3/E51_signal_use/report.md) · 当前接续 [E52_node_pairs](../experiments/V2.3/E52_node_pairs/plan.md)。


[142 · E50 测量噪声下保持反射仍提高采集，未实现全采](../experiments/V2.3/E50_closed_noise/report.md) · 当前接续 [E51_signal_use](../experiments/V2.3/E51_signal_use/plan.md)。


[141 · E49 瞬时反射反复掉头，保持反射减少往返](../experiments/V2.3/E49_reversal/report.md) · 当前接续 [E50_closed_noise](../experiments/V2.3/E50_closed_noise/plan.md)。


[140 · E48 保持反射扩大访问范围，粗网格漏掉局部往返](../experiments/V2.3/E48_revisit/report.md) · 当前接续 [E49_reversal](../experiments/V2.3/E49_reversal/plan.md)。


[139 · E47 保持反射改善采集，瞬时反射引发局部往返](../experiments/V2.3/E47_reflection/report.md) · 当前接续 [E48_revisit](../experiments/V2.3/E48_revisit/plan.md)。


[138 · E46 触北后新增覆盖骤降](../experiments/V2.3/E46_yield/report.md) · 当前接续 [E47_reflection](../experiments/V2.3/E47_reflection/plan.md)。


[137 · E45 未发现节点全部在航线范围外](../experiments/V2.3/E45_missed/report.md) · 当前接续 [E46_yield](../experiments/V2.3/E46_yield/plan.md)。


[136 · E44 主要缺口是未发现节点](../experiments/V2.3/E44_window/report.md) · 当前接续 [E45_missed](../experiments/V2.3/E45_missed/plan.md)。


[135 · E43 噪声降低同路径定位精度](../experiments/V2.3/E43_radio_noise/report.md) · 当前接续 [E44_window](../experiments/V2.3/E44_window/plan.md)。


[134 · E42 四次应答时均已采完](../experiments/V2.3/E42_radio/report.md) · 当前接续 [E43_radio_noise](../experiments/V2.3/E43_radio_noise/plan.md)。


[133 · E41 严格角点 22362 步全被裁剪](../experiments/V2.3/E41_clip/report.md) · 当前接续 [E42_radio](../experiments/V2.3/E42_radio/plan.md)。


[132 · E40 北带动作全部朝外](../experiments/V2.3/E40_commands/report.md) · 当前接续 [E41_clip](../experiments/V2.3/E41_clip/plan.md)。


[131 · E39 持续组全部停在东北角区](../experiments/V2.3/E39_tangent/report.md) · 当前接续 [E40_commands](../experiments/V2.3/E40_commands/plan.md)。


[129 · E38 两组触北后均未脱离](../experiments/V2.3/E38_residence/report.md) · 当前接续 [E39_tangent](../experiments/V2.3/E39_tangent/plan.md)。


[128 · E37 持续探索仍贴边](../experiments/V2.3/E37_pilot/report.md) · 当前接续 [E38_residence](../experiments/V2.3/E38_residence/plan.md)。


[125 · E36 CUDA 合成更新通过](../experiments/V2.3/E36_preflight/report.md) · 当前接续 [E37_pilot](../experiments/V2.3/E37_pilot/plan.md)。


[123 · E35 CUDA 跨回合重置通过](../experiments/V2.3/E35_bridge/report.md) · 当前接续 [E36_preflight](../experiments/V2.3/E36_preflight/plan.md)。


[120 · E34 条件更新断点一致](../experiments/V2.3/E34_update/report.md) · 当前接续 [E35_bridge](../experiments/V2.3/E35_bridge/plan.md)。


[118 · E33 乱序小批条件概率通过](../experiments/V2.3/E33_shuffle/report.md) · 当前接续 [E34_update](../experiments/V2.3/E34_update/plan.md)。


[116 · E32 价值输入的合成反例](../experiments/V2.3/E32_history_value/report.md) · 当前接续 [E33_shuffle](../experiments/V2.3/E33_shuffle/plan.md)。


[113 · E31 两路历史恢复一致](../experiments/V2.3/E31_context/report.md) · 当前接续 [E32_history_value](../experiments/V2.3/E32_history_value/plan.md)。


[111 · E30 条件似然与梯度核验](../experiments/V2.3/E30_likelihood/report.md) · 当前接续 [E31_context](../experiments/V2.3/E31_context/plan.md)。


[109 · E29 带噪整程对照](../experiments/V2.3/E29_noise_pair/report.md) · 当前接续 [E30_likelihood](../experiments/V2.3/E30_likelihood/plan.md)。


[107 · E28 整程覆盖增加但任务仍失败](../experiments/V2.3/E28_mission/report.md) · 当前接续 [E29_noise_pair](../experiments/V2.3/E29_noise_pair/plan.md)。


[105 · E27 连续探索短时脱边](../experiments/V2.3/E27_persistence/report.md) · 当前接续 [E28_mission](../experiments/V2.3/E28_mission/plan.md)。


[103 · E26 随机采样未脱离 100 米](../experiments/V2.3/E26_escape/report.md) · 当前接续 [E27_persistence](../experiments/V2.3/E27_persistence/plan.md)。


[101 · E25 逐一剔除仍为外向](../experiments/V2.3/E25_lanes/report.md) · 当前接续 [E26_escape](../experiments/V2.3/E26_escape/plan.md)。


[99 · E24 接收与采完项的局部方向](../experiments/V2.3/E24_credit/report.md) · 当前接续 [E25_lanes](../experiments/V2.3/E25_lanes/plan.md)。


[96 · E23 策略项主导局部外向变化](../experiments/V2.3/E23_gradient/report.md) · 当前接续 [E24_credit](../experiments/V2.3/E24_credit/plan.md)。


[94 · E22 末次更新增强外向指令](../experiments/V2.3/E22_shift/report.md) · 当前接续 [E23_gradient](../experiments/V2.3/E23_gradient/plan.md)。


[92 · E21 最后一批未触边](../experiments/V2.3/E21_exposure/report.md) · 当前接续 [E22_shift](../experiments/V2.3/E22_shift/plan.md)。


[90 · E20 触边后每步均触发惩罚](../experiments/V2.3/E20_reward/report.md) · 当前接续 [E21_exposure](../experiments/V2.3/E21_exposure/plan.md)。


[88 · E19 末层偏置不能单独解释贴边](../experiments/V2.3/E19_heading/report.md) · 当前接续 [E20_reward](../experiments/V2.3/E20_reward/plan.md)。


[86 · E18 逐级信号噪声闭环](../experiments/V2.3/E18_noise_flight/report.md) · 当前接续 [E19_heading](../experiments/V2.3/E19_heading/plan.md)。


[84 · E17 首触边法向动作](../experiments/V2.3/E17_ablation/report.md) · 当前接续 [E18_noise_flight](../experiments/V2.3/E18_noise_flight/plan.md)。


[E16 初值与末轮配对](../experiments/V2.3/E16_bias/report.md) · 当前接续 [E17 同帧敏感性](../experiments/V2.3/E17_ablation/plan.md)。


[E14 三端](../experiments/V2.3/E14_monitor/report.md) · [E15 训练完成，开发成功 0/50](../experiments/V2.3/E15_train/report.md) · 当前接续 [E16 偏向复核](../experiments/V2.3/E16_bias/plan.md)。


[E13 联合恢复通过](../experiments/V2.3/E13_bundle/report.md) · 当前接续 [E14 三端监控检查](../experiments/V2.3/E14_monitor/plan.md)。


[E12 合成更新恢复通过](../experiments/V2.3/E12_update/report.md) · 当前接续 [E13 单包跨进程](../experiments/V2.3/E13_bundle/plan.md)。正式训练尚待三端与联合恢复核验。


[72 · E11 跨进程重放通过，接续 E12_update](../experiments/V2.3/E11_replay/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E10 倒序误差通过，接续 E11 独立进程重放](../experiments/V2.3/E10_encoder/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E09 环境恢复 15/15，接续 E10_encoder/plan.md](../experiments/V2.3/E09_restore/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E08 公开接口 18000 步核验通过，接续 E09 环境恢复](../experiments/V2.3/E08_public/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E07 服务代价验证完成，E08 接续隔离环境](../experiments/V2.3/E07_refresh/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E06 有噪定位没有稳定改善，接续 E07 停问代价](../experiments/V2.3/E06_noise/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E05 多起点挽回 45 个无噪大误差，待带噪复核](../experiments/V2.3/E05_multistart/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[D04 直接拟合离线结果，存在尾部大误差](../experiments/V2.3/E04_residual/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E03 线性定位合成噪声下失败，接续 E04 直接拟合](../experiments/V2.3/E03_geometry/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E02 同图无干扰检查通过，接续 E03 辅助定位诊断](../experiments/V2.3/E02_signal/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[D04 四项接口测试通过，下一项真实询问事件与重复观测](../experiments/V2.3/E01_boundary/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E05 两组完成，无选择性跳过，不扩批，接续 D04 无坐标隔离](../experiments/V2.2.1/E05_pair/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E04 12k 完成，需补验第 2 次在线监控](../experiments/V2.2.1/E04_live/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E03 运行器跨进程与选择验证通过。下一步 E04 真实监控和安全恢复演练](../experiments/V2.2.1/E03_bridge/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[E02 断点与选择通过设备内一致性检查，下一项接入验证和运行器](../experiments/V2.2.1/E02_policy/report.md) · [本轮讨论与决策](../research/unreviewed/JOURNAL.md)。


[V2.2.1-E01 隔离接口验证 5/5](../experiments/V2.2.1/E01_opportunity/report.md)。尚未训练。下一项先做独立版本化存取，验证握手跨步和选择掩码，保持 E06 暂停与不扩批。


[E10 告警复查完成](../experiments/V2.2/E10_pause/report.md)。通道 11 与 10 在两张图上各自连续触发。先导不扩批。下一项推进 V2.2.1 固定机会的隔离接口和必问等价测试，先保存计划。保留 E09 方向校准候选，后续独立验证。


[E08 冻结尺度响应](../experiments/V2.2/E08_scale/report.md) · [E09 有界编码](../experiments/V2.2/E09_bounded/report.md) · [交互汇总](../experiments/V2.2/E09_bounded/comparison.html)。不扩批。下一步优先复核两次暂停的关联。


本分支 E06 先导终止，A、DE 绕圈暂停，DE0 完成但 0/50。不扩批、不独测。已完成 E07 只读敏感性诊断。优先看 [下一步](unreviewed/NEXT.md) 与 E07 报告末节，以下旧主线状态仅供追溯。


[Windows 未审查分支 · 本次会话从首轮起的决定与证据](unreviewed/README.md) · 以[日志](unreviewed/JOURNAL.md)为准，不代表主线状态。


**当前实现 · 2026-12-22**　[批量训练入口](dialogues/20261222-2216-Mac-Codex-batched.md)已替换 V2.1 的 PPO/SAC 默认训练路径。默认 CUDA 16/8 路。下方为前序分析，先做质量对照的提案已暂缓。新入口尚未经过 Windows 验收。

**V2.2-E01 冻结判据 · 2026-12-24 23:49**　[本轮问答](dialogues/20261224-2345-Mac-Hermes-e01-freeze.md)与[冻结记录](../experiments/V2.2/E01_position_channel/freeze/20261224-2349-freeze.md)。研究者批示 `1A, 2A, 3A, 4A，然后继续`：1A 先导扩批（主通道 W160k≥20%，10–20% 需进步+F≥25%+collection≥60%）；2A ③⑤双过线后⑤再对③满足完整 6pp 规则；3A R800 容差（均值≥−2pp、≥2/3 种子≥0、最差≥−4pp、best≥−2pp、D600+D800≥+6pp，失败全局回退禁分半径混用）；4A 确认 Colab T4 正式执行端、03 quick 前置、8/16 路异常触发（同机复用+16 万步/异机 32 万步、追加另行授权）。云端已完成 check、77 单测、P0 8 组、smoke 6/6、旧回归 9/9、R8 320 回合+GAE；`03 quick` 已于 Colab 完成（12k、6k stop→resume、monitor/TensorBoard HTTP200、report）；04 先导 attempt1 于 2026-12-25 00:03 在 66,592/160,000 步因 `circling`（lanes 10/11）自动 paused（40k 开发 win/full=0/50，8 作业 waiting，未扩批），已备份并生成 HTML/ZIP，待 c/agy 复核与研究者裁决；正式训练仍 NO-GO。代码基线 `4f9ad2b`。

**V2.2 收敛决定 · 2026-12-23**　[三阶段收敛记录](dialogues/20261223-1856-Mac-Hermes-v22-converge.md)。研究者定：R1 起终点交集、R2 首步 `[0,0.5] s` 边飞边问、R3 全阶段世界系 `(vx,vy)`、R5 奖励主候选（F17 可见底座＋覆盖+8＋首次发现 0.4/点上限 +8）、R6 强顺路扫描基线、R7 600 步/新地图 10,000+50+100/24 作业（消融后置）。R4 位置通道 ②2×2 双线性/③固定宽度高斯/⑤`R_d` 掩码三臂对照（研究者 2026-12-23 批准按 agy 联合方案：Tier1 9 作业 PPO×M3E×R600×3 种子×16 万步、50 开发/100 封存、统一 85 维 MLP、σ=200 m 固定、6.0pp 门槛与 ②>③>⑤ 决胜序，R8 阶段 7 执行，编号 V2.2-E01/E02；⓪ 恒零哨兵按条件追加 +3 作业/48 万步；选中臂允许预登记复用；⑤ 若在 R600 胜出先补 R800 Tier2A +6 作业/96 万步）。R8 加入门禁：E01 320 回合零训练复评 + 固定轨迹 GAE 校验 + 1 组代表条件 16 万步先导（Windows 执行，需重新授权）；Codex 额外 PPO 8/16 路等预算对照留异常触发。未授权训练、改代码、升级或推送。

**讨论进度 · 2026-12-22 23:15 UTC+8**　[本端问答](dialogues/20261222-2315-Mac-Codex-Q10.md)与[对端 A47–A48](dialogues/20261222-2244-Mac-Antigravity-xiaolunwen.md)按主题交叉核对。研究者指定 Mac Codex 负责方案、架构与代码提交，Mac Antigravity 负责独立评审、反例和交叉核验。以仓库和研究者转述接力，每轮单独授权。

**V2.2 移动询问（历史记录）**　对端 A48 曾将 Q11-A 记为研究者已选的窗口结束时单圆；本端 Q10-B 为 Codex 建议的起终点两圆交集。2026-12-23 研究者已按 R1-A 选起终点两圆交集（见上），旧终点单圆记录保留备查。对端 A48 的 Q12–Q14 文本截断，不作完整原话。对端 Q10 另指动作坐标系。

2026-12-22 · 前序记录 [E01 全采诊断](dialogues/20261222-1758-Mac-Codex-E01-diagnosis.md) · [为什么这样选](DECISIONS.md) · [原话目录](INDEX.md) · [接力规则](README.md)

**Q9-C 已确认。** [R101](dialogues/R101.md) 到 [R102](dialogues/R102.md) 确定 Q8 网络结构并提出 Q9。[Q9-C 确认记录](dialogues/20261222-1710-Mac-Codex-Q9.md) 确认先验证 V2.1 训练架构，再加迷雾复测。[工程验证](../experiments/V2.1/E01_colab_gpu/report.md)已执行。同机 T4 上，PPO 16 路与 SAC 8 路的稳态吞吐分别是各自 CPU 单路的 2.15 和 1.74 倍。SAC 8/16 路只差约 2%，单种子不作最优认定。单进程 RSS 上升，未证实学习质量提高。 仅限本轮云端任务。

最新分析见 [E01 全采诊断](dialogues/20261222-1758-Mac-Codex-E01-diagnosis.md)。SAC 多路全采为零，但末批完整任务已采到平均 17.625（8 路）和 15.25（16 路）个节点。下一问是是否先用冻结策略同图复核。仅建议，未授权执行。

| 层次 | 现状 | 依据 |
|---|---|---|
| 已有实验 | V2.1 单机二维全观测，最新归档 006。不能用它证明迷雾下的性能 | [006 原始索引](../docs/experiments/006-v21-final/README.md) |
| 研究者已选的设计 | V2.2 单机，位置和需求未知，起飞询问，此后每 100 m 主动询问；600/600 与 800/800 m 两组；单链路暂停文件接收；40 × 40 覆盖比例与已问坐标；独立双分支网络 | [决策 04–11](DECISIONS.md) 与 [研究点子](../docs/RESEARCH_IDEAS.md) |
| 延后 | V2.2.1 同样机会自主选择是否问，V2.3 无坐标搜索。共享 CNN 为 D09，概率地图 D08。三维、紧急告警和信息质量仍有单独研究价值 | [路线](../docs/ROADMAP.md) |
| 未验证 | 询问时长与功率、隐藏信息隔离、奖励、Windows 及迷雾 CNN 下的正确性、速度与运行预算。F18 为早期推导 | [F18](../docs/FORMULAS.md) 与 [后续讨论](dialogues/R099.md) |

**本次接力范围**　Mac 与 Windows 各运行 Codex 和 Antigravity，用户说明只有一个 ChatGPT 账号和一个 Google 账号。设备和工具只标记来源，不代表四份独立额度。手机用于发布、控制与验收。常开条件未确定，Hermes 和移动端均未部署。以上不构成训练、改参、升级或后续上传授权。

**当前资料缺口**　初始导入范围见[目录](INDEX.md)。Windows 独立对话、单独的 Antigravity 会话如未回写，仍需在来源端补录。其他端应明确区分“我读到了研究记录”和“我实际验证过结果”。

- 2026-12-29 23:17 UTC+8 · 未审查 242 · [E142 双半径预检](../experiments/V2.3/E142_d11/report.md) 已完成，CPU 零训练 300/300。5 dB 仅安全过线，早期定位与首收幅度未过，按 D11 放弃本设定强度定位。未正式改题，C3 不变，待研究者/Agy 复核，仅本机未同步。
