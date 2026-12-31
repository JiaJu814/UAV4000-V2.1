# 无人机研究接续表 · 全部待审查

## 2026-12-31 · 未审查 · 257 · V2.2-E24 奖励重平衡 + 机体系探索/边界感知（101 维 + H3）160k 突破

[报告](../../experiments/V2.2/E24_ego_frontier_obs/report.md) · [汇总](../../experiments/V2.2/E24_ego_frontier_obs/results/summary.json)　160k `cover450 0.8731`、`发现450 17.38`、`触边 1.07%`、`31/50` 全采、`r_eval +107.1`；G1 过 3/4，下一步补齐机体系目标/返航方向冲全项通关。本地待推。

## 2026-12-31 · 未审查 · 256 · V2.2-E23 探索奖励重平衡（85 维 + H0）160k 单因素对照（G1 FAIL）

[报告](../../experiments/V2.2/E23_reward_rebalance/report.md) · [汇总](../../experiments/V2.2/E23_reward_rebalance/results/summary.json)　仅改探索奖励 160k `0.5451 / 85.48%` 触边，G1 未过。本地待推。

## 2026-12-31 · 未审查 · 255 · V2.2-E22 E16 极坐标短 GAE 320k 单因素对照（G1 FAIL）

[报告](../../experiments/V2.2/E22_e16_320k/report.md) · [汇总](../../experiments/V2.2/E22_e16_320k/results/summary.json)　160k `0.524 / 5.9%`、240k `0.443 / 5.4%`、320k `0.419 / 68.7%`，G1 未过；排除步数不足假说。本地待推。

## 2026-12-31 · 未审查 · 254 · V2.2-E21 混合航向解锁（H3 + 87 维）160k 验证（G1 FAIL）

[报告](../../experiments/V2.2/E21_polar_h3_boundary/report.md) · [汇总](../../experiments/V2.2/E21_polar_h3_boundary/results/summary.json)　H3 治好角点死锁(0/50)且触边 24.05%，但 `cover450 0.4872`，G1 未过。本地待推。

## 2026-12-31 · 未审查 · 253 · V2.2-E20 极坐标马尔可夫化（H2 + 87 维）160k 验证（G1 FAIL）

[报告](../../experiments/V2.2/E20_polar_markov/report.md) · [汇总](../../experiments/V2.2/E20_polar_markov/results/summary.json)　H2 + 87 维 160k cover450 0.1805、发现 3.88、触边 100%（50/50 角点），G1 未过、G2 停止。本地待推。

## 2026-12-31 · 未审查 · 252 · V2.2-E19 极坐标航向解锁与 E16 冻结诊断

[报告](../../experiments/V2.2/E19_heading_unlock/report.md) · [汇总](../../experiments/V2.2/E19_heading_unlock/results/summary.json)　零训练 450 回合：E16 160k 触边拆解为单面 47.32% + 角点 9.65%；唯 H2 过角点与北墙探针。本地待推。

## 2026-12-30 · 未审查 · 251 · V2.2-E18 零中心极坐标零训练诊断

[报告](../../experiments/V2.2/E18_zero_center_polar/report.md) · [汇总](../../experiments/V2.2/E18_zero_center_polar/results/summary.json)　三解码动力学等价；M1 pinned 外向 0 但全步零速 69%；M2 pinned 9.57→0.86 m/s 但外向 1.0。本地待推。

## 2026-12-30 · 未审查 · 250 · V2.2-E17 世界系短 GAE/rollout 单因素对照（暂停终止）

[报告](../../experiments/V2.2/E17_world_short_gae/report.md) · [汇总](../../experiments/V2.2/E17_world_short_gae/results/summary.json)　67,040/104,848 两次严重 circling 暂停后停止；40k/80k 0/50；2×2 四格均未过 G1。本地待推。

## 2026-12-30 · 未审查 · 249 · V2.2-E16 极坐标短 GAE/rollout 单因素对照（G1 FAIL）

[报告](../../experiments/V2.2/E16_polar_short_gae/report.md) · [汇总](../../experiments/V2.2/E16_polar_short_gae/results/summary.json)　短 GAE 下 cover450 0.689、发现 14.02、触边 56.97%、0/50；G1 全未过。本地待推。

## 2026-12-30 · 未审查 · 248 · V2.2-E15 世界系先导完成（G1 FAIL）

[报告](../../experiments/V2.2/E15_world_control/report.md) · [汇总](../../experiments/V2.2/E15_world_control/results/summary.json)　同 E13 超参换回世界系，0/50、G1 全未过、末段触边 67.8%；自动暂停 1 次后 resume 完成。本地待推。

## 2026-12-30 · 未审查 · 247 · V2.2-E14 E13 冻结策略诊断

[报告](../../experiments/V2.2/E14_e13_diag/report.md) · [汇总](../../experiments/V2.2/E14_e13_diag/results/summary.json)　零训练 3 档×dev50：角点钉墙、零速锁航向、pinned polar 外向 1.0。本地待推。

## 2026-12-30 · 未审查 · 246 · V2.2-E13 极坐标纯 RL 先导完成（G1 FAIL）

[报告](../../experiments/V2.2/E13_polar_pilot/report.md) · [方案](../../experiments/V2.2/E13_polar_pilot/plan.md) · [配置](../../experiments/V2.2/E13_polar_pilot/config.yaml)　Colab T4 0.19 CU，160k 步 0/50 全采；G1 全未过、G2 停止；47/50 终点在边界。本地待推。

## 2026-12-30 · 未审查 · 245 · V2.2-E12 零训练动作等价检查

[报告](../../experiments/V2.2/E12_action_space/report.md) · [方案](../../experiments/V2.2/E12_action_space/plan.md) · [配置](../../experiments/V2.2/E12_action_space/config.yaml)　Colab T4 CPU 复算（0.11 CU），7/7 单测；A/B/C/E 通过、D 分布差异已记录；Agy PASS。研究者批示保留映射，云上 E13 160k。

## 2026-12-30 00:10 UTC+8 · 未审查 · 244 · V2.2-E11 零训练搜索与询问审计

[E11 报告](../../experiments/V2.2/E11_search_audit/report.md) · [方案](../../experiments/V2.2/E11_search_audit/plan.md) · [配置](../../experiments/V2.2/E11_search_audit/config.yaml)　0 CU CPU 全量 1400 回合，E01 结项，建议审阅后仅进 E12 零训练。

## 2026-12-29 17:55 UTC+8 · 研究者批示 选1 · 未审查 · 236 · V2.3 规则线冻结

[本轮问答](../dialogues/20261229-1755-Mac-Hermes-rule-freeze.md) · 规则线冻结：C3 为保底、P3 仅风险变体、不做 E140。待研究者另批：协议层 float32 双口径根治、C1-RL 训练。E139 已推 `dece678`。

## 2026-12-29 17:41 UTC+8 · 未审查 · 235 · E139 零训练修补与消融预检

[E139 报告](../../experiments/V2.3/E139_ablation/report.md) · [预注册](../../experiments/V2.3/E139_ablation/plan.md) · [配置](../../experiments/V2.3/E139_ablation/config.yaml)　21/21 门通过。C3、P3 在开发、原压力、随机聚簇和完整夹具上各为 50/50、20/20、20/20、8/8。根目录只读复核 `../venv/bin/python -B -m v23_fog.verify139`，需 E137–E139 本地轨迹。请 Antigravity 只读复核后续线孤立残余、同批误激活、137012 误锁及 CE4 时间余量。是否采用 L2 待研究者裁决。137005 与 P0+ 同时返抵但多耗 0.051 kJ。137012 误锁，比 P2+ 多用 752.5 s。CE4 的 C3 仍仅余一步。仅基于 ca15843 的本机工作区，E136 继续冻结，未训练、改版本、提交或推送。

## 2026-12-29 16:50 UTC+8 · 未审查 · 234 · E138 零训练修补预检

[E138 报告](../../experiments/V2.3/E138_repair/report.md) · [预注册](../../experiments/V2.3/E138_repair/plan.md) · [配置](../../experiments/V2.3/E138_repair/config.yaml)　12 项门禁均通过。C2、P2+ 在开发、原压力、随机聚簇上分别严格成功 50/50、20/20、20/20，独立列示的五张诊断图各 5/5。CE4 首停仍滑出十个，靠复访补齐，C2 仅余一步。CE5 公开比严格早 108 步。请 Antigravity 只读复核夹具与审核原文的数值差异、CE4 复访预算、非短接触残余与 23049 退化。研究者另决是否接受直返收益下降。根目录复核 `../venv/bin/python -B -m v23_fog.audit138` 和 `../venv/bin/python -B -m v23_fog.replay138`，需本地 E137 与 E138 轨迹。浏览器实机渲染与下载待核。仅本机工作区，未训练、未改物理参数、奖励、网络、版本或断点格式，E136 仍冻结，未提交、未推送。

## 2026-12-29 16:11 UTC+8 · 未审查 · 233 · E137 零训练强规则预检

[E137 报告](../../experiments/V2.3/E137_precheck/report.md) · [预注册](../../experiments/V2.3/E137_precheck/plan.md) · [配置](../../experiments/V2.3/E137_precheck/config.yaml)　233 已完成。请只读复核 native_delta.csv 末位差、公开完工与严格结算、回线和直返预算，以及随机单簇偏置。根目录运行 `../venv/bin/python -B -m v23_fog.audit137`。浏览器交互尚待实机验证。E136 仍冻结，不扩批、不提交、不推送。

**2026-12-29 16:00 UTC+8 · 研究者批示 A/2A/3A · 未审查**　[本轮双 AI 决策卡与批示](../dialogues/20261229-1545-Mac-Hermes-v23-stop-precheck.md)。V2.3 现主线止损（D 否决）；零训练强规则预检立项（A）；E136 原方案冻结（2A）；仅授权本分支做零训练预检（3A）。

## 2026-12-29 13:22 UTC+8 · 未审查 · E136 暂停，四项验证待执行

[Antigravity 任务书](ANTIGRAVITY_E126_MEMORY.md) · [讨论依据](../dialogues/20261229-1322-Mac-Codex-E126-memory.md)。研究者先查 E126 奖励与探索记忆，按 R1、M1、M2、R2 顺序，重点分辨地图是否改变方向并改善闭环搜索。尚无本轮实测，接收端运行前分配正式编号。禁训，自动任务保持停止，旧 E136 接续提示暂停。

## 2026-12-28 18:55 UTC+8 · 云端开发交接 · 未审查

[云端开发指南](../../docs/CLOUD_DEVELOPMENT.md) · 研究者要求将现有成果上传 GitHub 供云端开发。E135 已完成，E136 仅有方案。自动任务保持停止。本轮从 E126 已有动作提取询问窗口，供缺少本机输出目录的开发环境使用。核对 100 条飞行与 575 个第四次应答步号，仅新增交接工具和开发依赖说明，不改变训练、公式、断点或版本。未上传权重和原始轨迹。


[231 · E135 持续头少数节点的定位误差差值超过百米](../../experiments/V2.3/E135_tail/report.md) · 当前接续 [E136_silence](../../experiments/V2.3/E136_silence/plan.md)。


[230 · E134 固定航迹后定位误差仍随噪声升高](../../experiments/V2.3/E134_fixed/report.md) · 当前接续 [E135_tail](../../experiments/V2.3/E135_tail/plan.md)。


[229 · E133 三档噪声定位样本逐节点完全匹配](../../experiments/V2.3/E133_matched/report.md) · 当前接续 [E134_fixed](../../experiments/V2.3/E134_fixed/plan.md)。


[228 · E132 噪声显著拉大定位误差，但两头采完数逐图不变](../../experiments/V2.3/E132_noise/report.md) · 当前接续 [E133_matched](../../experiments/V2.3/E133_matched/plan.md)。


[227 · E131 相关采样下仍有 44 至 45 图末段没有接收](../../experiments/V2.3/E131_progress/report.md) · 当前接续 [E132_noise](../../experiments/V2.3/E132_noise/plan.md)。


[226 · E130 相关采样减少循环候选，但未稳定减少触壁](../../experiments/V2.3/E130_cross/report.md) · 当前接续 [E131_progress](../../experiments/V2.3/E131_progress/plan.md)。


[225 · E129 采样解除了末段停滞，但产生大量循环候选](../../experiments/V2.3/E129_sample/report.md) · 当前接续 [E130_cross](../../experiments/V2.3/E130_cross/plan.md)。


[224 · E128 即使缺失位置全贴远边，训练占比仍低于开发评估](../../experiments/V2.3/E128_exposure/report.md) · 当前接续 [E129_sample](../../experiments/V2.3/E129_sample/plan.md)。


[223 · E127 全部先导轨迹末段持续向边界外发令](../../experiments/V2.3/E127_pin/report.md) · 当前接续 [E128_exposure](../../experiments/V2.3/E128_exposure/plan.md)。


[222 · E126 两组无辅助先导完成，隐藏显式时间未解决触壁](../../experiments/V2.3/E126_actor_pilot/report.md) · 当前接续 [E127_pin](../../experiments/V2.3/E127_pin/plan.md)。


[221 · E125 策略隐藏显式时钟的无辅助候选通过恢复预检](../../experiments/V2.3/E125_actor_check/report.md) · 当前接续 [E126_actor_pilot](../../experiments/V2.3/E126_actor_pilot/plan.md)。


[220 · E124 隐藏时间后东界多转向，北界仍多向外](../../experiments/V2.3/E124_clock/report.md) · 当前接续 [E125_actor_check](../../experiments/V2.3/E125_actor_check/plan.md)。


[219 · E123 北界坐标项最大，东界时间项最大](../../experiments/V2.3/E123_own/report.md) · 当前接续 [E124_clock](../../experiments/V2.3/E124_clock/plan.md)。


[218 · E122 边界外向均值由自机与偏置项主导，节点项反向](../../experiments/V2.3/E122_terms/report.md) · 当前接续 [E123_own](../../experiments/V2.3/E123_own/plan.md)。


[217 · E121 在原触壁状态隐藏已确认节点仍会全部触壁](../../experiments/V2.3/E121_outward/report.md) · 当前接续 [E122_terms](../../experiments/V2.3/E122_terms/plan.md)。


[216 · E120 只隐藏已确认节点复现了全屏蔽触壁降幅的 96.2%](../../experiments/V2.3/E120_retire/report.md) · 当前接续 [E121_outward](../../experiments/V2.3/E121_outward/plan.md)。


[215 · E119 屏蔽回包后持续头触壁减半但仍遍及全部地图](../../experiments/V2.3/E119_blind/report.md) · 当前接续 [E120_retire](../../experiments/V2.3/E120_retire/plan.md)。


[214 · E118 持续头全部触壁发生在首答输入之后](../../experiments/V2.3/E118_boundary/report.md) · 当前接续 [E119_blind](../../experiments/V2.3/E119_blind/plan.md)。


[213 · E117 持续头固定强度后仍频繁触壁，完成数只在三图改变](../../experiments/V2.3/E117_closed/report.md) · 当前接续 [E118_boundary](../../experiments/V2.3/E118_boundary/plan.md)。


[212 · E116 固定强度对首次决策后单步接近的影响很小](../../experiments/V2.3/E116_value/report.md) · 当前接续 [E117_closed](../../experiments/V2.3/E117_closed/plan.md)。


[211 · E115 重复发现前的指令也能解释绝大多数下一步接近](../../experiments/V2.3/E115_repeat/report.md) · 当前接续 [E116_value](../../experiments/V2.3/E116_value/plan.md)。


[210 · E114 原 PPO 发现后多数下一步已经靠近节点](../../experiments/V2.3/E114_motion/report.md) · 当前接续 [E115_repeat](../../experiments/V2.3/E115_repeat/plan.md)。


[209 · E113 首次应答时的飞行方向在 945/947 个样本指向目标半平面](../../experiments/V2.3/E113_bearing/report.md) · 当前接续 [E114_motion](../../experiments/V2.3/E114_motion/plan.md)。


[208 · E112 单链路竞争覆盖全部 41 个圈内延迟样本](../../experiments/V2.3/E112_queue/report.md) · 当前接续 [E113_bearing](../../experiments/V2.3/E113_bearing/plan.md)。


[207 · E111 首次弱信号对五秒未完成的区分能力有限](../../experiments/V2.3/E111_first/report.md) · 当前接续 [E112_queue](../../experiments/V2.3/E112_queue/plan.md)。


[206 · E110 二次回复后仅 24 个节点仍待采](../../experiments/V2.3/E110_early/report.md) · 当前接续 [E111_first](../../experiments/V2.3/E111_first/plan.md)。


[205 · E109 三档噪声下四次应答均晚于有效采集窗口](../../experiments/V2.3/E109_timing/report.md) · 当前接续 [E110_early](../../experiments/V2.3/E110_early/plan.md)。


[204 · E108 回执不增长即放行，开发图空等从 120 步降至 3 步](../../experiments/V2.3/E108_progress/report.md) · 当前接续 [E109_timing](../../experiments/V2.3/E109_timing/plan.md)。


[203 · E107 开发图上 122 步等待中 120 步没有接收](../../experiments/V2.3/E107_cost/report.md) · 当前接续 [E108_progress](../../experiments/V2.3/E108_progress/plan.md)。


[202 · E106 回执等待消除东北角合成场景的 17 次失败](../../experiments/V2.3/E106_hold/report.md) · 当前接续 [E107_cost](../../experiments/V2.3/E107_cost/plan.md)。


[201 · E105 东北角四节点竞争即可导致未全采](../../experiments/V2.3/E105_cluster/report.md) · 当前接续 [E106_hold](../../experiments/V2.3/E106_hold/plan.md)。


[200 · E104 单节点发现后至少可用 19.73 秒](../../experiments/V2.3/E104_dwell/report.md) · 当前接续 [E105_cluster](../../experiments/V2.3/E105_cluster/plan.md)。


[199 · E103 固定扫描对全图有发现覆盖保证](../../experiments/V2.3/E103_grid/report.md) · 当前接续 [E104_dwell](../../experiments/V2.3/E104_dwell/plan.md)。


[198 · E102 传统扫描静止入圈，50 张开发图全部通过](../../experiments/V2.3/E102_stop/report.md) · 当前接续 [E103_grid](../../experiments/V2.3/E103_grid/plan.md)。


[197 · E101 噪声复核通过，扫描在非零速度时结算](../../experiments/V2.3/E101_verify/report.md) · 当前接续 [E102_stop](../../experiments/V2.3/E102_stop/plan.md)。


[196 · E100 传统无坐标扫描在 50 张开发图全部全采返航](../../experiments/V2.3/E100_scan/report.md) · 当前接续 [E101_verify](../../experiments/V2.3/E101_verify/plan.md)。


[195 · E99 按距离切换减少悬停，仍受发现不足限制](../../experiments/V2.3/E99_deadline/report.md) · 当前接续 [E100_scan](../../experiments/V2.3/E100_scan/plan.md)。


[194 · E98 全部回到基地范围，均未全采或降落](../../experiments/V2.3/E98_timed/report.md) · 当前接续 [E99_deadline](../../experiments/V2.3/E99_deadline/plan.md)。


[193 · E97 预留 130 步的返航几何检查通过](../../experiments/V2.3/E97_home/report.md) · 当前接续 [E98_timed](../../experiments/V2.3/E98_timed/plan.md)。


[192 · E96 实际接收积分证实公开 ACK 无法严格验收](../../experiments/V2.3/E96_semantics/report.md) · 当前接续 [E97_home](../../experiments/V2.3/E97_home/plan.md)。


[191 · E95 公开 ACK 存在舍入歧义，未接入控制](../../experiments/V2.3/E95_release/report.md) · 当前接续 [E96_semantics](../../experiments/V2.3/E96_semantics/plan.md)。


[190 · E94 全程提前反射将阻断角点返航](../../experiments/V2.3/E94_return/report.md) · 当前接续 [E95_release](../../experiments/V2.3/E95_release/plan.md)。


[189 · E93 独立组路程增加依赖闭环策略反馈](../../experiments/V2.3/E93_feedback/report.md) · 当前接续 [E94_return](../../experiments/V2.3/E94_return/plan.md)。


[188 · E92 两组辅助覆盖增量来源不同](../../experiments/V2.3/E92_prefix/report.md) · 当前接续 [E93_feedback](../../experiments/V2.3/E93_feedback/plan.md)。


[187 · E91 提前保持反射增加采完数，仍无全采返航](../../experiments/V2.3/E91_margin/report.md) · 当前接续 [E92_prefix](../../experiments/V2.3/E92_prefix/plan.md)。


[186 · E90 独立组全部完整询问都靠近边界](../../experiments/V2.3/E90_departure/report.md) · 当前接续 [E91_margin](../../experiments/V2.3/E91_margin/plan.md)。


[185 · E89 独立组近半询问足迹位于图外](../../experiments/V2.3/E89_outside/report.md) · 当前接续 [E90_departure](../../experiments/V2.3/E90_departure/plan.md)。


[184 · E88 持续组仅 42 图越过半覆盖必要路程](../../experiments/V2.3/E88_area/report.md) · 当前接续 [E89_outside](../../experiments/V2.3/E89_outside/plan.md)。


[183 · E87 六次入圈落在最后一次询问之后](../../experiments/V2.3/E87_windows/report.md) · 当前接续 [E88_area](../../experiments/V2.3/E88_area/plan.md)。


[182 · E86 六种条件均有超过 99% 的漏采节点未进入范围](../../experiments/V2.3/E86_misses/report.md) · 当前接续 [E87_windows](../../experiments/V2.3/E87_windows/plan.md)。


[181 · E85 四次应答到齐当步末已采完，噪声大幅放大定位误差](../../experiments/V2.3/E85_signal/report.md) · 当前接续 [E86_misses](../../experiments/V2.3/E86_misses/plan.md)。


[180 · E84 持续组停滞减少主要来自沿墙滑动](../../experiments/V2.3/E84_wall/report.md) · 当前接续 [E85_signal](../../experiments/V2.3/E85_signal/plan.md)。


[179 · E83 归一化先导完成，全部超时](../../experiments/V2.3/E83_norm_pilot/report.md) · 当前接续 [E84_wall](../../experiments/V2.3/E84_wall/plan.md)。


[178 · E82 归一化模型的采样与更新恢复通过](../../experiments/V2.3/E82_norm_check/report.md) · 当前接续 [E83_norm_pilot](../../experiments/V2.3/E83_norm_pilot/plan.md)。


[177 · E81 归一化消除饱和，角点动作仍朝外](../../experiments/V2.3/E81_norm/report.md) · 当前接续 [E82_norm_check](../../experiments/V2.3/E82_norm_check/plan.md)。


[176 · E80 两个动作头在持续组角点同时朝外](../../experiments/V2.3/E80_endpoint/report.md) · 当前接续 [E81_norm](../../experiments/V2.3/E81_norm/plan.md)。


[175 · E79 扣掉空白编码仍有 45 图双轴朝外](../../experiments/V2.3/E79_direction/report.md) · 当前接续 [E80_endpoint](../../experiments/V2.3/E80_endpoint/plan.md)。


[174 · E78 空白覆盖图编码足以维持独立组饱和](../../experiments/V2.3/E78_blank/report.md) · 当前接续 [E79_direction](../../experiments/V2.3/E79_direction/plan.md)。


[173 · E77 覆盖图编码主导独立组饱和](../../experiments/V2.3/E77_parts/report.md) · 当前接续 [E78_blank](../../experiments/V2.3/E78_blank/plan.md)。


[172 · E76 独立组隐藏层饱和与节点响应衰减](../../experiments/V2.3/E76_swap/report.md) · 当前接续 [E77_parts](../../experiments/V2.3/E77_parts/plan.md)。


[171 · E75 独立组跨图轨迹几乎重合](../../experiments/V2.3/E75_spread/report.md) · 当前接续 [E76_swap](../../experiments/V2.3/E76_swap/plan.md)。


[170 · E74 独立组末段低速且无服务](../../experiments/V2.3/E74_slow/report.md) · 当前接续 [E75_spread](../../experiments/V2.3/E75_spread/plan.md)。


[169 · E73 零均值持续组有采集增益，独立组搜索退化](../../experiments/V2.3/E73_zero_pilot/report.md) · 当前接续 [E74_slow](../../experiments/V2.3/E74_slow/plan.md)。


## 2026-12-28 06:12 UTC+8 · 168 · E73 启动前核验

独立组 2016 步切点已登记，持续组与外部停止均拒绝自动恢复。42 项测试通过，两组各 16 路采样恢复到 32 步与连续一致，零参数更新。共享入口继承项目解释器，本机另选已注册 GPU SDK。预检 python -B -m v23_fog.zero_live preflight。原 E65 不重跑。接续仅 PyCharm V23 E73 04 Start，05 Resume 只续接，08 Status 查看，09 Stop 停止。


[167 · E72 零均值双头通过合成预检](../../experiments/V2.3/E72_zero/report.md) · 当前接续 [E73_zero_pilot](../../experiments/V2.3/E73_zero_pilot/plan.md)。


[166 · E71 两种策略到达东界后几乎不再采集](../../experiments/V2.3/E71_east/report.md) · 当前接续 [E72_zero](../../experiments/V2.3/E72_zero/plan.md)。


[165 · E70 北界停滞消失，东界仍占约半程](../../experiments/V2.3/E70_closed/report.md) · 当前接续 [E71_east](../../experiments/V2.3/E71_east/plan.md)。


[164 · E69 持续组在北界出现向内的策略增量](../../experiments/V2.3/E69_center/report.md) · 当前接续 [E70_closed](../../experiments/V2.3/E70_closed/plan.md)。


[163 · E68 两组北向偏置的来源不同](../../experiments/V2.3/E68_factor/report.md) · 当前接续 [E69_center](../../experiments/V2.3/E69_center/plan.md)。


[162 · E67 双头近正交，整网同向程度很弱](../../experiments/V2.3/E67_trunk/report.md) · 当前接续 [E68_factor](../../experiments/V2.3/E68_factor/plan.md)。


[161 · E66 离线恢复补查通过，原在线缺项保留](../../experiments/V2.3/E66_restore/report.md) · 当前接续 [E67_trunk](../../experiments/V2.3/E67_trunk/plan.md)。


[160 · E65 完成两组训练，任务失败，在线恢复缺项](../../experiments/V2.3/E65_axis_pilot/report.md) · 当前接续 [E66_restore](../../experiments/V2.3/E66_restore/plan.md)。


## 2026-12-28 01:47 UTC+8 · 159 · E65 启动前故障

PyCharm 04 第一次启动提示找不到解释器。共享配置指向本机不存在的项目内虚拟环境，未创建实验目录、未采样或训练。原 E57 本地配置另有已登记 SDK。仅 E65 四项改为继承项目 GPU 解释器，不写入机器路径。重试前核对锁及目录，若实际解释器不匹配停止排查。


## 2026-12-28 01:45 UTC+8 · 未审查 · 158 · E65 真实环境预检通过

两组本机 CUDA 16 路采样 16 步保存到临时目录，恢复至 32 步与连续采样一致，零参数更新。40 项测试通过。实验配置与计划摘要按 UTF-8 LF。独立目录与状态格式，PyCharm V23 E65 04 Start、05 Resume、08 Status、09 Stop。只运行已登记的种子 42 两个短作业。结果待验。


[157 · E64 双输出头通过本机预检](../../experiments/V2.3/E64_axis_head/report.md) · 当前接续 [E65_axis_pilot](../../experiments/V2.3/E65_axis_pilot/plan.md)。


[156 · E63 起点与北界的动作头梯度高度同向](../../experiments/V2.3/E63_coupling/report.md) · 当前接续 [E64_axis_head](../../experiments/V2.3/E64_axis_head/plan.md)。


[155 · E62 高龄应答集中在两张图](../../experiments/V2.3/E62_stale/report.md) · 当前接续 [E63_coupling](../../experiments/V2.3/E63_coupling/plan.md)。


[154 · E61 公开未完成目标稀少，部分应答已陈旧](../../experiments/V2.3/E61_public_contact/report.md) · 当前接续 [E62_stale](../../experiments/V2.3/E62_stale/plan.md)。


[153 · E60 北界部分接收机会稀少](../../experiments/V2.3/E60_opportunity/report.md) · 当前接续 [E61_public_contact](../../experiments/V2.3/E61_public_contact/plan.md)。


[152 · E59 少停滞的 21 图全部沿墙移动](../../experiments/V2.3/E59_slide/report.md) · 当前接续 [E60_opportunity](../../experiments/V2.3/E60_opportunity/plan.md)。


[151 · E58 新支路减小向北动作，未改方向](../../experiments/V2.3/E58_edge_terms/report.md) · 当前接续 [E59_slide](../../experiments/V2.3/E59_slide/plan.md)。


[150 · E57 边界特征先导结束，贴边加重](../../experiments/V2.3/E57_edge_pilot/report.md) · 当前接续 [E58_edge_terms](../../experiments/V2.3/E58_edge_terms/plan.md)。


[148 · E56 可学习边界支路合成恢复通过](../../experiments/V2.3/E56_edge_head/report.md) · 当前接续 [E57_edge_pilot](../../experiments/V2.3/E57_edge_pilot/plan.md)。


[147 · E55 末轮采样减少近边步，仍未成功](../../experiments/V2.3/E55_train_gap/report.md) · 当前接续 [E56_edge_head](../../experiments/V2.3/E56_edge_head/plan.md)。


[146 · E54 两次未完成均无并发接收竞争](../../experiments/V2.3/E54_budget/report.md) · 当前接续 [E55_train_gap](../../experiments/V2.3/E55_train_gap/plan.md)。


[145 · E53 两例均有有效应答，入圈时长不能代替可服务时长](../../experiments/V2.3/E53_contact/report.md) · 当前接续 [E54_budget](../../experiments/V2.3/E54_budget/plan.md)。


[144 · E52 采完数相同的配对没有更换节点](../../experiments/V2.3/E52_node_pairs/report.md) · 当前接续 [E53_contact](../../experiments/V2.3/E53_contact/plan.md)。


[143 · E51 首次应答后动作改变，强度收益未证实](../../experiments/V2.3/E51_signal_use/report.md) · 当前接续 [E52_node_pairs](../../experiments/V2.3/E52_node_pairs/plan.md)。


[142 · E50 测量噪声下保持反射仍提高采集，未实现全采](../../experiments/V2.3/E50_closed_noise/report.md) · 当前接续 [E51_signal_use](../../experiments/V2.3/E51_signal_use/plan.md)。


[141 · E49 瞬时反射反复掉头，保持反射减少往返](../../experiments/V2.3/E49_reversal/report.md) · 当前接续 [E50_closed_noise](../../experiments/V2.3/E50_closed_noise/plan.md)。


[140 · E48 保持反射扩大访问范围，粗网格漏掉局部往返](../../experiments/V2.3/E48_revisit/report.md) · 当前接续 [E49_reversal](../../experiments/V2.3/E49_reversal/plan.md)。


[139 · E47 保持反射改善采集，瞬时反射引发局部往返](../../experiments/V2.3/E47_reflection/report.md) · 当前接续 [E48_revisit](../../experiments/V2.3/E48_revisit/plan.md)。


[138 · E46 触北后新增覆盖骤降](../../experiments/V2.3/E46_yield/report.md) · 当前接续 [E47_reflection](../../experiments/V2.3/E47_reflection/plan.md)。


[137 · E45 未发现节点全部在航线范围外](../../experiments/V2.3/E45_missed/report.md) · 当前接续 [E46_yield](../../experiments/V2.3/E46_yield/plan.md)。


[136 · E44 主要缺口是未发现节点](../../experiments/V2.3/E44_window/report.md) · 当前接续 [E45_missed](../../experiments/V2.3/E45_missed/plan.md)。


[135 · E43 噪声降低同路径定位精度](../../experiments/V2.3/E43_radio_noise/report.md) · 当前接续 [E44_window](../../experiments/V2.3/E44_window/plan.md)。


[134 · E42 四次应答时均已采完](../../experiments/V2.3/E42_radio/report.md) · 当前接续 [E43_radio_noise](../../experiments/V2.3/E43_radio_noise/plan.md)。


[133 · E41 严格角点 22362 步全被裁剪](../../experiments/V2.3/E41_clip/report.md) · 当前接续 [E42_radio](../../experiments/V2.3/E42_radio/plan.md)。


[132 · E40 北带动作全部朝外](../../experiments/V2.3/E40_commands/report.md) · 当前接续 [E41_clip](../../experiments/V2.3/E41_clip/plan.md)。


[131 · E39 持续组全部停在东北角区](../../experiments/V2.3/E39_tangent/report.md) · 当前接续 [E40_commands](../../experiments/V2.3/E40_commands/plan.md)。


[129 · E38 两组触北后均未脱离](../../experiments/V2.3/E38_residence/report.md) · 当前接续 [E39_tangent](../../experiments/V2.3/E39_tangent/plan.md)。


[128 · E37 持续探索仍贴边](../../experiments/V2.3/E37_pilot/report.md) · 当前接续 [E38_residence](../../experiments/V2.3/E38_residence/plan.md)。


[125 · E36 CUDA 合成更新通过](../../experiments/V2.3/E36_preflight/report.md) · 当前接续 [E37_pilot](../../experiments/V2.3/E37_pilot/plan.md)。


[123 · E35 CUDA 跨回合重置通过](../../experiments/V2.3/E35_bridge/report.md) · 当前接续 [E36_preflight](../../experiments/V2.3/E36_preflight/plan.md)。


[120 · E34 条件更新断点一致](../../experiments/V2.3/E34_update/report.md) · 当前接续 [E35_bridge](../../experiments/V2.3/E35_bridge/plan.md)。


[118 · E33 乱序小批条件概率通过](../../experiments/V2.3/E33_shuffle/report.md) · 当前接续 [E34_update](../../experiments/V2.3/E34_update/plan.md)。


[116 · E32 价值输入的合成反例](../../experiments/V2.3/E32_history_value/report.md) · 当前接续 [E33_shuffle](../../experiments/V2.3/E33_shuffle/plan.md)。


[113 · E31 两路历史恢复一致](../../experiments/V2.3/E31_context/report.md) · 当前接续 [E32_history_value](../../experiments/V2.3/E32_history_value/plan.md)。


[111 · E30 条件似然与梯度核验](../../experiments/V2.3/E30_likelihood/report.md) · 当前接续 [E31_context](../../experiments/V2.3/E31_context/plan.md)。


[109 · E29 带噪整程对照](../../experiments/V2.3/E29_noise_pair/report.md) · 当前接续 [E30_likelihood](../../experiments/V2.3/E30_likelihood/plan.md)。


[107 · E28 整程覆盖增加但任务仍失败](../../experiments/V2.3/E28_mission/report.md) · 当前接续 [E29_noise_pair](../../experiments/V2.3/E29_noise_pair/plan.md)。


[105 · E27 连续探索短时脱边](../../experiments/V2.3/E27_persistence/report.md) · 当前接续 [E28_mission](../../experiments/V2.3/E28_mission/plan.md)。


[103 · E26 随机采样未脱离 100 米](../../experiments/V2.3/E26_escape/report.md) · 当前接续 [E27_persistence](../../experiments/V2.3/E27_persistence/plan.md)。


[101 · E25 逐一剔除仍为外向](../../experiments/V2.3/E25_lanes/report.md) · 当前接续 [E26_escape](../../experiments/V2.3/E26_escape/plan.md)。


[99 · E24 接收与采完项的局部方向](../../experiments/V2.3/E24_credit/report.md) · 当前接续 [E25_lanes](../../experiments/V2.3/E25_lanes/plan.md)。


[96 · E23 策略项主导局部外向变化](../../experiments/V2.3/E23_gradient/report.md) · 当前接续 [E24_credit](../../experiments/V2.3/E24_credit/plan.md)。


[94 · E22 末次更新增强外向指令](../../experiments/V2.3/E22_shift/report.md) · 当前接续 [E23_gradient](../../experiments/V2.3/E23_gradient/plan.md)。


[92 · E21 最后一批未触边](../../experiments/V2.3/E21_exposure/report.md) · 当前接续 [E22_shift](../../experiments/V2.3/E22_shift/plan.md)。


[90 · E20 触边后每步均触发惩罚](../../experiments/V2.3/E20_reward/report.md) · 当前接续 [E21_exposure](../../experiments/V2.3/E21_exposure/plan.md)。


[88 · E19 末层偏置不能单独解释贴边](../../experiments/V2.3/E19_heading/report.md) · 当前接续 [E20_reward](../../experiments/V2.3/E20_reward/plan.md)。


[86 · E18 逐级信号噪声闭环](../../experiments/V2.3/E18_noise_flight/report.md) · 当前接续 [E19_heading](../../experiments/V2.3/E19_heading/plan.md)。


[84 · E17 首触边法向动作](../../experiments/V2.3/E17_ablation/report.md) · 当前接续 [E18_noise_flight](../../experiments/V2.3/E18_noise_flight/plan.md)。


[E16 初值与末轮配对](../../experiments/V2.3/E16_bias/report.md) · 当前接续 [E17 同帧敏感性](../../experiments/V2.3/E17_ablation/plan.md)。


[E14 三端](../../experiments/V2.3/E14_monitor/report.md) · [E15 训练完成，开发成功 0/50](../../experiments/V2.3/E15_train/report.md) · 当前接续 [E16 偏向复核](../../experiments/V2.3/E16_bias/plan.md)。


[E13 联合恢复通过](../../experiments/V2.3/E13_bundle/report.md) · 当前接续 [E14 三端监控检查](../../experiments/V2.3/E14_monitor/plan.md)。


[E12 合成更新恢复通过](../../experiments/V2.3/E12_update/report.md) · 当前接续 [E13 单包跨进程](../../experiments/V2.3/E13_bundle/plan.md)。正式训练尚待三端与联合恢复核验。


当前接续 · [E12_update](../../experiments/V2.3/E12_update/plan.md)。360 步摘要一致，18 项单测通过，6 行网页复核。按 E12 先用合成批次验证优化器恢复，不扩批或启封。


[72 · E11 跨进程重放通过，接续 E12_update](../../experiments/V2.3/E11_replay/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


当前接续 · [E11 重放方案](../../experiments/V2.3/E11_replay/plan.md)。E08–E10 已完成。先验策略进程恢复，再验学习器、三端监控与同预算对照。禁止重跑旧 E06 或把辅助定位混入无辅助组。


[E10 倒序误差通过，接续 E11 独立进程重放](../../experiments/V2.3/E10_encoder/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E09 环境恢复 15/15，接续 E10_encoder/plan.md](../../experiments/V2.3/E09_restore/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E08 公开接口 18000 步核验通过，接续 E09 环境恢复](../../experiments/V2.3/E08_public/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


当前接续 · E05–E07 已完成并复算。请先读 [E08 控制边界方案](../../experiments/V2.3/E08_public/plan.md)，实施 D04 独立无坐标封装、公开 ACK 和反例验证。旧 D03、E06 不重跑。后续依次处理 D04 独立恢复、策略输入、三端监控和同预算对照，不把辅助定位提供给无辅助组。


[E07 服务代价验证完成，E08 接续隔离环境](../../experiments/V2.3/E07_refresh/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E06 有噪定位没有稳定改善，接续 E07 停问代价](../../experiments/V2.3/E06_noise/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E05 多起点挽回 45 个无噪大误差，待带噪复核](../../experiments/V2.3/E05_multistart/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


最新接续 · 先读 E04_residual/report.md。E05 先比较无噪声单候选和多候选细化，定位镜像解与离散误差。随后比较仅在未采完时延续询问的服务代价，建立与原 D03 分离的无坐标策略环境，检查训练和评估均不输入旧坐标观测、真值目标、距离塑形和审计字段。辅助定位单列。按 GitHub D04 继续做噪声、定位与任务成功率对照，不能把本次定位成绩当作飞行结果。已结束的 V2.2 E06 和 V2.2.1 E05 不重跑或扩批。用户要求持续推进，完成小项后直接接下项，使用本机计算。


[D04 直接拟合离线结果，存在尾部大误差](../../experiments/V2.3/E04_residual/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E03 线性定位合成噪声下失败，接续 E04 直接拟合](../../experiments/V2.3/E03_geometry/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E02 同图无干扰检查通过，接续 E03 辅助定位诊断](../../experiments/V2.3/E02_signal/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[D04 四项接口测试通过，下一项真实询问事件与重复观测](../../experiments/V2.3/E01_boundary/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E05 两组完成，无选择性跳过，不扩批，接续 D04 无坐标隔离](../../experiments/V2.2.1/E05_pair/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E04 12k 完成，需补验第 2 次在线监控](../../experiments/V2.2.1/E04_live/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


当前优先级 · E02/E03 工程检查已完成，旧记录保留追溯。E04 先独立登记 D03 单任务联动演练，核对本机训练锁与新任务身份，接入 PyCharm 共享配置、实时网页和 TensorBoard；核验保存、恢复、逐机会日志、曲线和离线报告。不得把 E02 临时断点用于队列，不启封、不扩大 E06。通过后再预登记同图必问与可学习询问的同预算比较。先导未达标时只做排障。V2.3 与 V2.4 沿用下表的依赖关系。


[E03 运行器跨进程与选择验证通过。下一步 E04 真实监控和安全恢复演练](../../experiments/V2.2.1/E03_bridge/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E02 断点与选择通过设备内一致性检查，下一项接入验证和运行器](../../experiments/V2.2.1/E02_policy/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[V2.2.1-E01 隔离接口验证 5/5](../../experiments/V2.2.1/E01_opportunity/report.md)。尚未训练。下一项先做独立版本化存取，验证握手跨步和选择掩码，保持 E06 暂停与不扩批。


[E10 告警复查完成](../../experiments/V2.2/E10_pause/report.md)。通道 11 与 10 在两张图上各自连续触发。先导不扩批。下一项推进 V2.2.1 固定机会的隔离接口和必问等价测试，先保存计划。保留 E09 方向校准候选，后续独立验证。


E07–09 已完成冻结分析。最新建议见 [E09 报告](../../experiments/V2.2/E09_bounded/report.md)。优先复查同图首停，随后推进 V2.2.1 固定机会基线的隔离测试。


进入本分支先读 JOURNAL 和最新实验报告，再核对 Git、训练锁、status、断点和预算。每一轮先记录问题、授权来源、备选方案、选择与否决理由、资源上限和停止条件。完成后记录实际命令、环境、证据、偏差、故障、结论与复查路径。代码改动同步三份入口文件、公式与测试。推送只指向 research/unreviewed-20261227，核实 SHA。未审查结果不代表发布。小时接续任务依赖本机可用，若有活动任务先只读，绝不重复排队。

|顺序|可验证问题|下一步及停止条件|
|---|---|---|
|V2.2 E06|静态与预测方向量能否打破边界停滞|保留首停。A 缺 final，暂停扩批和封存测试。三组按实际完成点对照，缺测 NA。|
|V2.2 E07（助手诊断）|方向差、位置余量或剩余时间是否改变冻结动作|见 E07 方案，仅开发图同帧复算。若策略不响应方向，先查输入尺度、归一化和梯度；若响应但走不远，查动作随位置、时间和覆盖的变化及奖励是否让慢速局部路线获益。|
|V2.2 后续|减少低效探索是否改善安全成功|保留原任务与奖励，先以固定路径和可见数据比较可行性，再登记单因素小试。不得把 E06 的预算转用。保持 E01 位置编码与 E02 主矩阵独立，不能拿半程替代 16 万主结果。|
|V2.2.1|策略选择询问能否减少询问开销且不损失发现率|沿用固定 100 m 机会，必问为对照。跳过不生成覆盖、不重置里程。先核对首次机会、窗口结束和接收冲突，再做同路径配对，机会序列漂移则停止。|
|V2.3|应答取消坐标后能否依靠信号找点|先冻结信号、噪声及可见信息，检查输入、回报、日志是否泄漏坐标；以同图有坐标为参照。信号模型未经验证前不作物理外推。|
|V2.4 及以后（助手提案）|无坐标方案在信号扰动下是否稳健|现有记录未找到已定路线。候选为固定轨迹上单独改变噪声强度，分别报告定位偏差、发现、全采、安全成功。先复核 V2.3，若接口或基线未成立，回到对应版本修复，不批量开训。|

本机、单 GPU、串行。正式作业按项目十条规范及 PyCharm 流程。允许推进研究与实现，未授权自动发布、合并或消耗付费资源。失败可保留，任务完成、达到门槛、收敛、独测、发布逐项核对。
