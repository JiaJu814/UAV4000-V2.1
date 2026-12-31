# 方案为什么这样选

## 2026-12-31 · 未审查 · 257 · V2.2-E24 奖励重平衡 + 机体系探索/边界感知（101 维 + H3）160k 突破

[E24 报告](../experiments/V2.2/E24_ego_frontier_obs/report.md) · [汇总](../experiments/V2.2/E24_ego_frontier_obs/results/summary.json)。在 E23 奖励重平衡（`cov=80/disc=1.5/cap=30`）基础上，仅用公开 `cov40` 与自身位姿追加 16 维机体系特征（`[cos h, sin h]` + 机体系四向到墙距离 + 8 扇区未探索密度 + 未探索质心方向）并配 `H3_boundary_unlock`，160k 一举突破纯自主 RL 瓶颈：`cover450 0.8731`、`发现450 17.38`、`末段触边 1.07%`、终局覆盖 `94.8%`、采集 `97.5%`、`31/50` 全采 20/20、`0/50` 角点终停、`r_eval +107.1`、`0` circling。与 E23（仅改奖励 `0.5451 / 85.48%`）对比证明：**奖励重平衡 + 机体系坐标系对齐**缺一不可。下一步仅需补齐最后一公里：将 `goal`（待采节点与返航点 `(0,0)`）也对齐到机体系相对方向（+2–4 维）并适度延长至 240k–320k，即可冲刺全项 `G1` 与高 `win` 端到端通关。

## 2026-12-31 · 未审查 · 256 · V2.2-E23 探索奖励重平衡（85 维 + H0）160k 单因素对照（G1 FAIL）

[E23 报告](../experiments/V2.2/E23_reward_rebalance/report.md) · [汇总](../experiments/V2.2/E23_reward_rebalance/results/summary.json)。单因素将 `r_train` 覆盖满奖从 `8→80`、发现奖 `0.4→1.5`（上限 `30`），`r_eval` 口径不变。前期搜索明显提速（40k `0.4351`、80k `0.5224`），但 85 维世界系特征与机体系极坐标动作错位，160k 仍 `0.5451 / 85.48%` 触边，G1 未过。

## 2026-12-31 · 未审查 · 255 · V2.2-E22 E16 极坐标短 GAE 320k 单因素对照（G1 FAIL）

[E22 报告](../experiments/V2.2/E22_e16_320k/report.md) · [汇总](../experiments/V2.2/E22_e16_320k/results/summary.json)。严格继承 E16 延长至 `320k`（Colab T4，与 E21 同会话共 0.78 CU，Active 0）：160k 达峰值 `cover450 0.5242`（末段触边 `5.92%`、`r_eval -48.6`、均里程 `18.4 km`），240k 回落至 `0.4428`（触边 `5.37%`、94.2% 内区），320k 退化至 `0.4192`（触边 `68.65%`）。连同 E21（`H3` 降触边至 `24.05%`、`0/50` 角点终停、`r_eval -461.9` 但 `cover450 0.4872`），两项实验共同排除了“航向锁死”和“训练步数不足”两大假说，彻底锁定纯自主 RL 的真正结构性瓶颈：**（1）避墙省 `-2/step` 罚分导致的高 `r_eval` 低覆盖奖励错配（内区高频兜圈飞 16–18 km 仅盖 44–52%）；（2）40×40 探索地图对远端未知区域的全局规划引导不足。** 后续不应再在极坐标动作解码或拉长纯 PPO 步数上消耗算力，应转向奖励塑形/探索表征重构或分层/示范辅助路线（分表）。

## 2026-12-31 · 未审查 · 254 · V2.2-E21 混合航向解锁（H3 + 87 维）160k 验证（G1 FAIL）

[E21 报告](../experiments/V2.2/E21_polar_h3_boundary/report.md) · [汇总](../experiments/V2.2/E21_polar_h3_boundary/results/summary.json)。0 CU 预检验证 `H3_boundary_unlock`（内区锚定物理实速 + 触边/零速步指令轴）通过全部三项探针，且发现 E16 160k 单面贴墙步 `79.26%` 仍在往墙外发指令（仅 `4.22%` 往内转）。160k 训练成功消除 E20 坍塌并实现 `0/50` 角点终停、`41/50` 内区终停、`24.05%` 末段触边与更高 `r_eval (-461.9)`，但 `cover450 0.4872` 低于 E16，G1 未过。

## 2026-12-31 · 未审查 · 253 · V2.2-E20 极坐标马尔可夫化（H2 + 87 维）160k 验证（G1 FAIL）

[E20 报告](../experiments/V2.2/E20_polar_markov/report.md) · [汇总](../experiments/V2.2/E20_polar_markov/results/summary.json)。相对 E16 仅改 `H2_command_axis` 与 87 维追加 `[cos h, sin h]`，seed42 160k（Colab T4，本轮 E19+E20 共 0.27 CU，Active 0，0 暂停）。结果 40k `0.312` → 80k `0.380` → 160k 坍塌至 `cover450 0.1805`、发现 `3.88`、末段触边 `100.0%`（50/50 停在 `(4000,0)` 角点），远逊 E16（`0.6890 / 14.02 / 56.97%`），G1 未过、G2 停止。结论：全局用无锚定虚拟指令轴 `H2` 在内区会与受 `2 m/s²` 惯性约束的物理实速发生相位滑脱，将极坐标动作退化为二阶积分控制导致 PPO 失稳；E16 内区能爬到 `0.689` 正得益于内区速度方向对 `h` 的一阶锚定。下一步若继续极坐标线，应保留内区速度锚定（仅在触边/零速时解锁，如 `H1_zero_unlock` 或“内区 `atan2(v)` + 触边解锁”混合规则），或检查是否需加边界/探索状态表示，不自动开训。

## 2026-12-31 · 未审查 · 252 · V2.2-E19 极坐标航向解锁与 E16 冻结诊断

[E19 报告](../experiments/V2.2/E19_heading_unlock/report.md) · [汇总](../experiments/V2.2/E19_heading_unlock/results/summary.json)。研究者批示 E18 PASS 后先做 E19 零训练对比 `H0_E12`、`H1_zero_unlock`、`H2_command_axis` 并回放 E16 40k/80k/160k × dev50（450 回合）。三者动力学等价（2.27e-13 m）；东北角探针 H0 锁死、H1(4步)/H2(8步)脱困；单面北墙探针 H0/H1 均被切向实速掰平锁墙，唯 H2(6步)脱墙；E16 160k H0 精确复现并将 `56.97%` 末段触边拆解为单面贴墙 `47.32%` + 角点锁死 `9.65%`。按预登记选定 `H2_command_axis` 放行 E20。

## 2026-12-30 · 未审查 · 251 · V2.2-E18 零中心极坐标零训练诊断

[E18 报告](../experiments/V2.2/E18_zero_center_polar/report.md) · [汇总](../experiments/V2.2/E18_zero_center_polar/results/summary.json)。三个解码动力学/限速/边界等价（误差 2.27e-13 m）。先验：M1_relu 零速 49.7%(uniform)/57.2%(ppo) 中位 0；M2_abs 中位 9.95/4.09 m/s。E13 原始动作回放 160k pinned：M0 均速 9.57、外向 1.0；M1 0、外向 0（零速 1.0），但全部步零速 69.3%/慢速 73.8%，会冻结搜索；M2 pinned 均速 0.86、外向 1.0、全步慢速 10.3%。结论：M1 半轴死区不可取；M2 无死区、保留满可达集，但旧策略下只减速不消外向，重训需从头学幅度（先验中位偏低）。建议先做短预算 M2_abs 单因素探索或改观测/边界处理，不自动开训。

## 2026-12-30 · 未审查 · 250 · V2.2-E17 世界系短 GAE/rollout 单因素对照（暂停终止）

[E17 报告](../experiments/V2.2/E17_world_short_gae/report.md) · [汇总](../experiments/V2.2/E17_world_short_gae/results/summary.json)。2×2 补全：世界系+短 GAE（γ=.99、rollout=2000）在 67,040 步与 104,848 步两次 2 路 circling 严重告警暂停，核对后仅 resume 1 次，按无上限重试禁令未作第 3 次恢复；未达 160k，40k/80k dev50 均 0/50（80k cover .378、发现 7.76、末段触边 56.75%）。与历史 E01 世界系短 GAE 66,592 绕圈暂停吻合。2×2：极坐标长 .439/9.00/92.15%、极坐标短 .689/14.02/56.97%、世界系长 .385/8.04/67.83%、世界系短 80k .378/7.76/56.75%——四格均未过 G1，短 GAE 仅对极坐标搜索有明显改善。下一步不再盲扩批，先改参数化/观测或探索机制并做零训练诊断/小预算单因素。

## 2026-12-30 · 未审查 · 249 · V2.2-E16 极坐标短 GAE/rollout 单因素对照（G1 FAIL）

[E16 报告](../experiments/V2.2/E16_polar_short_gae/report.md) · [汇总](../experiments/V2.2/E16_polar_short_gae/results/summary.json) · 相对 E13 仅改 γ=.99、rollout=2000。160k dev50 0/50；cover450 0.689、mean_found 14.02、D20 0、末段触边 56.97%，G1 全未过、G2 停止；8000 更新、无严重告警，0.15 CU。三臂对照：E13 极坐标长 GAE .439/9.00/92.15%，E16 极坐标短 GAE .689/14.02/56.97%，E15 世界系长 GAE .385/8.04/67.83%。长 GAE/rollout 对极坐标明显有害，短 GAE 仍钉墙且 0 找齐；需继续单因素拆解或改零中心极坐标/观测，不自动扩批。

## 2026-12-30 · 未审查 · 248 · V2.2-E15 世界系先导完成（G1 FAIL）

[E15 报告](../experiments/V2.2/E15_world_control/report.md) · [汇总](../experiments/V2.2/E15_world_control/results/summary.json) · 与 E13 同超参（γ=.995、rollout 9600、λ=.95、seed42、160k）换回世界系动作。40k/80k/160k 均 0/50；160k cover450 0.385、mean_found 8.04、D20 0、末段触边 67.83%，G1 全未过、G2 停止；153376 步触发 2 路 circling 自动暂停，核对后 resume 1 次完成 160k/7680 更新，0.16 CU。两臂同败且发现后均可采完，极坐标钉墙更重（92.2% vs 67.8%）但非唯一原因；E13/E15 单种子单臂，不能分解 γ/rollout/动作空间贡献。建议下一步单因素拆开长 GAE/rollout 与动作空间（例如 γ=.99/rollout 2000 的极坐标或世界系对照），并补足多图/多种子前先做零训练诊断。

## 2026-12-30 · 未审查 · 247 · V2.2-E14 E13 冻结策略诊断

[E14 报告](../experiments/V2.2/E14_e13_diag/report.md) · [汇总](../experiments/V2.2/E14_e13_diag/results/summary.json)。E13 权重 40k/80k/160k dev50 回放：raw 动作近零不饱和（160k speed 中位 9.77、|turn| 0.17）、步末零速 43%、零速仍转向但航向保持、碰壁率 61%（末段 92%）、45/50 终点角点；pinned 极坐标外向率 1.0，世界系解码外向率 80k 0.12/160k 0.94。支持“默认 10 m/s 近直飞 + 零速锁航向→角点钉墙”解释；仅描述，不能替代因果验证。下一步 E15 世界系同超参单因素对照。

## 2026-12-30 · 未审查 · 246 · V2.2-E13 极坐标纯 RL 先导完成（G1 FAIL）

[E13 报告](../experiments/V2.2/E13_polar_pilot/report.md) · [汇总](../experiments/V2.2/E13_polar_pilot/results/summary.json) · 研究者已批保留 E12 映射并云上 160k。[配置](../experiments/V2.2/E13_polar_pilot/config.yaml) 冻结 seed42、160k、整回合 600 步 GAE（γ=0.995、rollout 9600、λ=0.95），无课程。实测 40k/80k/160k 均 0/50 找齐/全采；160k G1 四项全未过（cover450 0.439、发现 9.00、D20 0、末段触边 92.15%），G2 停止；47/50 终点在边界、43/50 末 120 步全触边（多图钉角点），平均 found=collected 9.12/20。未续 320k、未扩种子、未启封。建议先零训练诊断 160k 权重动作/航向与钉墙机制，再决定改参数化或回世界系单因素对照；本轮结果仅单种子单臂，不能分解极坐标映射与长 GAE 的贡献。

## 2026-12-30 · 研究者批示：保留 E12 映射，云上跑 E13 160k · 未审查

研究者原话：“推，保留 E12 映射，云上跑 E13 160k。” E12 零训练审计已通过 A/B/C/E，并如实记录 D 分布差异；保留冻结的机体系极坐标解码（`speed=20*(1+a0)/2`、`theta=heading+pi*a1`）。E13 首期仅 seed 42 单作业 160k 步（Colab T4，≤2.0 CU），在 E12 映射上加入整回合 600 步 GAE（γ=0.995、rollout 9600、λ=0.95），课程另列后续单因素；G1/G2 门禁按 §22，未过立停，不自动续 320k/扩种子。本轮不升级版本、不改物理/奖励/环境语义，推送 E12 归档后启动 E13 云端训练。

## 2026-12-29 18:15 UTC+8 · 研究者批示：P1 + Colab 试训 C1-RL · 未审查

[本轮问答](dialogues/20261229-1815-Mac-Hermes-p1-c1rl-colab.md)。P1 选定（不改环境，公开完工仅诊断，C3 保底）；Q2 授权用 Colab 云算力试训 C1-RL（先小预算，E140）。上一轮归档已推 `a3b8561`。

## 2026-12-29 17:55 UTC+8 · 研究者批示 选1：V2.3 规则线冻结 · 未审查

[本轮问答](dialogues/20261229-1755-Mac-Hermes-rule-freeze.md)。C3 无直返全扫描为保底基线，P3 记带已知残余风险变体不设默认，不做 E140 规则迭代；下一轮为协议层 float32 双口径与 RL 训练两项待研究者拍板。E139 已推送 `dece678`。

## 2026-12-29 17:41 UTC+8 · 未审查 · 235 · E139 零训练修补与消融预检

[E139 报告](../experiments/V2.3/E139_ablation/report.md) · [预注册](../experiments/V2.3/E139_ablation/plan.md) · [配置](../experiments/V2.3/E139_ablation/config.yaml)　研究者选择 Q1(1)，仅授权本轮零训练修补与消融。三帧缓冲未救回三张残余图中的任何一张，短锁仅救回 CE5，L2 救回 CE5、NE1、NE2。仅改重停的 F 救回 NE3。开发图旧锁 37 次、新锁 25 次，均已严格完工。137005 与 P0+ 同时返抵但多耗 0.051 kJ。137012 误锁，比 P2+ 多用 752.5 s。CE4 的 C3 仍仅余一步。Codex 建议保留重停过滤和两项边界修补，不将旧短锁或三帧设为默认。新锁尚未获采用，§17 的 E136 重启条件不变。

## 2026-12-29 16:50 UTC+8 · 未审查 · 234 · E138 零训练修补预检

[E138 报告](../experiments/V2.3/E138_repair/report.md) · [预注册](../experiments/V2.3/E138_repair/plan.md) · [配置](../experiments/V2.3/E138_repair/config.yaml)　承接 §17，研究者选 A/2A/3A，Q1(a) 仅授权本轮零训练修补。Antigravity 指出单停失守、微偏航断链和公开完工误返。Codex 采取以下规则。同段最多四次重停，等待合计仍限 40 步。取消盲偏航，P2+ 连续三帧公开完成且未触发末批短接触锁定才考虑直返。12 项门禁均通过。C2、P2+ 在开发、原压力、随机聚簇上分别严格成功 50/50、20/20、20/20，独立列示的五张诊断图各 5/5。CE4 首停仍滑出十个，靠复访补齐，C2 仅余一步。CE5 公开比严格早 108 步。P2+ 开发均耗 189.320 kJ、均时 1378.80 s，比 B 省 11.55 s，比 P0+ 多用 29.40 s。短接触锁定仍属候选，未获正式采用。原 E136 重启条件不变。仅本机工作区，未训练、未改物理参数、奖励、网络、版本或断点格式，E136 仍冻结，未提交、未推送。

## 2026-12-29 16:11 UTC+8 · 未审查 · 233 · E137 零训练强规则预检

[E137 报告](../experiments/V2.3/E137_precheck/report.md) · [预注册](../experiments/V2.3/E137_precheck/plan.md) · [配置](../experiments/V2.3/E137_precheck/config.yaml)　承接 §17，研究者选 A/2A/3A。Codex 执行结果如下。C 保留开发 50/50、原压力 20/20，随机聚簇由 B 的 7/20 提至 20/20，开发均耗 +0.0352%。P0+ 开发均耗 185.414 kJ、均时 1349.40 s，均优于 B 的 190.797 kJ、1390.35 s。六项门禁通过。单加直返已省 40.85 s，微偏航无额外成功。本机原函数 1930 字段全同，历史 CSV 有 52 项末位差异，逐位复现未全过。 仅支持这批规则对照，不构成新增训练许可，E136 和 D11/D12 状态不变。待研究者复核。

**2026-12-29 16:00 UTC+8 · 研究者批示 A/2A/3A · 未审查**　[本轮双 AI 决策卡与批示](dialogues/20261229-1545-Mac-Hermes-v23-stop-precheck.md)。V2.3 现主线止损（D 否决）；零训练强规则预检立项（A）；E136 原方案冻结（2A）；仅授权在无审核分支做零训练预检（3A）。

## 2026-12-29 13:22 UTC+8 · 未审查 · E136 暂停，四项验证待执行

[Antigravity 任务书](unreviewed/ANTIGRAVITY_E126_MEMORY.md) · [讨论依据](dialogues/20261229-1322-Mac-Codex-E126-memory.md)。研究者先查 E126 奖励与探索记忆，按 R1、M1、M2、R2 顺序，重点分辨地图是否改变方向并改善闭环搜索。尚无本轮实测，接收端运行前分配正式编号。禁训，自动任务保持停止，旧 E136 接续提示暂停。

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


[Windows 未审查分支 · 本次会话从首轮起的决定与证据](unreviewed/README.md) · 以[日志](unreviewed/JOURNAL.md)为准，不代表主线状态。


**训练入口**　2026-12-22，研究者选择直接替换 PPO/SAC 默认训练入口。[批量训练入口](dialogues/20261222-2216-Mac-Codex-batched.md)记录默认路数的依据、保留的复现方式及未验证项。以下为前序选择。

[当前状态](STATE.md) · [逐轮原文](INDEX.md) · [已有研究点子](../docs/RESEARCH_IDEAS.md) · [公式](../docs/FORMULAS.md)

更新至 2026-12-23 19:00（UTC+8）。下文的“选择”记录研究者明确表态或现行文档约定。“依据”是对当时论证的整理，不能倒推为研究者本人的动机。“重开”是建议的复核条件。未选、延后、否决、实验失败分别记录。旧答案与新选择不一致时保留两者。字母只在所在问题内有效。

## 双端协作与移动询问 · 2026-12-22

- **已确认的分工**　研究者指定 Mac Codex 负责方案、架构与代码提交，Mac Antigravity 独立评审并找反例。两端依据仓库档案与研究者转述核对，不假设能读取彼此会话。参见[本端 22:23](dialogues/20261222-2315-Mac-Codex-Q10.md)及[对端 A47、A48](dialogues/20261222-2244-Mac-Antigravity-xiaolunwen.md)。
- **对端记录的选择**　A48 中 Q10 指动作坐标系，Q11-A 指 0.5 s 结束时用终点单圆同步结算发现与覆盖。该答复记为研究者已选。它允许窗口开始时圈外、结束时圈内的节点被发现。若请求只在起点发出，这个节点可能没有收到请求。
- **本端建议与重开条件**　承接第 07、10 项。本端 Q10-A 看起点，B 看起终点，C 要求全程在圈内。Codex 推荐 B 以检查收发两端，但提前收到应答后再出圈会被漏记。研究者要求细讲，未在本端改选。引入显式双向握手、可变应答时间或长窗口时，按[边界算例](dialogues/20261222-2315-Mac-Codex-Q10.md)重开，先做同轨迹对照。

## 01 从城市三维问题到二维单机

**研究目标**　[最初设想](dialogues/R001.md)与[研究者纠正](dialogues/R002.md)明确了城市楼宇遮挡下的无线数据采集。果园工作只提供地图与路径规划参考。信息质量、公平性怎样定义仍可讨论。[告警与常规文件](dialogues/R006.md)、[审稿角度的质疑](dialogues/R007.md)、[创新点复盘](dialogues/R023.md)保留了 AoI、紧急任务等方向，现在属于 T01、T02 候选。

**为什么先降维**　[三维扩展讨论](dialogues/R064.md)和[路线调整](dialogues/R066.md)把碰撞、垂直能耗、信道、未知位置、机间共享拆开。先问单机不知道节点在哪里时如何完成采集，减少同时改变的变量。三维未被否决，M04 保留城市环境；双机、移动节点另列。未知、遮挡与移动是不同机制，不能混称“迷雾”。

## 02 从反复绕圈到重新设计观测

[原问题](dialogues/R041.md)要求保留 DQN 核心机制。[研究者追问](dialogues/R042.md)促使区分算法更新与状态输入。[四算法对照](dialogues/R044.md)、[增加需求量的质疑](dialogues/R046.md)和[修改范围](dialogues/R047.md)追溯为什么优先检查方向、尺度与可见状态。改变需求会改变任务难度，本身不能证明修好了循环。旧权重、旧图与新状态的成绩不能直接混用。历史方案见[实验索引](../docs/experiments/README.md)，另一个会话的回顾见 [S04](dialogues/S04.md)。

## 03 全观测结果能说明什么

[复核](dialogues/R075.md) → [研究问题](dialogues/R078.md) → [返航与采集口径](dialogues/R080.md) → [A2C 更新频率](dialogues/R083.md)。复核时先分清全采、单独返航、全采且安全返航，再区分纯策略和规划辅助。当前结果以 [006 的结论与限制](../docs/experiments/006-v21-final/README.md)、[分组数据](../docs/experiments/006-v21-final/rates.csv)为准，早期答复只代表当时的分析。

**边界**　V2.1 起飞已知节点，规划器能利用全图。到未知环境后，若用隐藏坐标排序、提供方向或生成奖励，结果无法支持主动探索的结论。复核办法是在可见历史不变时挪动隐藏节点，比较观测、奖励与辅助动作。该检查待实施。

## 04 发现方式与 Q1 初始知识

[研究者否决地面广播](dialogues/R091.md) → [纠正版本](dialogues/R093.md) → [Q1 选择 A](dialogues/R094.md)。V2.2 先做主动询问，知道总数 20，未知位置与需求。应答含 ID、坐标、需求。这样有明确的找齐条件，暂时不必同时学习何时停止搜索。无坐标的信号搜索留给 V2.3。拒绝地面主动广播是用户约束，没有实验表明广播性能差。

## 05 触发方式 Q2 与间隔

**被否决的建议**　[原提案](dialogues/R094.md)推荐 A 固定时间，理由是实现简单。[研究者明确回答](dialogues/R095.md)“不做A，先做B再做C”。[间隔确认](dialogues/R098.md)选每 100 m。这里的 B 是按累计实际航程触发，C 是以后让策略决定询问。

**依据及代价**　固定时钟在悬停、低速时也给出询问机会。按航程能避免悬停反复触发，但折返仍累计，不能保证每次覆盖新区域。起飞首询，100、200、300 m 依次触发，找齐后停。100 m 是讨论选定的起点，未证明最优。重开时可先同轨迹回放不同间隔，比较漏检与有效服务损失，见 D01。

## 06 半径、通信架构与归因

[希望查实机依据](dialogues/R096.md) → [研究者暂选简化通信 C](dialogues/R097.md)。600/600 m 与 800/800 m 同时改变探测和采集。20 m/s 穿过圆心时接触窗口由 60 s 变为 80 s，探测圆面积比为 16/9。因此不能把差异全归给发现能力。两档是仿真假设，大疆遥控图传距离不能替代传感器链路标定。

**暂缓**　异构远近链路、并发应答和复杂信道留在 C01–C07。若要分离原因，考虑 800/600 m 桥接组；两次局部对照不能识别全部交互。研究者未批准增加该组。早期[资源分配 Q6](dialogues/R071.md)与后来的询问时机 Q6 不同。

## 07 Q5 单链路为什么要暂停接收

[成本及四个备选](dialogues/R098.md) → [研究者选 B](dialogues/R099.md)。询问时可飞行，暂停文件接收，保留已有进度。悬停方案把运动也改变了；完全并行需要额外链路假设；瞬时免费询问会削弱“何时值得问”的矛盾。询问结束才更新信息，仅对仍在圈内的已知节点重新调度。

**待核实**　0.5 s 与 0.5 W 是暂定值，完整询问对应 0.25 J。飞行不额外加时；无回复也占用窗口。F18 是更早的瞬时推导，不能直接当零成本实现。若影响微弱，保留阴性结果，不通过放大代价制造优势。

## 08 为什么缩减算法和对照

[研究者担心组合爆炸](dialogues/R098.md) → [要求精简、只用一个传统基线](dialogues/R099.md) → [后续回应](dialogues/R100.md)。PPO 便于后续混合决策，SAC 提供不同的数据利用方式，另设平行往返扫描结合就近采集。TD3 可在 SAC 不稳或需要确定性对照时重开；DDPG 和 A2C 目前提供的新增证据有限。离散 Q8、Q16 的动作表又引入离散化变量。没有证明这五个算法在迷雾下更差。

两算法 × 两机型 × 两半径 × 三种子等于 24 个拟训练作业，传统规则另评。不能把预算当成已运行或已批准的实验。若规则也接近满分，应看同图均成功时的时间和能耗，允许“尚未证明 RL 优势”。

## 09 Q6 自主询问的公平对照

[三种时机](dialogues/R099.md) → [选 A、保留 B 和 C](dialogues/R100.md)。V2.2 固定必问。V2.2.1 拟在相同 100 m 机会下让策略问或跳过。跳过不重置累计距离，也不生成覆盖。这样能将“会不会选”与“多了多少次机会”区分开。每 2.5 s 决定一次会受到速度和悬停影响，策略自定下次间隔改变机会分布。后两者留为 D05、D06，重开时需控制预算。

## 10 Q7 探索记忆

[五种候选](dialogues/R100.md) → [选 B，D、E 留后](dialogues/R101.md)。40 × 40 覆盖比例图加已完成询问的位置和半径。二值图丢失边缘覆盖，80 × 80 的格数翻四倍。覆盖按询问圆并集计算，重复只算一次，飞过不等于问过。静态可靠条件下空应答也更新，跳过或未完成不更新，跨回合清空。覆盖、发现和完成采集分开统计。

**重开**　需要验证历史隐藏信息的价值时比较 GRU/LSTM（D07）。出现丢包、移动或遮挡时，空应答不能证明无节点，考虑概率图（D08）。探索奖励仍未定，全部任务完成后不要求扫完整张图。

## 11 Q8 网络结构

[独立、共享及分阶段三种选择](dialogues/R101.md) → [研究者选 C](dialogues/R102.md)。C 的首轮实现等于独立方案 A。CNN 读覆盖和位置，MLP 读可见数值与已发现节点。PPO 策略和价值网络独立，SAC 策略与两个 Q 各自独立，目标 Q 分别跟踪在线 Q。相同结构不等于共享参数。

共享 CNN 有节省计算的潜力，代价是梯度冲突、优化器归属和目标网络同步更难解释。保留为 D09，后续在同图、同种子、同预算下比较吞吐、峰值显存和任务成功率。此处 Q8 是问题编号，与离散算法 Q8 无关。

## 12 Q9 提案时尚未决定（截至 R102）

[R102 的研究者发言和末节](dialogues/R102.md)之间有明确界线。研究者确认的是 Q8-C，随后询问 GPU 实现及验证。Codex 提出 Q9-C，先基于 V2.1 验证通用训练架构，再加入迷雾和 CNN 重新测，尚未收到确认。

- A 先优化旧环境，便于定位错误，加入 CNN 后可能返工。
- B 先做迷雾，贴近最终负载，难区分工程回归与建模错误。
- C 分两阶段验证，便于归因，代价是测两次。
- D 全 GPU 重写，潜在吞吐高，物理一致性和恢复验证成本最高。

**接下来**　讨论验证顺序和预算。区分 steps/s、内存、显存等工程指标与全采安全返航等科研指标。新旧物理计算、训练更新和断点能否一致尚待验证。不要按历史命令自动启动训练。

## 13 Q9-C 确认

[Q9-C 确认记录](dialogues/20261222-1710-Mac-Codex-Q9.md) 承接 R102。研究者同意先改造训练架构，提出未来在云端训练。旧环境先验证有助于区分系统改造与任务建模的影响，但要承担两次测速成本。若单路和并行 GPU 均无收益，先定位 CPU 与同步瓶颈。Colab 和台式机采用分开作业是助手建议，未获得训练或上传授权。

## 14 Q9-C 的 Colab 实测

[本轮](dialogues/20261222-1728-Mac-Codex-E01.md)授权先验证云端、上传本次修改并记录，不升级。同机 T4 上，PPO 16 路与 SAC 8 路的稳态吞吐分别是各自 CPU 单路的 2.15 和 1.74 倍。SAC 8/16 路只差约 2%，单种子不作最优认定。单进程 RSS 上升，未证实学习质量提高。 仅适用于本机型和软件栈，不能据此预设后续 CNN 或其他硬件的优劣。详见 [E01](../experiments/V2.1/E01_colab_gpu/report.md)。

## 15 E01 训练统计的解释

[E01 全采诊断](dialogues/20261222-1758-Mac-Codex-E01-diagnosis.md)承接第 14 项。在既有 SAC 经验中，16 路没有从预热之后才开始并已结束的完整回合。全采零分不足以判定最终策略失效。Codex 建议先复用断点同图无探索评估，再按设备和路数交叉验证，尚未确认。

## 16 V2.2 方案收敛（2026-12-23）

[三阶段双 AI 收敛与研究者决定](dialogues/20261223-1856-Mac-Hermes-v22-converge.md) 承接第 05–11、14–15 项与 [双端移动询问](dialogues/20261222-2315-Mac-Codex-Q10.md)。Codex 与 Antigravity 经盲审、互审、收敛三轮后，研究者于 2026-12-23 指示：“R4 的问题 2/3/5 都做一遍做对照，让 c/agy 评估可行性；R8 加上去；其他归档。”据此现行选择如下：

- **R1 移动询问：选 A 起终点两圆交集**；发现集与 40×40 覆盖图在 0.5 s 窗口末用同一几何同步更新。旧 A48 记录的“终点单圆（Q11-A）”保留为历史答案，不再作为现行规则。重开：显式双向握手、长窗口、丢包、多节点应答（C02/C07/D08）。实验依据见 [Q10 详细解释](20261222-2315-Mac-Codex-Q10.md)。
- **R2 起飞首询：选 A** 第 1 控制步 `[0, 0.5] s` 边飞边问（`obs_0` 无发现集），与后续机制同构；静止预询 B 作为备选（须实扣 0.5 s 悬停+询问能耗）。
- **R3 动作坐标系：选 A 全阶段世界系 `(vx, vy)`** + 可见局部几何 + 三态标记，停用 F17 动作旋转并与 `v21_final` 隔离；与 A48 Q10-A 一致。重开：C01 小采集圆出现擦边/刹车退化。
- **R4 CNN 位置通道：研究者 2026-12-23 批准按 Antigravity 联合方案做三臂对照**：② 2×2 双线性、③ 固定宽度高斯 σ=200 m（预注册不扫参）、⑤ `R_d` 探测圆掩码；① 单格 One-Hot、④ 半径相关高斯仍排除（[研究点子 D10](../docs/RESEARCH_IDEAS.md)）。Tier1 = 3 臂 × PPO（16 路）× M3E × R600 × 种子 {42,43,44} × 16 万步 = **9 作业 / 144 万步**；50 开发图（40k/80k/160k 检查点）、封存 100 独立测试图、10,000 训练池；统一 **85 维 MLP**（`[75]` 换为 `R_eff/(R_eff+d)`，不加总覆盖率）；6.0 个百分点胜出门槛、②>③>⑤ 决胜序，σ=200 m 固定；不做 72 作业全交叉；置于 **R8 阶段 7**，编号 **V2.2-E01（先导）/V2.2-E02（主矩阵）**。⓪ 恒零哨兵按条件追加（三臂差 <6.0pp 且通道置零/打乱扰动 <2.0pp 时 +3 作业/48 万步）；**选中臂 3 作业允许预登记复用**入主矩阵；**⑤ 若在 R600 胜出 ≥6.0pp，先补 R800 Tier2A 跨半径门禁（+6 作业/96 万步）** 再设为默认。原始报告在 `~/.hermes/uav4000-runs/20261223-1856-r4-position-channel/`。
- **R5 训练奖励：选 A 主候选**：F17 可见底座、步初探索态 `shaping=0`、覆盖奖上限 +8、首次发现 0.4/点上限 +8、仅窗口完成结算、评估仍用零泄密 F08；不视为行为安全性证明；出现高覆盖低返航/圆内拉回/低功率绕圈时重开 `d_gap=max(0,d−R_c)` 或降覆盖奖，C 零探索奖留作条件消融。
- **R6 传统基线：选 A 强顺路扫描**：带余量四线（R600：500/1500/2500/3500，x 200–3800）/三线（R800：650/2000/3350，x 300–3700）；顺路 SRTF、将出圈未采完才减速/微偏航补采；找齐即停扫、全采即返航；与 RL 同信息/同动力学/对称停扫。天花板由 P0 0 步摸底实测。
- **R7 步数与地图/主矩阵：选 A**：600 步主选（P0 同测 800 步敏感性）；全新 10,000 张训练候选池 + 50 开发图 + 100 独立测试图（种子段待排除历史占用后冻结）；主矩阵 24 作业（PPO/SAC × M3E/M4E × R600/R800 × 3 种子，384 万步）；无地图/无探索奖消融留阶段二按需另批。
- **R8 学习质量门禁：加入执行计划**（此前 22:16 暂缓）：Windows 执行 E01 现存 8 主作业 10k/20k 快照 320 回合零训练复评（20 张原开发图、CPU 无探索）+ 固定轨迹 GAE 分段校验；Mac 同时编写 V2.2 代码并只做语法检查；Windows 完成 V2.1 批量入口核验、V2.2 零泄密/守恒/跨步单测、0 步基线摸底、CNN 1/8/16 路吞吐显存恢复、PyCharm/实时网页/TensorBoard/告警门禁，再做 1 组代表条件 16 万步先导，通过后才允许 24 组主矩阵（需重新授权）。Codex 额外 PPO 8/16 路等预算对照（约 32 万步）留异常触发/另行确认。
- **资料缺口**：A48 归档 Q12–Q14 文本截断 2682 B，不补猜原文；与本轮决定不一致的旧记录（如 A48 Q11-A）保留备查。

## V2.2-E01 先导前冻结判据（2026-12-24 研究者确认）

[本轮双 AI 两轮提案与研究者批示](dialogues/20261224-2345-Mac-Hermes-e01-freeze.md) · [冻结记录](../experiments/V2.2/E01_position_channel/freeze/20261224-2349-freeze.md)。研究者原话：“1A, 2A, 3A, 4A，然后继续。”
- **1A**：先导 `bilinear-42` 扩批前置 G0（含 03 quick 在 04 前完成）与 L1/L2 暂停线；主通道 W160k≥20%（10/50），或 10%–<20% 且 W160k>W40k、F160k≥25%、collection≥60%；<10% 不扩批。
- **2A**：③⑤均过②后，⑤须再对③满足完整胜出规则（均值≥+6.0pp、≥2/3 种子正向、最差种子≥−2.0pp、best 均值>0）才进 R800，否则选③。
- **3A**：Tier 2A R800 ②vs⑤ 放行需均值≥−2.0pp、≥2/3 种子≥0.0pp、最差单种子≥−4.0pp、best 均值≥−2.0pp、D600+D800≥+6.0pp；未通过则 E02 全局回退③/②，禁止分半径混用；披露 I=D800−D600。
- **4A**：确认 Colab T4 正式执行端；428 MB 旧档案 `v21_final verify` 留 Windows 补验并书面记录；异常触发的 8/16 路诊断同机复用 16 路先导仅补 1 个 8 路（+16 万步），异机成对 32 万步；追加预算另行授权。
- 同时冻结的已收敛默认：50 开发/100 封存、同图配对种子等权、6.0pp 主门槛、不删换追跑种子、共沉底三臂 final<20% 且 P0>80%、饱和≥94% 标记、⓪ 原条件另行提请、收敛 4/6/10pp 预算内经验稳定性、L1/L2 暂停线（回撤≥16pp 等）与改参另开编号。AgY 另主张的最差种子绝对下限未列为 4 项拍板，保留披露项；共同饱和细节按冻结记录执行。
- 依据：Colab T4 已跑 check --cloud、77/77 单测、P0 8 组（50/50 成功全采）、smoke 6/6（含恢复）、旧回归 9/9（`v21_final/training.py` 补 `import os`，提交 `4f9ad2b`）、R8 320 回合复评+GAE（实现误差<1e-6）；`03 quick`/`v21_final verify` 未完成；04/05 未启动。Windows 未验收，云端与 Windows 记录分账。


## 17 V2.3 主线止损与零训练强规则预检授权（2026-12-29 研究者确认）

[本轮双 AI 两轮盲审/互审与研究者批示](dialogues/20261229-1545-Mac-Hermes-v23-stop-precheck.md) · 留痕 `~/.hermes/uav4000-runs/20261229-1520-v23-infeasible/summary.md`。研究者原话：“选A，第2题2A，第3题3A，然后继续”。无审核分支 `research/unreviewed-20261227`（HEAD `f964139`）；本地 main 未动。

- **否决（D）**：停止在 V2.3 现主线上继续 12k 步无辅助 PPO 微调与四点 RSSI 定位迭代；E136 不按原样执行。重启条件：① 零训练证据显示首答/静默约束能带来可行动的采集收益；② 或研究者批准解耦探测/采集半径（D11）后另行立项。
- **主推（A）**：零训练强规则预检。修复 E95/E96 公开完工语义（float32 ACK 与需求相等时的残余未收）；在同 50 张开发图 + 20 个原合成压力场景 + 预注册参数化随机聚簇图（禁手造定点考题）上对比：A=E102 固定扫描、B=E108 转角回执等待、B+找齐且全采直返、C=B+公开积压 >5 s 且回执增长时的直线段减速（含微偏航备选，按 17 m/s 制动距离 72.25 m 校验）、P0+ 闭环强规则（闭环跟踪 + 将出圈积压减速/微偏航 + 找齐且全采直返）。门禁：C 保留开发 50/50 与原压力 20/20，新压力组比 B 多成功 ≥4 图，开发图平均能耗增幅 ≤1%（否则回退 B）；P0+ 均耗/均时不劣于 E108；任一门槛未过如实保留负结果，不放宽结算。全程零训练、零新增种子、零坐标泄漏。
- **2A**：E136 原方案冻结归档，不按原样执行（第 4 次回复时待采为 0；丢包/竞争下硬排除补集可能空集；镜像双峰面积减半不等于可用）。需验证首答静默约束时另立新编号，先有零训练证据。
- **3A 授权范围**：仅在 `research/unreviewed-20261227` 上做零训练预检（可改控制/分析脚本、新增计划与报告）；不训练、不使用 Colab、不合入 main。推送需研究者另行确认。
- **归入备选池**：D11 双半径解耦（R_d=600 > R_c=150/300）+ RSSI 贝叶斯栅格滤波/RL 双峰消歧（需研究者先批准改题）；D12 回退 V2.2 重闯 1A（160k 步 + 极坐标动作 + 退役已完槽位）。
- **未改变**：物理参数、奖励函数、环境、网络结构、版本号、断点兼容性；不把规则结果当学习成果，规划与纯 RL 继续分表。

## 18 V2.3 规则线冻结（2026-12-29 研究者确认）

[本轮问答](dialogues/20261229-1755-Mac-Hermes-rule-freeze.md) · 留痕 `~/.hermes/uav4000-runs/20261229-1520-v23-infeasible/`。研究者原话：“推，选1”。E137/E138/E139 已依次推送：`6365ba6`、`ca15843`、`dece678`（均在 `research/unreviewed-20261227`，未合并 main）。

- **冻结规则线**：不再做 E140 式规则迭代（三轮零训练消融收益递减）。
- **保底基线 = C3**（E139：无直返全扫描 + 活跃批重停过滤 + waits<40 + 游标修补）：开发 50/50、原压力 20/20、随机聚簇 20/20、夹具 8/8；开发均耗 190.864 kJ、均时 1390.30 s。已知硬限制：CE4 仅余 1 步（599/600=2.5 s）；SRTF 跨批排队可使在圈真实批 3 帧过期、制动延后 75–112.5 m；无直返故放弃 2.9% 级直返节时收益。
- **风险变体 = P3**（L2 直返判据 + 活跃批重停过滤 + 边界修补）：开发 50/50、均耗 188.133 kJ、均时 1369.85 s（优于 B/P2+，仍劣于 P0+ 的 185.414/1349.40）；但 Antigravity E139 审核给出三类实测漏锁（后续线孤立高速残余、减速区低速同档残余、早残余滑出 15 帧窗口）、开发 25/50 图假阳误锁与随机图 137012（+752.5 s/+103.164 kJ）、139017（+967.5 s）尾部代价，**不设为默认规则**。
- **否决/不再继续**：E137 C/P0+ 与 E138 C2/P2+ 保留为历史臂，不单独作为默认；上项决策卡方案 2（接受 P3 现状直接训练）与方案 3（收官）未选。
- **遗留未决（待研究者另批）**：① 协议层根治 float32 公开/严格双口径（需改环境语义/新版本/回归旧基线）；② 是否在 C3 骨架上进入 C1-RL 训练（无 RSSI vs 含 ΔRSSI，3 种子×80k，Windows/PyCharm）。均未授权，不自动执行。

## 19 P1 与 Colab C1-RL 试训授权（2026-12-29 研究者确认）

[本轮问答](dialogues/20261229-1815-Mac-Hermes-p1-c1rl-colab.md)。研究者原话：“推，q1选P1，q2用colab的云算力训楼一下试试”。

- **Q1 = P1**：不改环境语义（float32 公开/严格双口径保留为已知边界，公开完工仅作诊断）；C3 为保底基线，P3 为风险变体；不做 P2 新版本根治，除非将来另批。
- **Q2 = Colab 试训**：授权本轮用 Google Colab（T4）云算力对 C1-RL（C3 骨架 + 公开信息策略调制）做小预算试训，新编号 E140；不碰封存测试、不改物理/奖励/版本；结束后必须 stop 并核对 usage。
- Colab 探测：余额 199.43 CU，Usage rate 0.00/hr，Active 0；T4：Python 3.13.18 / torch 2.14.1+cu130 / numpy 2.4.6 / CUDA 13.0。探针自动停机后余额不变。

## 20 E140 归档与 E141 封顶验证授权（2026-12-29 研究者确认）

[本轮问答](dialogues/20261229-2035-Mac-Hermes-e141-decisions.md) · 双 AI 互审留痕 `~/.hermes/uav4000-runs/20261229-1845-e141-discussion/summary.md`。研究者原话：“第1题选A，第2题选A，第3题选A，第4题选B，第5题选A，推进吧”。无审核分支 `research/unreviewed-20261227`（HEAD `a3b8561` + 未提交 E140 改动；main 未动）。

- **E140 定性**：24k 训练/权重/本机同哈希补评真实，但 `set +e` 绕过远程单测失败构成预注册停止条件执行 FAIL；**不重跑原配置**，按「探索性试训 + 阴性诊断」如实归档（补 `report.md`、零步/常数分解、R1–R5 披露、修正笔误、留存 `colab stop/usage` 原始输出）。禁止按 E140 原架构或原动作空间扩预算。
- **主路线（1A）**：E140 归档 → **E141-A 零训练动作价值预检**（本机 CPU，0 CU）→ 过门禁才做 **E141-B 单决策学习**（先 seed 42，过线再 43/44，Colab T4）→ **E141-C 新聚簇 100 图一次性确认** → 不达标则 C3 收官 V2.3 并申请转 D11。
- **控制权（2A）**：学习策略仅决定「首次有效重停后的解除等待阈值」（离散动作 A0/A1/A2；覆盖水平段+竖直连接段），其余保留 C3 骨架（含转角、room 余量、硬安全限制）；**维持 P1：禁止直返**。连续调速/驻留方案（Agy 原提案）降为有条件重启备选，本轮不执行。
- **评价（3A）**：严格成功一票否决（缺图/异常计失败，禁缩分母）；主指标 = 未折扣 D04 总回报（奖励公式不改）；能耗增幅 ≤+0.5%、P95 时长不恶化；逐图/尾部/最差种子强制披露；三口径（全分母、共同成功、失败封顶）并列。
- **预算与阶段（4B）**：分阶段 E141-A/B/C；**云端硬上限 ≤2.0 CU**（含预检、恢复验证、训练、评估），30 分钟仅作首次检查点（不承诺 30 分钟全部完成）；E141-A 本机 CPU 0 CU；E141-B 用单决策动作结果表（零额外仿真）并列 S0/S1/R 观测消融与浅层决策树对照；numpy==2.2.6 锁定、远程 `set -e`、T4 实测 `--pause-first/--resume`、保存 `colab stop/usage` 原始输出。
- **A 阶段门禁（拟冻结，Codex 落 plan）**：A0 == C3 逐帧等价且历史四集复现；新聚簇 40 图至少 8/40 有有效动作差异（成败不同或同成功 D04 差 ≥0.2）、≥2 动作各在 ≥4 图独占最优；逐图安全 oracle 相对最佳合格固定动作平均未折扣 D04 提升 ≥0.4 分（并报留一法上界）；预检动作含活跃批阈值 `{5,10,15,25,35} s`（对齐 `heavy` 口径）+ 同批防二次重刹变体。
- **后续（5A）**：若 E141 未获可靠状态相关增益，C3 收官同半径 V2.3，申请转 **D11（600/300 m 双半径，先零训练信息增量预检）**；不得称「同半径任务到物理天花板」，只能表述为「在所测任务/观测/控制权/预算下未现超越 C3 的可靠增益」。
- **未改变**：物理参数、奖励函数、环境语义/版本、封存测试集禁入（`26000..26099`）、旧 E137–E139 冻结数值；E136 继续冻结；推送需研究者另行确认。

## 21 E141-A 门禁 FAIL 后的收官与 D11 预检授权（2026-12-29 研究者确认）

[本轮问答](dialogues/20261229-2120-Mac-Hermes-d11-approval.md) · Agy 复核 `~/.hermes/uav4000-runs/20261229-1845-e141-discussion/agy_review_e141a_r1.md`。研究者原话：“推，开 D11 预检”。当前工作已推 `research/unreviewed-20261227` 至 `21f8333`；main 未动。

- **E141 收官**：E141-A 门禁 12 PASS / 1 FAIL（有效性差异 36/40、oracle 上界 +2.2121 PASS；但「≥2 动作各在 ≥4 图独占最优」实测仅 1 个 → FAIL）。按 §20 与 1A 停止 **E141-B/C 不执行、不训练、不使用 Colab**；E140 已按探索性试训+阴性诊断归档。
- **同半径 V2.3 规则线收官**：保留 **C3** 为冻结基线（禁直返）；G2/H2（活跃批 15 s、无防重刹）40/40 与 D04 41.09/41.11 记为规则观察，不替换 C3、不设默认（如需改用须另案独立 100 图验证）。不再称同半径任务达物理天花板，只表述「在所测任务/观测/控制权/预算下未现超越 C3 的可靠增益」。
- **D11 启动（预备编号 E142）**：批准设计并运行「探测 R_d=600 m / 采集 R_c=300 m 双半径解耦」的**零训练信息增量预检**（本机 CPU，0 CU）。预检须在同接近控制器下比较二值连接/静默历史 vs RSSI/ΔRSSI（0/2/5 dB 等噪声档）的信息与行动价值；按 D11 原设：若 5 dB 下 RSSI 滤波/决策不优于二值，则放弃强度定位路线。正式改题（半径、功率、接收成本、服务模型、新对照协议）的参数须在 E142 plan 中显式冻结并保留研究者确认接口；在预检结果出来前不改动冻结的 V2.3 同半径任务与既有版本/物理默认。
- **不变**：旧 E137–E141 冻结文件/数值；封存测试集禁入；E136 冻结；E141-B/C 不执行；所有新归档需研究者另行 `推` 才提交/推送。

## 22 V2.2 未达成复盘与重制授权（2026-12-30 研究者确认）

[本轮问答](dialogues/20261230-0010-Mac-Hermes-v22-replan-decisions.md) · 双 AI 讨论留痕 `~/.hermes/uav4000-runs/20261229-2334-v22-diagnosis/summary.md`。研究者原话：“第1题选A，第2题选B，第3题选C，第4题选B，第5题选B，推进吧”。分支 `research/unreviewed-20261227`，HEAD `b5abc7e`；main 未动。

- **复盘结论**：任务可行（P0 强规则 8 组 50/50，M3E/R600/600 步均 472.6 步）；V2.2 实际仅单种子 7 个 PPO 先导共 691,584 步（2 个跑满 160k：E04-B、E06-DE0），600 条开发评估记录 0/600 找齐/全采/严格成功，但已发现节点完成 4833/4839=99.88% → 瓶颈为未知环境长时域持续搜索形成（世界系东北偏置/后程慢行）；V2.2.1 自主组 2829 次机会跳过 0 次，启动偏早。撤回百分比归因。
- **是否从头重定：部分重制，幅度较大**。保留 V2.1 物理/能耗/单链路/两圆交集询问/覆盖账本/哈希监控底座、原任务定义与严格成功判据；重制学习方案、实验顺序、阶段门禁与版本进入条件。项目名维持 UAV4000-V2.1 不升版。
- **主线（1A/2B/3C）**：回归 V2.2，新实验从 `V2.2-E11` 起；**纯自主 RL 为唯一主问题**；主基准 = 原均匀 dev50（23000–23049）+ 原 20 点/4 km/600 步全采安全返航（加报 D20/F/W/H）；零物理改动下并列预注册**随机聚簇 50 图**第二评估集（新独立种子区间+哈希清单，不碰封存集）；有坐标 600/300 仅另案预检。**分表底线**：纯 RL 主表允许受控环境课程（探索→找齐→全采返航；图池 100→1000→10000）与动作/观测改进；无泄密规则 BC/DAgger 诊断与 A2 分层对照单列分表；接触示范或规则控制权者禁入纯 RL 主表。
- **旧账（1A）**：`V2.2-E01` 不补跑，按「1/9 先导 bilinear-42 66,592/160,000 步绕圈暂停、8/9 未启动取消」结项并修文档；D10 位置编码延后另立新号；`V2.2.1` 暂停训练、并入 E11 询问价值预检（Q0–Q3）后定；`V2.3` 以 C3（138/138 公开记录）+ E140/E141-A/E142 阴性边界封板；D11 停止；D12 仅保留极坐标动作，撤销“退役已完槽位”新主张（V2.2 `visible_nodes()` 已过滤）。
- **E11 仍为提案待冻结**：零训练合并审计（本机 CPU 0 CU）——A 既有轨迹离线差距审计（P0/E04-B/E06-DE0；每 120 步航程/覆盖率/发现时刻/方向角/奖励分项/返航余量）；B 有限闭环（P0、固定扫描、公开覆盖前沿贪心、阶段剥离、询问反事实 Q0–Q3）；C 扩展场景（均匀 600/600、800/800、聚簇 600/600、有坐标 600/300 另案）。E11 不设统一总门禁，三类问题分别裁决。
- **后续阶梯与门禁（提案，待 E11 后冻结）**：E12 极坐标 vs 世界系（先零训练再 160k×2）；E13 纯 RL 先导（seed 42，160k；G1 450 步：覆盖≥80%、发现≥17/20、D20≥20%、末段触边<5%；G2：W<10% 停止、10–20% 不扩种子、30–60% 视进步续跑、≥60% 跨种子）；过门同号续 320k（累计≤480k，云端≤2.0 CU）；E15 三种子 {42,43,44}（均值 W≥80%、最差≥70%）；E16 独立 100 图（≥90%/≥85%）。
- **预算（5B）**：先批 E11（0 CU）→ 研究者审阅后首期单种子 160k（Windows 优先或 Colab T4 ≤2.0 CU）→ 过门续 320k（累计 ≤480k）→ 未过立停、不自动扩三种子/跳版本。**本轮不授权任何训练/Colab。**

