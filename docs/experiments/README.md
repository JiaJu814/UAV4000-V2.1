# 实验索引与交接顺序

## 2026-12-31 · 未审查 · 257 · V2.2-E24 奖励重平衡 + 机体系探索/边界感知（101 维 + H3）160k 突破

[报告](../../experiments/V2.2/E24_ego_frontier_obs/report.md) · [方案](../../experiments/V2.2/E24_ego_frontier_obs/plan.md) · [配置](../../experiments/V2.2/E24_ego_frontier_obs/config.yaml) · [冻结](../../experiments/V2.2/E24_ego_frontier_obs/freeze.txt) · [汇总](../../experiments/V2.2/E24_ego_frontier_obs/results/summary.json)

奖励重平衡 + 16 维公开机体系特征 + `H3`，160k（与 E23 同会话共 0.33 CU）：`cover450 0.8731`、`发现450 17.38`、`末段触边 1.07%`、终局覆盖 `94.8%`、采集 `97.5%`、`31/50` 全采、`r_eval +107.1`；G1 过 3/4，仅 `d20_450 0.08` 与返航待通。本地待推。

## 2026-12-31 · 未审查 · 256 · V2.2-E23 探索奖励重平衡（85 维 + H0）160k 单因素对照（G1 FAIL）

[报告](../../experiments/V2.2/E23_reward_rebalance/report.md) · [方案](../../experiments/V2.2/E23_reward_rebalance/plan.md) · [配置](../../experiments/V2.2/E23_reward_rebalance/config.yaml) · [冻结](../../experiments/V2.2/E23_reward_rebalance/freeze.txt) · [汇总](../../experiments/V2.2/E23_reward_rebalance/results/summary.json)

仅改 `r_train` 覆盖/发现权重（`80/1.5/30`），160k `cover450 0.5451`、`末段触边 85.48%`，G1 FAIL。本地待推。

## 2026-12-31 · 未审查 · 255 · V2.2-E22 E16 极坐标短 GAE 320k 单因素对照（G1 FAIL）

[报告](../../experiments/V2.2/E22_e16_320k/report.md) · [方案](../../experiments/V2.2/E22_e16_320k/plan.md) · [配置](../../experiments/V2.2/E22_e16_320k/config.yaml) · [冻结](../../experiments/V2.2/E22_e16_320k/freeze.txt) · [汇总](../../experiments/V2.2/E22_e16_320k/results/summary.json)

继承 E16 延长至 `320k`（Colab T4，与 E21 同会话共 0.78 CU，Active 0）：160k `0.5242 / 5.92% / -48.6`、240k `0.4428 / 5.37%`、320k `0.4192 / 68.65%`，G1 FAIL。证伪步数不足假说。本地待推。

## 2026-12-31 · 未审查 · 254 · V2.2-E21 混合航向解锁（H3 + 87 维）160k 验证（G1 FAIL）

[报告](../../experiments/V2.2/E21_polar_h3_boundary/report.md) · [方案](../../experiments/V2.2/E21_polar_h3_boundary/plan.md) · [配置](../../experiments/V2.2/E21_polar_h3_boundary/config.yaml) · [冻结](../../experiments/V2.2/E21_polar_h3_boundary/freeze.txt) · [汇总](../../experiments/V2.2/E21_polar_h3_boundary/results/summary.json)

`H3_boundary_unlock` + 87 维 160k（4/4 单测，0 暂停）：160k 末段触边降至 `24.05%`、`0/50` 角点终停、`r_eval -461.9`，但 `cover450 0.4872`（发现 `10.22`）仍低于 E16，G1 FAIL。本地待推。

## 2026-12-31 · 未审查 · 253 · V2.2-E20 极坐标马尔可夫化（H2 + 87 维）160k 验证（G1 FAIL）

[报告](../../experiments/V2.2/E20_polar_markov/report.md) · [方案](../../experiments/V2.2/E20_polar_markov/plan.md) · [配置](../../experiments/V2.2/E20_polar_markov/config.yaml) · [冻结](../../experiments/V2.2/E20_polar_markov/freeze.txt) · [汇总](../../experiments/V2.2/E20_polar_markov/results/summary.json)

继承 E16 仅改 `H2_command_axis` + 87 维追加 `[cos h, sin h]`，seed42 160k（Colab T4，本轮 E19+E20 共 0.27 CU，Active 0；8/8 单测、80 更新、0 暂停）：40k/80k/160k dev50 均 0/50；160k cover450 0.1805、发现 3.88、末段触边 100.0%（50/50 角点），G1 未过、G2 停止。证伪全局无锚定指令轴 `H2`。未续 320k/扩种子，本地待推。

## 2026-12-31 · 未审查 · 252 · V2.2-E19 极坐标航向解锁与 E16 冻结诊断

[报告](../../experiments/V2.2/E19_heading_unlock/report.md) · [方案](../../experiments/V2.2/E19_heading_unlock/plan.md) · [配置](../../experiments/V2.2/E19_heading_unlock/config.yaml) · [冻结](../../experiments/V2.2/E19_heading_unlock/freeze.txt) · [汇总](../../experiments/V2.2/E19_heading_unlock/results/summary.json)

零训练对比 `H0_E12`、`H1_zero_unlock`、`H2_command_axis` 并回放 E16 40k/80k/160k × dev50（4/4 单测，450 回合）。三者动力学等价；唯 H2 同过角点与单面北墙脱困探针；E16 160k 触边 56.97% 拆解为单面贴墙 47.32% + 角点锁死 9.65%。本地待推。

## 2026-12-30 · 未审查 · 251 · V2.2-E18 零中心极坐标零训练诊断

[报告](../../experiments/V2.2/E18_zero_center_polar/report.md) · [方案](../../experiments/V2.2/E18_zero_center_polar/plan.md) · [配置](../../experiments/V2.2/E18_zero_center_polar/config.yaml) · [冻结](../../experiments/V2.2/E18_zero_center_polar/freeze.txt) · [汇总](../../experiments/V2.2/E18_zero_center_polar/results/summary.json)

零训练比较 M0_E12（`20(1+a0)/2`）、M1_relu（`20*max(a0,0)`）、M2_abs（`20*|a0|`），回放 E14 原始动作（7/7 单测，~0 CU，Active 0）。三者动力学/限速/边界等价（误差 2.27e-13 m）。E13 160k pinned：M0 均速 9.57/外向 1.0；M1 0/0（零速 1.0，但全步零速 69%、慢速 74%）；M2 0.86/1.0（全步慢速 10%）。M1 有半轴死区且冻结搜索，M2 无死区但只减速不消除外向。未训练、未新地图。

## 2026-12-30 · 未审查 · 250 · V2.2-E17 世界系短 GAE/rollout 单因素对照（暂停终止）

[报告](../../experiments/V2.2/E17_world_short_gae/report.md) · [方案](../../experiments/V2.2/E17_world_short_gae/plan.md) · [配置](../../experiments/V2.2/E17_world_short_gae/config.yaml) · [冻结](../../experiments/V2.2/E17_world_short_gae/freeze.txt) · [汇总](../../experiments/V2.2/E17_world_short_gae/results/summary.json)

相对 E15 只改 γ/rollout 回 .99/2000，seed42（Colab T4，0.15 CU，Active 0）：9/9 单测；attempt1 67,040 步、attempt2 104,848 步两次 2 路 circling 严重告警暂停，未作第 3 次恢复，未达 160k。40k/80k dev50 均 0/50（80k cover .378 / 发现 7.76 / 触边 56.75%）；160k 门禁不可评。2×2 四格均未过 G1；短 GAE 改善极坐标但对世界系无改善并复现 E01 绕圈暂停。未续跑/扩种子。

## 2026-12-30 · 未审查 · 249 · V2.2-E16 极坐标短 GAE/rollout 单因素对照（G1 FAIL）

[报告](../../experiments/V2.2/E16_polar_short_gae/report.md) · [方案](../../experiments/V2.2/E16_polar_short_gae/plan.md) · [配置](../../experiments/V2.2/E16_polar_short_gae/config.yaml) · [冻结](../../experiments/V2.2/E16_polar_short_gae/freeze.txt) · [汇总](../../experiments/V2.2/E16_polar_short_gae/results/summary.json)

仅把 E13 的 γ/rollout 改回 .99/2000（其余同 E13，保留 E12 极坐标），seed42 160k（Colab T4，0.15 CU，Active 0）：8/8 单测、8000 更新、无严重告警暂停。dev50 40k/80k/160k 均 0/50；160k cover450 0.689、发现 14.02、D20 0、末段触边 56.97%，G1 全未过、G2 停止。较 E13 长 GAE（.439/9.00/92.15%）明显改善搜索但仍钉墙；长 GAE/rollout 对极坐标有害但瓶颈不止一项。未续 320k/扩种子。

## 2026-12-30 · 未审查 · 248 · V2.2-E15 世界系先导完成（G1 FAIL）

[报告](../../experiments/V2.2/E15_world_control/report.md) · [方案](../../experiments/V2.2/E15_world_control/plan.md) · [配置](../../experiments/V2.2/E15_world_control/config.yaml) · [冻结](../../experiments/V2.2/E15_world_control/freeze.txt) · [汇总](../../experiments/V2.2/E15_world_control/results/summary.json)

同 E13 超参换回世界系动作，seed42 160k（Colab T4，0.16 CU，Active 0）：自动暂停 1 次（153376 步，2 路 circling）核对后 resume 1 次完成；6/6 单测、7680 更新。40k/80k/160k dev50 均 0/50 找齐与全采；160k cover450 0.385、发现 8.04、D20 0、末段触边 67.83%，G1 全未过、G2 停止。与 E13 极坐标（cover 0.439、发现 9.00、末段触边 92.15%）同败；极坐标钉墙更重但非唯一原因。未续 320k、未扩种子。新增 `v22_fog/e15.py`、`v22_fog/test_e15.py` 与 E15 目录；未改既有模块/版本。

## 2026-12-30 · 未审查 · 247 · V2.2-E14 E13 冻结策略诊断

[报告](../../experiments/V2.2/E14_e13_diag/report.md) · [方案](../../experiments/V2.2/E14_e13_diag/plan.md) · [配置](../../experiments/V2.2/E14_e13_diag/config.yaml) · [冻结](../../experiments/V2.2/E14_e13_diag/freeze.txt)

Colab T4 零训练回放 40k/80k/160k × dev50（5/5 单测，~0 CU）。动作近零且不饱和（160k speed 中位 9.77 m/s、|turn| 中位 0.17 rad）；步末零速 21%→50%→43%，零速时 100% 发转向但航向保持；160k 碰壁率 61%、末段 92%、45/50 终点在角点；pinned 步极坐标外向率 1.0，世界系解码外向率 80k 0.12 / 160k 0.94。策略塌缩为“默认约 10 m/s 近直飞 + 零速锁航向”。

## 2026-12-30 · 未审查 · 246 · V2.2-E13 极坐标纯 RL 先导完成（G1 FAIL）

[报告](../../experiments/V2.2/E13_polar_pilot/report.md) · [方案](../../experiments/V2.2/E13_polar_pilot/plan.md) · [配置](../../experiments/V2.2/E13_polar_pilot/config.yaml) · [冻结](../../experiments/V2.2/E13_polar_pilot/freeze.txt) · [汇总](../../experiments/V2.2/E13_polar_pilot/results/summary.json)

Colab T4 0.19 CU，6/6 单测、160k 步 7680 更新 357.7 s。dev50 40k/80k/160k 均 0/50；160k G1 四项全未过（cover450 0.439、发现 9.00、D20 0、末段触边 92.15%），G2 停止；47/50 终点在边界。未续 320k/扩种子。

## 2026-12-30 · 未审查 · 245 · V2.2-E12 零训练动作等价检查

[报告](../../experiments/V2.2/E12_action_space/report.md) · [方案](../../experiments/V2.2/E12_action_space/plan.md) · [配置](../../experiments/V2.2/E12_action_space/config.yaml) · [冻结](../../experiments/V2.2/E12_action_space/freeze.txt)

Colab T4 CPU 复算（0.11 CU），7/7 单测通过。A/B/C/E 通过（1064 步端点误差 2.27e-13 m；零速保持；无 LayerNorm，15 状态键同种子一致），D 记录诱导分布差异（均匀 world 饱和 21.7% vs polar 0；PPO tanh 中位 9.45 vs 6.99 m/s）。Agy 只读 PASS。研究者批示保留 E12 映射并云上跑 E13 160k。

## 2026-12-30 · 未审查 · 244 · V2.2-E11 零训练搜索与询问审计

[报告](../../experiments/V2.2/E11_search_audit/report.md) · [方案](../../experiments/V2.2/E11_search_audit/plan.md) · [配置](../../experiments/V2.2/E11_search_audit/config.yaml) · [复核](../../experiments/V2.2/E11_search_audit/verify.txt) · [E01 结项](../../experiments/V2.2/E01_position_channel/report.md)

M3E、600 步，主基准 dev50 的 P0、固定扫描、Frontier、固定找齐后切 P0 均成功 50/50，聚簇压力池分别成功 49/50、10/50、50/50、50/50。历史 DE0 160k 零触边仍 0/50 找齐。闭环 Q2 在均匀额外漏 2 图，Q3 在聚簇额外漏 2 图。 按 §22 回归 V2.2 纯自主 RL，示范和规则单列。E01 结项，D10 延后，V2.2.1 继续暂停，V2.3 以 C3 和 E140–142 阴性边界封板，D11 停止，D12 只保留极坐标。建议审阅后仅进入 E12 零训练等价检查，E13 暂缓。

新增 v22_fog/e11*.py 与 test_e11.py。按 §16 沿用 F17/F18，600/600、800/800 与仅另案 600/300 分列。新聚簇 211000–211049。CPU 0 CU，复检 7 项通过，28 回合烟测、1400 回合全量完成。28 图需求末位按历史三哈希校正，补跑 476 回合未改轨迹。未改旧环境、参数、断点或版本。浏览器实机、独测和训练未验证。

## 2026-12-29 21:00 UTC+8 · 未审查 · 240 · E140 归档，E141-A 多样性未通过

[E140 报告](../../experiments/V2.3/E140_c1rl/report.md) · [E141 方案](../../experiments/V2.3/E141_hold/plan.md) · [配置](../../experiments/V2.3/E141_hold/config.yaml) · [门禁](../../experiments/V2.3/E141_hold/gates.csv) · [报告](../../experiments/V2.3/E141_hold/report.md)

E140 训练完成，但远端单测失败后仍继续执行，端到端验收 FAIL。本机末轮同图补评 50/50，平均 D04 22.0899，低于 C3 的 23.5266。E141-A 在首次有效重停按 5/10/15/25/35 s 比较解除动作，含活跃批、总量与同批重刹对照。Mac CPU 零训练 138 图 × 16 臂，A0 全程复现 C3。新 40 图有 36 图出现有效差异，主判安全上界 +2.2121 分，仅 1 个动作在至少 4 图独占最优，要求 2 个。按 §20 停止 B/C，保留 C3，D11 待另批。本棒未用云端、未改物理、奖励、环境语义、版本或断点，未提交、未推送。

9 项单测、五图烟测、2208 回合与留一复核完成。离线页通过 Node VM 检查，真实浏览器未验。下一步由 Hermes/Agy 核对 141006 的活跃批与旧批豁免边界、固定动作资格及留一敏感性。根目录指定 venv 执行 `python -B -m v23_fog.e141_verify` 只读复核。

## 2026-12-29 17:55 UTC+8 · 研究者批示 选1 · 未审查 · 236 · V2.3 规则线冻结

[本轮问答](../../research/dialogues/20261229-1755-Mac-Hermes-rule-freeze.md) · 研究者“推，选1”：E137/E138/E139 已推送 `6365ba6`/`ca15843`/`dece678`；C3 无直返全扫描为保底基线（50/50、20/20、20/20、8/8），P3 记带已知残余风险变体不设默认；不做 E140；下一轮待拍板协议层 float32 双口径与 C1-RL 训练。

## 2026-12-29 17:41 UTC+8 · 未审查 · 235 · E139 零训练修补与消融预检

[E139 报告](../../experiments/V2.3/E139_ablation/report.md) · [预注册](../../experiments/V2.3/E139_ablation/plan.md) · [配置](../../experiments/V2.3/E139_ablation/config.yaml) · [本机文件摘要](../../experiments/V2.3/E139_ablation/local_only.txt)　21/21 门通过。C3、P3 在开发、原压力、随机聚簇和完整夹具上各为 50/50、20/20、20/20、8/8。P3 开发均耗 188.133 kJ，均时 1369.85 s。比 P2+ 省 8.95 s，比 P0+ 多用 20.45 s。实跑 698 回合，复用 380 条，24 项测试通过，1078 条动作按共用物理函数回放一致。浏览器实机界面和下载未验。137005 与 P0+ 同时返抵但多耗 0.051 kJ。137012 误锁，比 P2+ 多用 752.5 s。CE4 的 C3 仍仅余一步。

## 2026-12-29 16:50 UTC+8 · 未审查 · 234 · E138 零训练修补预检

[E138 报告](../../experiments/V2.3/E138_repair/report.md) · [预注册](../../experiments/V2.3/E138_repair/plan.md) · [配置](../../experiments/V2.3/E138_repair/config.yaml)　12 项门禁均通过。C2、P2+ 在开发、原压力、随机聚簇上分别严格成功 50/50、20/20、20/20，独立列示的五张诊断图各 5/5。复用 450 条，实跑 215 条计分回合。CE4 首停仍滑出十个，靠复访补齐，C2 仅余一步。CE5 公开比严格早 108 步。15 项测试通过，665 条动作按共用物理函数回放一致，浏览器真实渲染与下载未验。本地大文件及 SHA-256 见 [清单](../../experiments/V2.3/E138_repair/local_only.txt)。

## 2026-12-29 16:11 UTC+8 · 未审查 · 233 · E137 零训练强规则预检

[E137 报告](../../experiments/V2.3/E137_precheck/report.md) · [预注册](../../experiments/V2.3/E137_precheck/plan.md) · [配置](../../experiments/V2.3/E137_precheck/config.yaml)　C 保留开发 50/50、原压力 20/20，随机聚簇由 B 的 7/20 提至 20/20，开发均耗 +0.0352%。P0+ 开发均耗 185.414 kJ、均时 1349.40 s，均优于 B 的 190.797 kJ、1390.35 s。六项门禁通过。本机原函数 1930 字段全同，历史 CSV 有 52 项末位差异，逐位复现未全过。 本地包 V2.3-E137_precheck.zip 与报告同目录，SHA-256 `e7890ee9e11829e809ea1b48df8f415d767d01a98a50e4d8011cabcb2631f438`。无训练，不接续 E136。

## 2026-12-29 13:22 UTC+8 · 未审查 · E136 暂停，四项验证待执行

[Antigravity 任务书](../../research/unreviewed/ANTIGRAVITY_E126_MEMORY.md) · [讨论依据](../../research/dialogues/20261229-1322-Mac-Codex-E126-memory.md)。研究者先查 E126 奖励与探索记忆，按 R1、M1、M2、R2 顺序，重点分辨地图是否改变方向并改善闭环搜索。尚无本轮实测，接收端运行前分配正式编号。禁训，自动任务保持停止，旧 E136 接续提示暂停。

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


[72 · E11 跨进程重放通过，接续 E12_update](../../experiments/V2.3/E11_replay/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E10 倒序误差通过，接续 E11 独立进程重放](../../experiments/V2.3/E10_encoder/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E09 环境恢复 15/15，接续 E10_encoder/plan.md](../../experiments/V2.3/E09_restore/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E08 公开接口 18000 步核验通过，接续 E09 环境恢复](../../experiments/V2.3/E08_public/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E07 服务代价验证完成，E08 接续隔离环境](../../experiments/V2.3/E07_refresh/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E06 有噪定位没有稳定改善，接续 E07 停问代价](../../experiments/V2.3/E06_noise/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E05 多起点挽回 45 个无噪大误差，待带噪复核](../../experiments/V2.3/E05_multistart/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[D04 直接拟合离线结果，存在尾部大误差](../../experiments/V2.3/E04_residual/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E03 线性定位合成噪声下失败，接续 E04 直接拟合](../../experiments/V2.3/E03_geometry/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E02 同图无干扰检查通过，接续 E03 辅助定位诊断](../../experiments/V2.3/E02_signal/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[D04 四项接口测试通过，下一项真实询问事件与重复观测](../../experiments/V2.3/E01_boundary/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E05 两组完成，无选择性跳过，不扩批，接续 D04 无坐标隔离](../../experiments/V2.2.1/E05_pair/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E04 12k 完成，需补验第 2 次在线监控](../../experiments/V2.2.1/E04_live/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E03 运行器跨进程与选择验证通过。下一步 E04 真实监控和安全恢复演练](../../experiments/V2.2.1/E03_bridge/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[E02 断点与选择通过设备内一致性检查，下一项接入验证和运行器](../../experiments/V2.2.1/E02_policy/report.md) · [本轮讨论与决策](../../research/unreviewed/JOURNAL.md)。


[V2.2.1-E01 隔离接口验证 5/5](../../experiments/V2.2.1/E01_opportunity/report.md)。尚未训练。下一项先做独立版本化存取，验证握手跨步和选择掩码，保持 E06 暂停与不扩批。


[E10 告警复查完成](../../experiments/V2.2/E10_pause/report.md)。通道 11 与 10 在两张图上各自连续触发。先导不扩批。下一项推进 V2.2.1 固定机会的隔离接口和必问等价测试，先保存计划。保留 E09 方向校准候选，后续独立验证。


[E08 冻结尺度响应](../../experiments/V2.2/E08_scale/report.md) · [E09 有界编码](../../experiments/V2.2/E09_bounded/report.md) · [交互汇总](../../experiments/V2.2/E09_bounded/comparison.html)。不扩批。下一步优先复核两次暂停的关联。


[E06 先导 1 完成 2 暂停](../../experiments/V2.2/E06_sensing/report.md) · [E07 零训练诊断](../../experiments/V2.2/E07_response/report.md) · 待审查


[E06 三组先导](../../experiments/V2.2/E06_sensing/plan.md) · 只开放种子 42。无辅助 A、DE0 与预测辅助 DE 分表，工程演练独立归档。


## Windows 奖励先导结果 · 2026-12-27 00:31

三组均已结束本次尝试，训练锁释放。E03 A 在 66,704 步因 10/11 路绕圈暂停。E04 B 跑满 160,000 步，末次开发集安全成功及全采均为 0/50，采集率 35.8%。E05 C 在 105,040 步因 1/15 路绕圈暂停。共同 40k 采集率依次为 38.7%、37.3%、37.5%。无组获准扩批。断点可读，独立测试未执行。三组对照见 outputs/V22/ABC_windows.html 和 ABC_windows.zip，详细报告在对应实验目录 report.md。下次优先复核贴边行为及动作，不自动恢复或修改奖励。


## Windows 奖励先导 · 2026-12-27 启动

研究者决定在 Windows 重新训练，不迁移 Colab 断点。E01 在 66,592 步的暂停记录保留，E02 仍留给主矩阵。
新入口 `ABC V22 Windows` 在 PyCharm 运行 `v22_fog.reward_pilot start all`，提示框需本轮授权参数。2026-12-27 00:23:55 北京时间启动 E03。使用 `ABC V22 Stop` 安全停止，指定组续训用 `ABC V22 Resume`，输入如 `V2.2-E03 --authorized`，须先复核暂停原因。各组断点含 arm 字段，不混用。不要重复启动。
三组独立先导均为 PPO、M3E、R600、双线性、16 路、seed 42、每组最多 160k 步，验证点 40/80/160k。A 沿用原奖励，B 只改采集训练距离，C 覆盖上限从 8 降至 4（具体幅度为执行选择）。绕圈导致该组暂停并保留报告，下一组独立从零开始。手动停止或工程故障不自动接续。
配置见 experiments/V2.2/E03_reward_A、E04_reward_B、E05_reward_C。进度以 outputs/V22/E03、E04、E05 内 logs/status.json 为准，reports 下保存 HTML/ZIP。网页默认 127.0.0.1:8765，TensorBoard 地址逐组见状态文件。Windows 79 项测试及旧回归 9 项通过，quick 在 8k 暂停并续至 12k。当前仅单种子诊断，尚未验证跨种子或独立测试表现。


## 新实验登记

先读[十项强制规范](../EXPERIMENT_RULES.md)，按[模板](TEMPLATE.md)在仓库根目录下的 `experiments/Vx.y/E01_实验短名/` 建档。新记录按时间倒序插在 006 之前，列出实验 ID、前序、状态、方案、配置、书面结果、交互报告、数据位置和验证缺口。未上传的资料写本地保存位置代号与校验值，不造无效链接。旧编号和原数据不迁移。

## 2026-12-24 · V2.2-E01 位置通道对照（已执行先导，按 §22 结项）

承接 V2.1-E01 复评及 R4/R8。[方案](../../experiments/V2.2/E01_position_channel/plan.md) · [配置](../../experiments/V2.2/E01_position_channel/config.yaml) · [冻结与验收](../../experiments/V2.2/E01_position_channel/freeze/README.md) · [结项报告](../../experiments/V2.2/E01_position_channel/report.md)。bilinear-42 实跑 66,592/160,000 步，因 lane 10/11 持续绕圈告警暂停。40k 开发图安全成功与全采均 0/50，采集、发现均 39.5%，覆盖 37.6%。其余 8 作业未启动，按 §22 取消，D10 延后另编号。

## 2026-12-22 · V2.1-E01 云端工程验证

承接 006 与 Q9-C。8 组测速完成，2 组恢复终点一致，合计 20 万步。 [方案](../../experiments/V2.1/E01_colab_gpu/plan.md) · [配置](../../experiments/V2.1/E01_colab_gpu/config.yaml) · [书面报告](../../experiments/V2.1/E01_colab_gpu/report.md) · [交互页面](../../experiments/V2.1/E01_colab_gpu/report.html) · [汇总](../../experiments/V2.1/E01_colab_gpu/summary.csv)。云端日志和断点见执行端 outputs/E01/run01，未验证 Windows 和独立地图。

## [006 · V2.1 最终归档](006-v21-final/README.md)

覆盖 L01–L35 与三轮 B 复核，含 38 份逐轮交互报告。七算法 × 两机型 × 七半径的 [统一规划对照](006-v21-final/index.html) 已完成。[分组表](006-v21-final/rates.csv) 和 [保留的失败案例](006-v21-final/regressions.csv) 可直接查看。旧 005 与后续实验使用不同状态、预算和地图。

从 [项目入口](../../README.md) 进入。先核对 [数学口径](../FORMULAS.md)、[交接文档](../../HANDOFF.md) 与代码提交，再读对应实验。日期为建档日期，历史实验的精确执行时间以原日志为准。

|编号|状态|数据范围|最重要的限制|
|---|---|---|---|
|[001 历史循环](001-uav92-500k.md)|历史，部分完成|75 RL + 6 基线，4050 条末轮记录|缺测条件不能作零分|
|[002 离散 40k](002-uav4000-40k.md)|末轮验证完成|96 RL + 8 基线，2080 条末轮记录|同批地图复用，非独立测试|
|[003 连续单机](003-v21-plan.md)|仅计划|预期 144 RL + 8 基线|无实测，禁止套用 002 数据|
|[004 CUDA](004-v21-cuda-smoke.md)|已完成|PPO 2000 步，20 图|只验流程|
|[005 连续 40k](005-v21-144-pilot.md)|已验收|144 组，8 组基线，11680 条逐图记录|固定验证图|

## 005 末轮摘要（2026-12-19）

V2.1 预实验 144/144 完成，失败 0。末轮在 8 个条件等权下，PPO 采集率 88.49%、任务成功率 67.29%，Greedy 分别为 100%、73.75%。10 m 下六种学习策略均未全采，PPO 采集率 54.17%，Greedy 全采率 100%、成功率 45%。固定 20 张验证图，未做独立测试。

## 10 m（各条件等权）

|策略|采集 %|服务 %|全采 %|成功 %|节点/MJ|
|---|---:|---:|---:|---:|---:|
|Greedy|100.0000|100.0000|100.0000|45.0000|48.6416|
|PPO|54.1667|55.0109|0.0000|0.0000|0.0000|
|SAC|31.6667|32.9040|0.0000|0.0000|0.0000|
|TD3|26.6250|27.0662|0.0000|0.0000|0.0000|
|DDPG|23.0417|23.4563|0.0000|0.0000|0.0000|
|A2C|51.1250|51.8712|0.0000|0.0000|0.0000|
|DiscreteDoubleDQN|23.2500|24.1064|0.0000|0.0000|0.0000|

## 全部半径（各条件等权）

|策略|采集 %|服务 %|全采 %|成功 %|节点/MJ|
|---|---:|---:|---:|---:|---:|
|Greedy|100.0000|100.0000|100.0000|73.7500|82.6433|
|PPO|88.4896|88.7109|74.3750|67.2917|68.1196|
|SAC|76.4375|76.9540|38.9583|12.2917|12.8099|
|TD3|49.7292|50.2269|12.5000|5.0000|5.0838|
|DDPG|50.5938|51.1054|17.2917|9.1667|8.9404|
|A2C|76.3438|77.0254|7.5000|0.2083|0.2336|
|DiscreteDoubleDQN|36.0625|36.6658|0.0000|0.0000|0.0000|
