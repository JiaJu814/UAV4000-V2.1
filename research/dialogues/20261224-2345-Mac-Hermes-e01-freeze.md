# 2026-12-24 · V2.2-E01 云端先导前冻结判据 · Mac Hermes + Codex + Antigravity

2026-12-24 23:18–23:49 UTC+8 / 前序 [V2.2 三阶段收敛](20261223-1856-Mac-Hermes-v22-converge.md) / 核对代码 `4f9ad2b`（`origin/main` 同步）/ 资料：`experiments/V2.2/E01_position_channel/`、`docs/V22_CLOUD_RUN.md`、`research/DECISIONS.md §16`、R4 原始报告与本机留痕 `~/.hermes/uav4000-runs/20261224-2330-e01-freeze/`（`codex_round1.md`、`antigravity_round1.md`、`antigravity_round1b.md`、`codex_grill_antigravity.md`、`antigravity_grill_codex.md`、`summary.md`）。

## 可分享的问答

**背景**：V2.2-E01 比较 CNN 第二通道三种位置编码：② 2×2 双线性、③ 固定宽度高斯 σ=200 m、⑤ `R_d` 探测圆掩码；PPO 16 路 × M3E × R600 × 种子 {42,43,44} × 16 万步 = 9 作业，50 张开发图（40k/80k/160k 检查点）、100 张封存测试图，主门槛 +6.0pp、决胜序 ②>③>⑤。代码、云端入口与工程验收已完成：Colab T4 `check --cloud`、77/77 单测、P0 8 组（均 50/50 安全成功与全采）、smoke 6/6（含 11008→12000 恢复）、旧版回归 9/9（修复 `v21_final/training.py` 缺 `import os` 一行，提交 `4f9ad2b`）、R8 E01 320 回合复评与 GAE（实现误差 <1e-6，截断差见留痕日志）均已实跑。`plan.md` 原列“种子一致性、双候选过线、沉底饱和、跨半径容差、收敛判定、先导退化暂停线及 8/16 路追加条件尚待研究者在开跑前冻结”。

**2026-12-24 23:18–23:45**：按 `uav4000-orchestrator` v2.0 在后台启动 Codex（`gpt-6.3-astra` high）与 Antigravity（`gemini-4-carbon-high`）两轮独立盲审 + 交叉 Grill-me，均只读、不改文件、不训练、不申请 Colab。Antigravity 第 1 轮输出在 §5 末尾截断，随后同会话续补 §6–§8；Codex 第 2 轮初次 `codex exec resume -s` 参数不支持，修正为 `-c sandbox_mode="read-only"` 后成功。

**2026-12-24 23:47–23:49**：Hermes 提交完整决策卡（四问，含 Codex 与 Antigravity 的正反论据、反例、选项利弊与快捷批示示例）；研究者原话：

> 1A, 2A, 3A, 4A，然后继续

据此研究者确认 4 项选择（并接受决策卡中已收敛的技术默认）：
|项|研究者选择|核心内容|
|---|---|---|
|1|**1A**（Antigravity 双通道扩批线）|先导 `bilinear-42` 扩批前：G0 前置（含 03 quick 在 04 前完成）、无 L1/L2 暂停线；主通道 `W160k≥20%`（10/50）；10%–<20% 须同时 `W160k>W40k`、`F160k≥25%`、`collection≥60%`；<10% 不扩批|
|2|**2A**（双方统一 6pp）|③⑤均过 ②后，⑤须再对③满足完整胜出规则（均值≥+6.0pp、≥2/3 种子正向、最差种子≥−2.0pp、best 均值>0）才进 R800，否则选③|
|3|**3A**（Agy 收紧版 R800 容差）|Tier 2A `②vs⑤` R800：均值≥−2.0pp、≥2/3 种子≥0.0pp、最差单种子≥−4.0pp、best 均值≥−2.0pp、`D600+D800≥+6.0pp`；未通过则 E02 全局回退③/②，禁止分半径混用；披露 `I=D800−D600`|
|4|**4A**（双方推荐云端闭环）|确认 Colab T4 为正式执行端；`v21_final verify`（428 MB 旧档案）留 Windows 补验并记录；异常触发的 8/16 路诊断同机无故障复用 16 路先导仅补 1 个 8 路（+16 万步），异机成对 32 万步；追加预算另行授权|
|技术默认|已收敛|50 开发/100 封存；同图配对、种子等权；160k final 为主、best 同向辅验；主门槛 6.0pp、≥2/3 正向、最差≥−2.0pp；不删/换/追跑种子；共同沉底三臂 final<20% 且 P0>80% 暂停排障；三臂均≥94% 标饱和并记录；⓪ 原条件（极差<6pp 且 shuffle 降幅均<2pp）另行提请；收敛按平台 4pp/增长 6pp/退化 10pp 做预算内经验稳定性报告；L1/L2 工程与学习暂停线（安全成功回撤≥16pp、全采≥50%且返航损失≥30pp 等）在 160k pilot_review 前复核；任何改参/奖励/路数另开编号|

## 决策与依据

|方案|谁提出、谁确认|支持证据与限制|最强反例或代价|状态及原因|何时重开|原话或数据链接|
|---|---|---|---|---|---|---|
|1A/2A/3A/4A 冻结判据|Codex+Antigravity 两轮独立/互审提案；研究者 12-24 23:49 明确批示|Colab 实测 check/tests 77/P0 8/冒烟 6/旧回归 9/R8 320+GAE；代码 4f9ad2b|c/agy 对 10%–20% 宽松度、二次 6pp 天花板、双半径总和门槛、共同饱和处理仍有保留；Agy 另主张最差种子绝对下限未列为 4 项拍板|**已选并冻结**；记录于 plan.md、freeze/20261224-2349-freeze.md|规则字段变更或新证据出现另开编号；不改 E01 内预算|本文件；`freeze/20261224-2349-freeze.md`；留痕 `~/.hermes/uav4000-runs/20261224-2330-e01-freeze/summary.md`|
|Antigravity 第 1 轮 §5 截断|Antigravity CLI 输出截断|续补 §6–§8 成功，exit 0|早期截断版不能单独使用|已被续补版补全|不需重开|`antigravity_round1b.md`|
|Codex resume `-s` 参数不支持|Codex CLI 参数错误|改用 `-c sandbox_mode="read-only"` 成功重跑|首次失败未发送提示，无重复消息|已修复|不需重开|`codex_grill_antigravity.md`|

## 下一步
- 4A 的 03 quick 已于 2026-12-24 23:50–23:53 UTC+8 在 Colab T4 完成：运行1 12k finished + report；运行2 6k `stop --quick`→paused attempt1、`resume --quick --cloud --authorized`→attempt2 finished 12k + report；monitor/TensorBoard 均 HTTP 200；50 图验证约 23s；12k 仅工程验收（win/full 0/50，collection≈0.30–0.38），不作质量结论。
- **2026-12-25 00:00–00:03 UTC+8 04 先导尝试**：研究者明确授权启动；Colab T4 上 `bilinear-42` attempt1 运行至 66,592/160,000 步时因冻结告警（40k 后 lane 10/11 连续两窗 `circling`，轨迹集中右上角，`pause=True`，总 alerts 274=248 no_rx+26 circling）自动 paused；40k 开发验证 50 图 win/full=0/50、collection 0.395、discovery 0.395；无 NaN/异常退出、无设备降级。8 作业保持 waiting，`pilot_passed=False`；断点（40k/best/previous/resume@66592）与日志已备份，离线 HTML+ZIP 已生成（2.1MB）；会话已停机（usage 0 active，0.00/hr，余额 199.45）。
- 按冻结规则不自动恢复、不改参、不删重跑、不换种子；待 c/agy 独立复核日志/轨迹并由研究者裁决是否按原断点恢复或另开编号；扩批 05 未执行，正式训练仍 NO-GO。本轮结果归档未 commit/push；证据在本机 `~/.hermes/uav4000-runs/20261225-0000-e01-pilot/evidence/`。
