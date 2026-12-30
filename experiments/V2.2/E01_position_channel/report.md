# V2.2-E01 位置通道先导结项

2026-12-30，Codex 按 [§22](../../../research/DECISIONS.md) 结项。原执行端为 Colab T4，2026-12-25 的历史作业。本轮只读复核，没有恢复或新训练。

9 个作业中只派发 bilinear-42。16 路 PPO、M3E、R600，在 66,592/160,000 步时 lane 10、11 连续两窗绕圈触发自动暂停。40k 是唯一正式开发检查点。50 图全为未找齐超时，严格成功及全采均 0/50，节点采集与发现均 39.5%，覆盖 37.6007625%。80k、160k 和其余 8 作业无结果。队列原状态为 paused 1、waiting 8，研究决定取消未启动的 8 项，不改原状态文件。未完成位置通道对照，不能选优或宣称收敛。D10 延后至搜索打通后另编号。

[冻结原文及 04 中止记录](freeze/20261224-2349-freeze.md) · [原方案](plan.md) · [本轮核对及日志摘要](../E11_search_audit/verify.txt)。本地证据为主工作区 outputs/V22/E01/logs 下 status.json、bilinear-42/dev.json 和 alerts.jsonl，保留 resume.pt 及历史 e01_pilot_evidence.tgz。旧 03 quick 单列，未并入。原编号、环境、门禁、监控与恢复记录见冻结材料，旧 HTML/ZIP 在本地历史包 e01_report_artifacts.tgz，本轮未复验其交互。封存图未使用。
