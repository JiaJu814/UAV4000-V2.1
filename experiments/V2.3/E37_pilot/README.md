# E37 · 持续探索先导（助手提案，未审查）

[预注册](plan.md) · [参数](config.yaml)。PyCharm 选择 V23 E37 04 Start，05 Resume 只用于中断后，08 Status 查进度，09 Stop 安全停止。先通过模拟告警和三端检查。独立组 2016 步自动暂停一次，核验断点后续跑。人工停止不自动恢复。两组使用不同目录，已完成组缺少在线匹配证据时禁止跳过。输出位于项目内 outputs/V23/E37，各组 logs/status.json 和 live-尝试号.json 为核查入口。权重留本机。
