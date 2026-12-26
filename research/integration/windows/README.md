# Windows 研究交接与验收

本目录记录 2026-12-26 Windows 端实测，科研档案冻结在 `4479926873af947e375378b5d19f4b1eb42a33c1`。后续工作应先核对实时状态。下列文档不授予启动实验、远程执行或发布权限。

- [验收结论](acceptance_report.md)与[两端复核](cross_review.md)
- [Codex 独立答卷](codex_understanding.md) · [阅读清单](codex_coverage.md) · [Antigravity 独立答卷](antigravity_understanding.md)
- [工程环境](environment.md) · [GPU 自检](gpu_verification.md) · [接力测试](handoff_test.md)
- [待开发的接口与边界](future_interfaces.md) · [只读检查程序](../../../tools/windows/windows_handoff.py)

## 新会话在仓库根目录执行

~~~powershell
python -B tools/windows/windows_handoff.py
python -B tools/windows/windows_handoff.py --remote
~~~

使用项目 Python。第一条只查本机和 Tailscale 客户端已有状态。第二条另用 git ls-remote 查询已核对的上游 main，不执行拉取、合并、写配置、模型推理或训练。仓库改名后要先更新上游核对规则。程序不输出设备地址、密钥或项目的绝对位置。

`null` 表示没有验证。`changed_files` 包含本机未提交文件，不能直接重置。`training_processes` 仅统计可见且匹配已知模块的进程，仍须核对日志心跳、排队清单、锁及另一执行端的任务。配置有 SDK 名称不等于 IDE 能运行，须从 PyCharm 的 01 检查实际解释器和退出码。

再读根目录 AGENTS、项目介绍与交接、路线、公式、实验索引、[研究状态](../../STATE.md)、[决策](../../DECISIONS.md)和[原文索引](../../INDEX.md)，回查对应提案、用户回应和最新修订。确认有无保留意见、缺答和需要单独授权的事项。
