# UAV4000 云端开发交接

开发分支为 `research/unreviewed-20261227`。主分支未合并这批实验。自动任务已按用户要求停止。下文仅用于开发和核验数据，不启动训练。

## 获取分支

```bash
git clone --branch research/unreviewed-20261227 --single-branch https://github.com/JiaJu814/UAV4000-V2.1.git
cd UAV4000-V2.1
git branch --show-current
python -B tools/cloud_handoff.py
```

在已连接仓库的云端工作区直接选择上述分支，从项目根目录运行最后两条即可。交接检查只用 Python 标准库，建议 Python 3.11。预期输出为 `OK: 100 flights, 575 fourth-response ticks match E134`。

## 当前进度与入口

- [研究接续表](../research/unreviewed/NEXT.md)与[逐轮日志](../research/unreviewed/JOURNAL.md)保留了助手提案、失败和后续决策。审阅时注意区分传统规划、辅助策略与无辅助学习。
- [E126 先导](../experiments/V2.3/E126_actor_pilot/report.md)为最近一次训练。两个条件各 12000 步，开发评估均未成功。断点在本机保留。
- [E134 固定航迹表](../experiments/V2.3/E134_fixed/pairs.csv)和 [E135 差异尾部](../experiments/V2.3/E135_tail/report.md)是最近完成的定位分析。E135 可使用已跟踪的表格复算。
- [E136 方案](../experiments/V2.3/E136_silence/plan.md)尚未执行。[询问记录](../experiments/V2.3/E136_silence/query_windows.csv)提供该方案所需的历史输入，交接检查没有计算 E136 的实验指标。

## 数据格式

记录从 E126 两个零噪声开发组的已存动作还原。每个 `arm,seed` 是一条轨迹，按 `tick` 升序，每行是一次完成的询问，包含无人机询问起止平面坐标，单位米。序号从 1 开始，每步 2.5 秒。保留无人回复的窗口，不能将未发生询问的控制步当作静默。轨迹可能持续到最后一次回复之后。

`reply_mask` 为十进制整数。节点编号与 E134 一致，从 1 到 20。判定第 i 个节点是否应答使用 `bool(int(row["reply_mask"]) & (1 << (i - 1)))`。处理某个节点时只取截至该节点第四次回复的窗口，不能使用未来观测。需要真值做离线核验时，可按 `v22_fog.maps.MapRegistry().load(seed, "dev")` 复原对应开发图。导出时已比对 50 张开发图两组坐标。不要向策略输入真值或访问独立测试图。

## 开发环境

Linux x86-64 的 Python 3.11 CPU 开发环境可按以下命令准备。原 [requirements.txt](../requirements.txt) 保留 CUDA 12.8 版本约束。请按环境二选一。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements-dev.txt
python -B -m unittest discover -s v23_fog -t .
```

CPU 安装命令为环境建议，尚未在远端 Linux 上安装验证。本机验证使用 Python 3.11 和现有 PyTorch 环境。云端无需启动监控、执行调度或配置密钥即可读取以上表格。

## 保留在本机的内容

Git 未包含模型权重、优化器与随机状态断点、完整训练日志、逐步轨迹、机器专属 IDE 设置及离线 ZIP。仅克隆分支不能恢复训练或重跑所有依赖本地缓存的旧脚本。请勿将整个 `outputs/` 加入 Git。仅有原始 E126 本机缓存的维护者可用 `python -B -m tools.cloud_handoff --export` 重新生成询问表。
