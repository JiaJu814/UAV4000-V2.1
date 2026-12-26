# UAV4000-V2.1 · 无人机数据采集实验

## 2026-12-27 02:22 UTC+8 · 未审查 · 13 · 先导报告、冻结动作验证与复查入口

E06 250/450 开发回合可用。离线页面首次 PowerShell 捕获无输出，改用子进程捕获独立 Edge，外部解析禁用，首屏三个画布、53 个选项和 42.3% 正确。E07 5716 条替换记录，原动作、位置与阴性对照通过。40k 末段 DE 方向反转响应仅 0.0027 m/s，DE0 为 0.755 m/s。登记下一轮先查尺度和权重，不将事后诊断当成因果结论。冻结权重与训练接口未改。


## 2026-12-27 02:19 UTC+8 · 未审查 · 12 · 不扩批，保存冻结模型检查脚本

DE 在 66752 步地图 108265、10 和 11 路绕圈暂停，与 A 同图。三个断点、共同初始策略、地图和权重一致性检查通过。仅 DE0 完成且成功为零，43/44 与封存测试不派发。离线汇编与 ZIP 校验通过。批 5 重新推理与原批 50 有最大 25.62 m 路径差，成本单列。E07 按已登记的原动作重放法逐帧核验。


## 2026-12-27 02:18 UTC+8 · 未审查 · 11 · 追加冻结诊断方案和后续路线

DE 的 40k 采集 39.3%，成功 0。DE0 末轮首段与末段平均路程约 3260 与 414 m，末段 34 图无新发现。为区分特征响应与慢行，先登记 E07 只读诊断，未追加任何训练。NEXT.md 分开既定研究问题和助手提案，明确版本依赖及停止条件。


## 2026-12-27 02:17 UTC+8 · 未审查 · 10 · DE0 完成，启动 DE 与分时诊断

DE0 160k 开发集 W=0/50，C=54.3%，H=0/50。锁、配对、断点验证通过后 PyCharm 单独启动 DE。监控网页与 TensorBoard 均正常。新增事后诊断，分 120 步统计行程、覆盖增量与发现数。回到至少 60 步以前轨迹 100 m 内定义为重访，近零动作及无方向差不统计最高分命中。重访可能服务节点，不能等同绕圈，方向一致性不能证明使用了特征。不改变预注册判据。


## 2026-12-27 02:15 UTC+8 · 未审查 · 09 · 同图审查工具

DE0 越过 A 暂停点，80k 采集率 45.6%，成功 0/50。新增只读汇编脚本与离线交互模板，按相同地图展示三组，未达检查点留空，坐标只在展示时取 0.1 m，统计按全精度算。方向分数极差、离边后再发现、末段贴边用于诊断，不能替代 W。待三组终止后复核。


## 2026-12-27 02:13 UTC+8 · 未审查 · 08 · 排除共用工程故障后启动 DE0，登记事后成本回放

A 的断点与验证权重匹配，锁释放，告警只见无接收和绕圈，保留暂停。DE0 通过 PyCharm 独立启动，5744 步网页和 TensorBoard 验证一致。40k 采集 42.3%，成功 0。表格补充失败类别、权重哈希、采样峰值和整段吞吐。原始日志缺单特征耗时，计划全部先导停止后只在 40k 开发图 23000–23004 上各做一次 CPU 批 5 回放，记录时延及相对原批 50 路径误差。仅工程估计，无梯度、无独测，不替代训练成本。


## 2026-12-27 02:11 UTC+8 · 未审查 · 07 · A42 首停与分析补项

c9374e0 启动 A，监控 11984 步日志一致。66496 步通道 10、11 持续绕圈，触发窗口跨度 75.51 m、路程 784.24 m。保留 resume，核查通过才独立开展 DE0。补齐 H 最长连续时长、终点、接收和服务统计。


## 2026-12-27 02:09 UTC+8 · 未审查 · 06 · 冻结先导与只读分析脚本

三组恢复检验全部 6/6，回归 9 项通过。新增 e06_review 逐图核对哈希、按辅助分类和共同步数配对，待真实日志验证。下一步按用户授权逐个启动 42，保留所有暂停。


## 2026-12-27 02:06 UTC+8 · 未审查 · 05 · 停止接口兼容修复

增设 E06 演练的 8k 安全停止后重测，旧最小状态的 test_retry_stop_read_and_preserve_missing_default 缺 experiment 字段而报错。改为缺省不启用 E06 分支，E06 的实际判断未变。A 与 DE0 恢复六项一致；400 次无训练校准的新增面积全图占比绝对误差均值 0.0583 个百分点、最大 0.2394 个百分点。


## 2026-12-27 02:05 UTC+8 · 未审查 · 04 · 校准与接续安排

仅用 21000–21049 诊断图，在 50 个已知状态各比较 8 个候选与同指令实际新增细格。E 的粗格近似误差单列。本机设置每小时检查的接续任务，只在本分支开展有依据的工作，活跃训练不得重复启动。V2.2.1 自主询问、V2.3 无坐标搜索沿用路线；V2.4 未定义，候选另记，不能当成已有要求。


## 2026-12-27 02:03 UTC+8 · 未审查 · 03 · 验收前核对

85 项单测及 9 项旧回归通过。新增 e06 入口，锁定单臂只允许 42。验收比较连续与 8000 步停机恢复的首批张量摘要、6 次更新记录、末轮模型与逐图汇总。使用单 CPU 线程、CUDA 确定性设置。先导另由 PyCharm 共享配置启动。


## 2026-12-27 02:01 UTC+8 · 未审查 · 02 · E06 观测实现

三组均为 99 维、相同 A 奖励，新列零初始化。DE0 静态环带与 DE 的 8 路运动预测分开，预测只读取公开运动、询问及聚合覆盖。新增受阻状态与运动窗口快照、验证动作记录；旧断点不用于新组。待数值对照和验收。


## 2026-12-27 01:59 UTC+8 · 未审查 · 01 · 会话追溯与 E03–E05 证据

从本对话起点补录 ABC 实验、诊断、两版方案及决策。审查入口 research/unreviewed/README.md。E06 仅批准种子 42 先导和必要工程验收，扩批看结果。历史 IDE 绑定不随分支提交。


## Windows 奖励先导结果 · 2026-12-27 00:31

三组均已结束本次尝试，训练锁释放。E03 A 在 66,704 步因 10/11 路绕圈暂停。E04 B 跑满 160,000 步，末次开发集安全成功及全采均为 0/50，采集率 35.8%。E05 C 在 105,040 步因 1/15 路绕圈暂停。共同 40k 采集率依次为 38.7%、37.3%、37.5%。无组获准扩批。断点可读，独立测试未执行。三组对照见 outputs/V22/ABC_windows.html 和 ABC_windows.zip，详细报告在对应实验目录 report.md。下次优先复核贴边行为及动作，不自动恢复或修改奖励。


## Windows 奖励先导 · 2026-12-27 启动

研究者决定在 Windows 重新训练，不迁移 Colab 断点。E01 在 66,592 步的暂停记录保留，E02 仍留给主矩阵。
新入口 `ABC V22 Windows` 在 PyCharm 运行 `v22_fog.reward_pilot start all`，提示框需本轮授权参数。2026-12-27 00:23:55 北京时间启动 E03。使用 `ABC V22 Stop` 安全停止，指定组续训用 `ABC V22 Resume`，输入如 `V2.2-E03 --authorized`，须先复核暂停原因。各组断点含 arm 字段，不混用。不要重复启动。
三组独立先导均为 PPO、M3E、R600、双线性、16 路、seed 42、每组最多 160k 步，验证点 40/80/160k。A 沿用原奖励，B 只改采集训练距离，C 覆盖上限从 8 降至 4（具体幅度为执行选择）。绕圈导致该组暂停并保留报告，下一组独立从零开始。手动停止或工程故障不自动接续。
配置见 experiments/V2.2/E03_reward_A、E04_reward_B、E05_reward_C。进度以 outputs/V22/E03、E04、E05 内 logs/status.json 为准，reports 下保存 HTML/ZIP。网页默认 127.0.0.1:8765，TensorBoard 地址逐组见状态文件。Windows 79 项测试及旧回归 9 项通过，quick 在 8k 暂停并续至 12k。当前仅单种子诊断，尚未验证跨种子或独立测试表现。


## 2026-12-26 · Windows 协作接入验收

[Windows 接力验收](research/integration/windows/README.md) · [互评与勘误](research/integration/windows/cross_review.md) · [只读检查工具](tools/windows/windows_handoff.py)。独立答卷互评达到建议线，跨机消息往返仍待验证。本次未训练，未更新研究版本。

## 2026-12-24 · R8 旧回归修复（一行导入，未升级）

Colab 旧版回归发现 `v21_final/training.py` 的 `status()` 使用 `os.getpid()` 但缺少 `import os`（`NameError`），在文件顶部补一行 `import os`；无算法、参数、路径或断点格式变化。Colab T4 重跑 `uav_runtime.test_runtime` 与 `v21_final.test_batched` 9/9 OK（exit 0）；Windows 尚未重跑。原 [云端准备](docs/V22_CLOUD_RUN.md) 见下。

## 2026-12-24 · V2.2 Google Colab 训练准备（未放行）

为适配 Colab T4 的 Linux 和 CUDA 13.0 环境，[命令入口](v22_fog/__main__.py)的 `check`、`train`、`resume`、`quick` 新增显式 `--cloud`。从 `python -m v22_fog check --cloud` 开始，上传清单、依赖差异、审核和恢复步骤见[云端运行指南](docs/V22_CLOUD_RUN.md)。默认 Windows 门禁不变。[队列](v22_fog/queue.py)仍要求 CUDA、执行授权和先导审核，沿用断点格式，云端和 Windows 的 `outputs/V22/` 须分开保存，跨设备恢复未验证。项目仍为 V2.1，未改预登记、训练参数或调度。Mac 仅做 30 个 Python 文件语法检查；同轮已在 Colab T4 实跑 `check --cloud`、77 项单测（77/77）、P0 8 组（50/50 成功全采）与 smoke 6/6（含 11,008→12,000 恢复）并全部通过，日志备份在本机，未回传权重。未执行 03/04/05 作业，正式训练仍未放行。

## 2026-12-24 · V2.2 研究代码第二棒，项目仍为 V2.1

**B2-01 至 B2-06 整改。** 为避免 Windows 文件占用导致异常退出、单路探索中断队列及快速作业缺少开发证据，更新 [队列](v22_fog/queue.py)、[告警](v22_fog/alerts.py)、[验证](v22_fog/runner.py)、监控、报告和共享入口。状态读与原子替换遇到 PermissionError 最多各尝试 5 次，间隔 25 ms，耗尽后报错。正式作业和 smoke 的身份格式沿用，旧版以 smoke 身份生成的 quick 断点不可接续到新版 quick。完成断点和 final 均核验通过时沿用原尝试及曲线。仅作静态核对和 Python 语法检查，未执行用例。

为复核迷雾位置通道对照、避免重复启动和断点串用，在 [v22_fog](v22_fog/) 接入单队列、只读监控、告警及离线摘要，测试在 [tests](v22_fog/tests/)，生效配置模板在 [E01](experiments/V2.2/E01_position_channel/config.yaml)。按 A2/A3 隔离旧四包。沿用活跃帧方差、含起点的 2-opt 和 SAC 默认 Linear 初始化，补独测与恢复回归。参数见 [更新日志](CHANGELOG.md) 和 [F18/F19](docs/FORMULAS.md)。

**尚未执行，正式训练暂停放行。** [预登记](experiments/V2.2/E01_position_channel/plan.md) 为 PPO、M3E、600 m、16 路、三种位置通道 × 42–44，9 × 160000 步。04 只派发双线性 42 先导。05 用原目录、同配置摘要与身份恢复，拒绝旧版、不同诊断设置或独立权重续训。保留双断点和每次尝试，不承诺跨平台逐位一致。Mac 验证限 Python 语法，Windows、GPU、PyCharm、网页、TensorBoard、告警、报告和全部测试均待验收。

### Windows 入口（取得对应授权后）

工作目录为仓库根，01–09 省略 PyCharm 项目模块名，按 Python 模块 `v22_fog` 运行。共享配置使用 `.venv/Scripts/python.exe`，Python 3.11 x64、CUDA 12.8，依赖用 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`。五包同一环境，网页和 ZIP 用标准库，实测图用 Matplotlib。下面参数接在 `python -m v22_fog` 后。03–09 的 `$Prompt$` 填额外参数，不预存授权或私有路径。宏未展开时在本机运行参数栏替换宏。正式训练只能在 PyCharm 04/05 执行。

|V22 共享配置|模块参数|用途|
|---|---|---|
|01 Check Environment|`check`|核对解释器、锁定依赖、资源、CUDA 分配、写入和配置|
|02 Unit Tests|`tests`|发现并执行 V22 unittest，失败返回非零|
|03 Quick Job|`quick --authorized`|隔离 PPO 单作业，12000 步做一次带轨迹的 50 图开发验证，供三端联调|
|04 Start E01|`train --authorized`|新建 E01，先导完成停在 pilot_review|
|05 Resume Queue|`resume --authorized`|恢复未完成项。先导审核通过并获扩批授权后另加 `--pilot-passed`。03 的恢复加 `--quick`|
|06 Independent Test|`independent-test`|另填三份文件及各自外部 SHA-256，封存期禁用|
|07 Offline Report|`report`|从已提交到断点的开发评估生成本机 HTML、CSV、ZIP，缺数据保留 NA|
|08 Live Monitor|`monitor`|仅启动本机只读查看器，不派发。端口可用 `--port 0` 自动分配|
|09 Safe Stop|`stop`|按会话请求停派、完整采样拍保存，默认等 180 秒。超时保留请求，查 08 和 PID 确认退出|

03 默认作业正常完成后，在 `outputs/V22/quick/checkpoints/quick-42/` 保存 `12000.pt`、`best.pt`、`final.pt`、`resume.pt`，在 `outputs/V22/quick/logs/quick-42/` 保存 `dev.json` 和 `latest.json`。只做正常开发验证，无置零或 shuffle。单独复查 best 时填 `--authorized --stage dev --folder outputs/V22/quick/checkpoints/quick-42`。其他阶段可填 `--authorized --stage recheck`、`--authorized --stage p0` 或 `--authorized --stage smoke`。smoke 只测速和检查恢复，无开发验证。详见[交接](HANDOFF.md)。

06 参数为 `--config CONFIG --config-sha256 CONFIG_SHA256 --weights ACTOR --weights-sha256 WEIGHTS_SHA256 --manifest MANIFEST --manifest-sha256 MANIFEST_SHA256`，三个摘要分别来自外部冻结记录。清单含原始 identity 对象和升序 seeds，配置为作业的 config.json，权重为已冻结 actor 包。独测输出单独留存，禁止用于调参。

### 查看、停止与报告

03 默认作业在 `outputs/V22/quick/`，04/05 默认在 `outputs/V22/E01/`。07–09 提示框留空操作 E01，填 `--quick` 操作 03。启动屏显示 PID、实际设备和两个回环地址，网页首选 8765，冲突改用系统端口。TensorBoard 缺失或启动失败不派发。网页每 5 秒刷新，运行中心跳超过 10 秒标过期。关闭页面不发停止指令，IDE 退出行为未测。08 可在队列退出后单独查看留存日志。

监控从最近 5000 行指标中筛选当前尝试。07 只列各作业已有开发记录的验证步，默认显示最新已完成步。两处回放均按轨迹行的半径和时域绘制。排除正常返航后，每路连续 120 步无接收保存轨迹，普通 `no_rx` 控制台每作业每 30 秒最多一次。全局步达到 40000 且预热结束后，至少两路各连续两窗贴边停滞或转圈才申请运动暂停，允许跨相邻回合。见 [F19.2](docs/FORMULAS.md)。

队列文件为 `logs/status.json`，作业日志为 `logs/<作业>/{metrics,events,console,alerts}.jsonl`。告警自动启用，严重异常申请暂停，数值损坏或崩溃保留上一有效断点。09 不杀进程。权重与精确恢复数据分放在 `checkpoints/<作业>/` 内，TensorBoard 按作业与尝试隔离。07 每次在 `reports/<实验号>_<UTC时间>/` 新建 report.html 和 ZIP，当前提供基础摘要、六指标、失败轨迹、筛选与导出。完整离线验收、同图叠加和节点级服务回放待补，禁止将占位页作为科研结果。

## 2026-12-22 · V2.1 默认批量训练

根据 [E01 测速](experiments/V2.1/E01_colab_gpu/report.md)，`python -m v21_final train` 默认由 [共享训练循环](uav_runtime/runner.py) 运行 PPO（CUDA 16 路）和 SAC（CUDA 8 路）。单模型聚合多路环境，仍为 16 万总交互步，4/8/16 万步关闭探索、在 CPU 上验证。其他五种策略与旧预实验入口不变。使用 `--serial` 复现旧 CPU 串行路径。旧推理权重仍能评估，续训只接受同条件的新训练快照。见 [运行说明](v21_final/README.md) 和 [交接](HANDOFF.md)。

本次仅做 Mac 语法检查。E01 的单种子 2 万步测速不能证明本次 16 万步入口在 Windows 上的速度、恢复或策略质量。未升级版本。

## 2026-12-22 · V2.1-E01 云端工程验证

同机 T4 上，PPO 16 路与 SAC 8 路的稳态吞吐分别是各自 CPU 单路的 2.15 和 1.74 倍。SAC 8/16 路只差约 2%，单种子不作最优认定。单进程 RSS 上升，未证实学习质量提高。 [方案](experiments/V2.1/E01_colab_gpu/plan.md) · [结果与十项自查](experiments/V2.1/E01_colab_gpu/report.md) · [可下载的离线页面](experiments/V2.1/E01_colab_gpu/report.html)。保留原有入口与版本。Windows 和迷雾 CNN 仍待验证。

## 2026-12-22 · Q9-C 第一阶段（实现时状态）

为隔离 GPU 架构改造与迷雾建模，新增[单作业测速入口](uav_runtime/README.md)和[测试](uav_runtime/test_runtime.py)。沿用 V2.1 全观测 76 维、M3E 40 m，PPO/SAC 可指定 CPU 或 CUDA，1、8、16 路同步采集，固定 20,000 步，输出目录由调用者指定。新快照只用于该入口，旧入口、权重、算法、环境和版本未改。Mac 仅通过语法检查，Windows 性能、恢复与云端均未验证。详见[本轮决定](research/dialogues/20261222-1710-Mac-Codex-Q9.md)。

## 2026-12-22 · 跨设备科研讨论档案

[接手入口](research/STATE.md) · [为什么这样选](research/DECISIONS.md) · [逐轮问答](research/INDEX.md) · [两台电脑如何接力](research/README.md)

为保留方案取舍和研究者纠正，补录 Mac 上两条科研会话可读的 95 轮记录。首轮独立网络已选，共享 CNN 延后，GPU 改造顺序仍待确认。新增 research/ 文档与交接规则。核对目录和原文链接，并在新的 Antigravity 会话测试决策还原。未在 Windows 实测。版本仍为 V2.1，算法、参数、公式、训练入口、数据与断点兼容性均未变化。

## 2026-12-21 · 单机迷雾与后续研究讨论

[研究点子与 AI 评审问题](docs/RESEARCH_IDEAS.md) · [路线索引](docs/ROADMAP.md) · [公式 F18](docs/FORMULAS.md)

V2.2 拟先用单机按航程主动询问，比较探测与采集同半径的 600 m 和 800 m 两组。通信架构留到 V2.x 后续讨论。下方早期记录中先做复杂信道或直接上双机的顺序已调整。仅整理讨论，当前仍为 V2.1，代码、参数、路径、权重与断点兼容性均未改变，未启动新实验。

## 2026-12-20 · 所有版本的实验强制规范

**[十项规范与开发自查清单](docs/EXPERIMENT_RULES.md)** · [Agent 入口](AGENTS.md) · [实时监控验收](docs/TRAINING_MONITOR.md) · [离线报告](docs/INTERACTIVE_REPORT.md) · [实验模板](docs/experiments/TEMPLATE.md)

新实验先建档。正式训练从 PyCharm 启动，Run 控制台、实时交互式网页与 TensorBoard 同时可用，每轮交付中文离线交互报告。下方历史指令不授予启动或推送权限。此次仅发布规范，未实现新监控功能，未改变版本、算法、参数、路径或断点。

## 2026-12-20 · V2.1 最终归档

[实验方案、结果与逐轮报告](docs/experiments/006-v21-final/README.md) · [交互总览](docs/experiments/006-v21-final/index.html) · [运行与复核](v21_final/README.md) · [结论和未达项](docs/experiments/006-v21-final/报告.md)

为改善 10 m 连续采集和 Q16 后期退化，新增独立 76 维入口、相对动作、稠密训练信号、开发集保留权重和统一辅助规划。保留原 68 维 4 万步入口及 005 记录，两种权重不通用。新入口按条件训练 16 万步，输出由 `--out` 指定。七算法有、无辅助规划各 29,400 回合。98 个条件有 66 个改善、29 个不变、3 个下降。完整表按机型和通信半径分列。

下载仓库后打开 `docs/experiments/006-v21-final/index.html`。执行 `python -m v21_final verify` 只核对数据。下文按日期保留早期记录。V2.2 尚未启动。

## 2026-12-19 · 实验分析默认交付交互报告

为方便跨设备复核，每次实验分析按 [交互式报告规范](docs/INTERACTIVE_REPORT.md) 提供离线对比表、轨迹播放、诊断图和数据包。已检查文档链接。仅新增报告要求，训练代码、参数、输出路径、版本和断点格式不变，其他设备的执行情况待验证。

## 2026-12-19 · 项目名称统一为 UAV4000-V2.1

为便于辨认版本，GitHub、Windows 项目目录和 PyCharm 使用同一名称。已核对 Git 历史和 1,017 项实验文件。现有其他设备请先检查工作目录，再用 `git remote set-url origin https://github.com/JiaJu814/UAV4000-V2.1.git` 更新地址。其他设备尚未核验。训练代码、超参数、相对输出路径及权重格式不变，未重新训练。

## 2026-12-19 · Windows 预实验已验收（V2.1）

V2.1 预实验 144/144 完成，失败 0。末轮在 8 个条件等权下，PPO 采集率 88.49%、任务成功率 67.29%，Greedy 分别为 100%、73.75%。10 m 下六种学习策略均未全采，PPO 采集率 54.17%，Greedy 全采率 100%、成功率 45%。固定 20 张验证图，未做独立测试。 [004 单作业](docs/experiments/004-v21-cuda-smoke.md) · [结果摘要](docs/experiments/README.md) · [005 完整档案](docs/experiments/005-v21-144-pilot.md)。仅补录实验结果，训练参数、版本、路径与断点兼容性不变。下文待验证事项以本条为准，请勿重复启动。

**WJJ 台式机运行入口**　[让 Codex 执行 V2.1 的 144 组预实验](docs/V21_WINDOWS_RUN.md)。包含环境配置、单元测试、CUDA 冒烟、启动和实验建档。

## 2026-12-18 · 跨设备研究索引（文档更新，保持 V2.1）

**当前代码 9a3c22d，单机全观测、单链路。Windows 运行结果待确认。** 先读 [公式与推导](docs/FORMULAS.md) 和 [实验档案](docs/experiments/README.md)，再按 [HANDOFF](HANDOFF.md) 接续。历史数据见 [001 循环实验](docs/experiments/001-uav92-500k.md) 和 [002 离散 40k](docs/experiments/002-uav4000-40k.md)。[003 连续实验](docs/experiments/003-v21-plan.md) 为预案。

### 已确认的通信路线

1. 先做 Q6-A。圆内独占满速恒定，2–5 秒表示满速需求。单链路为对照，后续有限并行按最短剩余需求选择节点，共享同一总带宽。K=2 为建议起点，K=4 为候选扩展。
2. Q5 先数学规则再 RL。比较均分、需求倒数、窗口倒数及截止时间约束分配。补单链路 EDF 排除调度混杂。保持总资源固定，不能给每个节点复制全部带宽。当前代码尚未实现并行。
3. 再做 Q6-B。按距离、信道与带宽计算实际 bit/s。之后推进单机战争迷雾，再引入双机。目标发现方案 B/C 与通信速率 A/B 是不同决策。
4. 只有修改代码、实际运行且用户明确通知升级后才更新正式版本。每批新实验单独建档，包括失败与中断。公式变动在公式文件中追加记录。

## 2026-12-18 · v2.1 单机二维连续运动与移动采集

原先只要线段碰到通信圆就完成采集，无法检验减速与悬停的价值。当前版本让策略控制目标速度，环境按圆内实际分配的通信时间累计进度。固定 20 节点、4 km × 4 km、全观测。保留 uav92 离散基线和 v2.0-step1-continuous 标签。

- 改动涉及 uav_cont 环境、六种策略的输入与回放、Greedy 制动、评估和 pilot_cont.py。固定加减速 2 m/s²，速度上限 20 m/s，2.5 s 控制周期，物理间隔最多 0.1 s。单链路分时，需求 2–5 s，支持中断续传。接收机增量 0.5 W 为可替换假设。
- 状态 66 → 68 维。旧模型及回放不兼容。输出按地图模式、步数及验证间隔隔离在 `outputs/pilot_cont_v21/<map_mode>/s<steps>_e<eval_every>/`。数据续传只限同一回合，训练中断仍需重跑未完成作业。
- Mac 已对 14 个变更 Python 文件做 py_compile 语法检查。Windows 单测、CUDA 冒烟、正式训练、动力学实测与时间步收敛均待验证。旧版得分不代表本版本效果。

## 研究路线与版本边界

| 版本 | 观测与任务 | 研究目的 |
|---|---|---|
| V1.0 | 单机二维离散，全观测 | 原始基线 |
| V2.0 | 单机连续，全观测 | 对比方向、速度和圆形接触 |
| **V2.1 当前** | 单机连续，全观测，20 个静态点 | 加减速、边飞边收、悬停和续传 |
| V2.2 计划 | 单机战争迷雾 B | 主动询问，响应提供 ID、坐标和需求，记住已探索区域 |
| V2.3 计划 | 单机战争迷雾 C | 响应不含坐标，研究信号搜索与定位 |
| V3.0 / V3.1 | 双机共享地图，继而限制机间通信 | 分离探索协作与信息共享的贡献 |
| V4.0 | 部分目标移动 | 位置不确定性与数据新鲜度分开评估 |
| V5.0 | 城市三维 | 高度、建筑遮挡及垂直能耗 |

当前全观测指策略从起飞就能读取所有未完成节点的相对位置与剩余需求。后续分别定义发现、数据传输、机间共享三个范围。战争迷雾阶段需同时去掉观测和奖励中对未知节点的提示。先评估单机，再引入双机。

### 后续可分别研究的三个优化目标

1. 最大续航时间。在稳定平飞和固定预算下比较 P(v) 的最小值。
2. 最大航程。比较正速度下 P(v)/v 的最小值，单位 J/m。
3. 最短任务时间。在采齐、返航、电量约束下比较飞行和通信共同占用的实际时间。飞行中通信不能重复累计时间。

### 一步如何结算

策略给出二维目标速度。以 2 m/s² 沿速度差方向加速或制动，到达目标速度后匀速。2.5 秒内若提前达到目标速度就分段。常加速度段用 p(t)=p₀+v₀t+at²/2 求坐标，按最多 0.1 秒的弦段近似轨迹，用线段与通信圆的进入和离开时刻计算有效时长。非零速度的单点相切贡献零秒。速度为零且处于圆内时可以接收。

每张地图用独立随机流为每个节点生成 U(2,5) 秒的满速服务需求，同一地图种子跨算法一致。离开圆保留进度，全部清零才算采齐，仍需按原有预算回到基地并结算降落。节点奖励仅在完成时发放。每个接触事件区间优先剩余需求最短者，同值取较小节点编号。节点完成后立刻转给下一个，服务总秒数不超过经过时间。此规则假设单链路、恒定净速率、零切换开销，可能偏向短任务。

例：半径 10 m，20 m/s 匀速穿过圆心只有 1 s，需求 3.5 s 时还剩 2.5 s。可减速、悬停或再次飞过。若同时遇到两点且均在圆内 2.5 s，需求分别 2 s、4 s，结束后剩余 0 s、3.5 s。

推进功率按各弦段平均速度和时长累加，P(0) 已含悬停。仅有效接收时另加 0.5 W，不再按完成节点额外扣固定两秒。模型采用[旋翼稳态功率近似](https://arxiv.org/abs/1804.02238)，没有独立加速功率项。边界仍硬裁剪，返航能耗估计未计刹车和转向，基地按 20 m 内到达结算，未仿真降落制动。模型参数不代表实机标定。

[跨设备运行和验收](HANDOFF.md) · [更新明细](CHANGELOG.md)

## 历史更新记录（下方旧版本指令仅供复现）

### 2026-12-18（主线 `main` · `v2.0-step1-continuous`）
- **修改原因与思路**：落实跨设备协作规范，确保另一台设备的 Antigravity 和 Codex 拉取代码后能第一时间看懂设计思路、改动方案与下一步计划。
- **影响范围**：更新 `README.md` 顶部更新记录、`AGENTS.md` 协作规范、`CHANGELOG.md`，新增跨设备交接文档 [HANDOFF.md](HANDOFF.md)。
- **验证结果**：纯文档与规范同步，未改动算法逻辑。
- **未验证项**：`uav_cont` 单元测试与 GPU 预实验待 Windows 台式机（CUDA 12.8）运行验证。

### 2026-12-17（主线 `main` · 第一版已保留在标签 `v1.0-discrete-2d`）
- **修改原因与思路**：第一周 2D 离散版（`uav92/`）40k 预实验已跑通（四算法采集率 99.2%–99.7%、返航率 59.4%–61.3% 均超 Greedy）。按三步演进路线，先开展 **Step 1：单机二维连续化全观测**，为后续 Step 2（双机 + 战争迷雾 500–800 m 感知）和 Step 3（动态移动目标）打基础。
- **影响范围**：
  - 冻结保留第一版 `uav92/` 与 `pilot40k.py`（一行未改，永久标签 `v1.0-discrete-2d`）。
  - 新增平行包 `uav_cont/`（环境、能耗、状态、奖励、6 个算法、评估、测试）及调度入口 `pilot_cont.py`。
- **关键参数与路径变化**：
  - 动作空间：二维速度分量 `(vx, vy)`，`||v|| <= 20 m/s`，`DT_S = 2.5 s`，线段-圆相交防穿模采集。
  - 通信半径与基地：`RADII = (10, 50, 75, 100) m`（连续平面以 10 m 替代原 0 m），基地降落判定圆 `20 m`。
  - 能耗模型：Zeng Yong 旋翼 $P(v)$ 曲线，按 M4E/M3E `hover_power_w` 与 `cruise_power_20ms_w` 端点校准。
  - 状态与算法：66D（欧氏近邻排序 + 连续单位方向 + 节点块 `[4:64]` 乘 `1/√20`）；算法含 **PPO / SAC / TD3**（主力）、**DDPG / A2C**（弱对照）、**8 方向 DiscreteDoubleDQN**（离散对照）+ **连续 Greedy**。完整超参见 [CHANGELOG.md](CHANGELOG.md) 与 [HANDOFF.md](HANDOFF.md)。
  - 输出路径：`outputs/pilot_cont_v1/`（与第一版 `outputs/pilot40k_all_b1024_gpu_v4/` 完全隔离，断点互不兼容）。
- **验证结果**：Mac 端完成全部 24 个新 Python 文件的 `py_compile` 语法检查（`PY_COMPILE_OK`）。
- **未验证项**：Windows CUDA 端单元测试（`uav_cont.tests.test_continuous`）及 40k 预实验尚未运行。

---

项目目录名为 `UAV4000-V2.1`，以各设备的实际检出位置为准。Git 主线为 `main`（当前版本 `v2.1`，第一周离散基准完整保留在标签 `v1.0-discrete-2d` 及 `uav92/` 目录中）。

## 本地实验导航

在 PyCharm 打开项目根目录。在浏览器打开 [轨迹浏览页](tools/pilot_results.html)，可按机型、半径、算法、种子查看最佳与最差轨迹，以及对应的配置和四轮验证 JSON。两条轨迹可能取自不同地图，算法对照请看同图对照图。浏览无需启动训练。

| 本机路径 | 用途 |
| --- | --- |
| `outputs/pilot40k_all_b1024_gpu_v4/` | 核心指标对照.csv、epochs.csv、final_by_seed.csv、Greedy 对照及 96 组原始结果 |
| `outputs/pilot40k_all_b1024_gpu_v4/M4E_R0_DoubleDQN_42/` | 示例任务，含 trajectories/best.png、worst.png、评估记录与 final.pt 推理权重 |
| `analysis/figures/` | 学习曲线、分机型图、六项指标及 Fig7 同图轨迹 |
| `analysis/metrics/` | per_map.csv、nodes.csv 和 algorithm_overview.csv |
| `analysis/reports/` | UAV4000 报告、历史循环对照报告及交接汇总 |
| `analysis/provenance/` | 原包校验清单、核对记录、交接说明和原始绘图脚本。清单路径以归档重排前为准 |
| `logs/` | 可选的本地日志目录 |

Git 只分发代码、配置和文档。仅克隆仓库不会带回实验数据。原归档的 outputs 保持原目录结构，analysis 按表中类型归类。浏览页依赖这些本地文件，请保留相对路径。

## Windows 与 PyCharm

使用 Windows 64 位、Git、Python 3.11 64 位和支持 CUDA 12.8 的 NVIDIA 驱动。已跑通的环境为 Python 3.11.9、PyTorch `2.9.1+cu128`、NumPy 2.2.6、Matplotlib 3.10.3、psutil 7.0.0。训练入口使用 Windows 的 `msvcrt` 和 CUDA。

### 1. 获取项目并配置环境

首次在 PowerShell 中执行以下两行。已有仓库时进入项目根目录，确认 `git remote -v` 指向同一仓库并在 main 上执行 `git pull --ff-only`。

```powershell
git clone https://github.com/JiaJu814/UAV4000-V2.1.git
cd UAV4000-V2.1
```

在含 `pilot40k.py` 的目录逐条执行。已有可用的 Python 3.11 虚拟环境可跳过创建步骤。下方命令使用 [PyTorch 官方 CUDA 12.8 源](https://pytorch.org/get-started/previous-versions/)。

```powershell
nvidia-smi
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 matplotlib==3.10.3 psutil==7.0.0
.\.venv\Scripts\python.exe -m pip check
```

在 PyCharm 打开项目根目录，在 Python Interpreter 中选择已有解释器 `.venv\Scripts\python.exe`。工作目录为项目根目录。

### 2. 检查 CUDA 并运行冒烟测试

每条命令通过后再执行下一条。若版本不匹配、CUDA 不可用、测试失败或 GPU 回放测试显示 `skipped`，先排查解释器与驱动，暂缓训练。

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.__version__ == '2.9.1+cu128' and torch.version.cuda == '12.8', 'Check PyTorch build'; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item())"
.\.venv\Scripts\python.exe -m unittest -v tools.test_continuous_uav92 tools.test_control_uav92
.\.venv\Scripts\python.exe -m unittest -v uav92.tests.test_smoke uav92.tests.test_gpu_replay uav92.tests.test_unified66
```

第一条应打印版本、显卡名和 `1.0`。两组测试均应以 `OK` 结束。测试覆盖调度、短训与恢复、GPU 回放及 66 维观测，不能替代多进程压力测试。

### 3. 启动 96 组预实验

在 PyCharm 右键运行 `pilot40k.py`，或选择共享配置 `UAV 16 Pilot 40k All Radii - 96 jobs` 并点击 Run。也可使用下面的 PowerShell 命令。只选一种启动方式。若本地旧配置保留了 `--limit 18`，请清空脚本参数以使用默认值。

```powershell
.\.venv\Scripts\python.exe -u pilot40k.py
```

**默认并发 12**，等同于传入 `--limit 12`。`--limit` 与 `--workers` 均接受 1–18。内存紧张时可在原队列退出后用 `--limit 8` 重启。旧入口 08、09 用于其他实验。

两种机型 × 四个半径 × 四种算法 × 三个种子，共 96 组，每组 40,000 步，每 10,000 步在同一批 20 张地图上验证。另有 8 组 Greedy 基线。详见 [实验说明](PILOT40K.md)。

输出目录为 `outputs/pilot40k_all_b1024_gpu_v4/`。查看 `核心指标对照.csv` 时确认有 32 个组合，每组合 3 个种子。已有 `done.json` 的任务会跳过。若要从头重训，请在全部进程退出后将原结果目录移到本地 `archives/` 下的独立目录。

暂停、续训、并发内存限制见 [Windows 部署说明](WINDOWS.md)。

## 更新规则

每次改动在同一提交里更新本页，最新记录置顶。写明日期、改动原因、影响范围、验证结果及未验证项。涉及训练时还要说明参数、数据目录和断点兼容性变化。默认只维护一份工作目录，不额外保留版本 ZIP 或 Git Bundle。需要旧版本时用 git log --oneline 和 git show 查看。

## 更新记录

### 2026-12-16 · 对齐 Windows 预实验环境与默认并发

根据训练版本 `af7d356` 在 32 GB 内存主机上的运行记录，统一安装 PyTorch `2.9.1+cu128`，同步环境、冒烟测试和运行命令。预实验、共享 PyCharm 配置与两个旧调度入口默认并发改为 12，手动上限仍为 18。更新默认补位测试与参数覆盖检查。Mac 上仅做 Python 语法及配置静态核对，未在 Windows 重新安装、运行测试或训练。训练超参数、输出路径和断点格式不变。

### 2026-12-16 · 整合预实验与本地轨迹浏览

为避免在代码副本与结果目录之间切换，新增本地轨迹浏览页和目录说明，补充 Git 排除规则。归档核对通过 1,092 项 SHA-256，检查了 96 组配置对应的 677 条本地文件路径。移除七个本地旧诊断日志。训练代码、参数、原始输出路径和断点格式不变。未在 Mac 重新训练或测试 Windows 续训。

### 2026-12-14 · 统一调度上限与 Windows 部署

为便于 WJJ 台式机连续运行，将 96 组小试和两个旧调度入口的默认上限统一为 18。命令行可用 --limit 或 --workers 指定 1–18。保留每进程 OMP/MKL 单线程、内存保护和旧入口分批加载。算法、超参数、输出路径及断点格式不变。详见 [台式机操作说明](WINDOWS.md)。Mac 上 6 个变更 Python 文件语法检查通过，两个调度测试模块共 9 项通过。Windows CUDA 与 18 并发吞吐量尚未实测。

### 2026-12-14 · 统一工作目录和版本管理

将维护目录统一到下载文件夹，整合原有 Git 历史，修正旧 README 中的启动入口和结果路径。只调整文档和版本管理，实验参数、断点格式和数据目录均未变。核对历史提交及 Git 对象完整性，未运行训练。

### 2026-12-14 · 实验指标与轨迹（17a0aa5）

加入实际 Episode 计数、同图 Greedy 对照、跨种子统计与每组最终最好和最差两张轨迹图。使用 v4 独立输出目录，不自动续用 v3。新增和修改的 Python 文件通过语法检查，未运行 Windows 训练。

### 2026-12-14 · 恢复四半径（9e3ead9）

将 96 组归入一个入口。训练期间滚动保存断点，完成后默认只保留最终推理权重和结果；可用 --keep-resume 保留完整断点。v3 使用独立目录。语法和入口配置已检查。

### 2026-12-14 · GPU 回放（1b4d27f）

三种 Q 算法改用 GPU 回放和 1024 批量；PPO 保持 2000 步采样和 100 小批量。取消 GPU 监控。该阶段暂时只运行 R=0，使用 v2 目录。已做静态检查，显存和速度未经实测。

### 2026-12-14 · 连续小试（641fd6a）

增加 4 万步连续队列、分轮验证、自动补位和汇总，最初分 24 组和 96 组两个入口。已检查语法和配置。

### 2026-12-14 · 统一观测（489d9f0）

状态由 64 维改为 66 维，按曼哈顿距离稳定排序，加入目标方向。节点块乘以 1/√20。三种 Q 算法采用 8 步持续探索，PPO 保留概率采样。新增 v2 断点，拒绝旧断点。已检查语法。

### 2026-12-14 · 原始项目（6018cf8）

从 Windows 原始压缩包导入源码和 PyCharm 配置。训练结果及虚拟环境未纳入 Git。
