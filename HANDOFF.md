# 跨设备交接方案书（面向 Antigravity & Codex）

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

先看[脱敏验收记录](research/integration/windows/acceptance_report.md)。从项目根目录运行 python -B tools/windows/windows_handoff.py --remote 检查本机与远端。只读检查不启动队列。04 先导仍按冻结记录保持暂停，需补核轨迹。跨机验证待对端上线，禁止上传配对配置和密钥。

## 2026-12-24 · R8 旧回归修复（一行导入）

Colab 发现 `v21_final/training.py` 缺少 `import os`（`status()` 的 `os.getpid()` 触发 NameError；旧 9 项中 2 项 ERROR），Codex 补一行 `import os`。Colab T4 重跑 `python -m unittest -v uav_runtime.test_runtime v21_final.test_batched` 9/9 OK（41.1 s，exit 0），无算法/参数/断点变化，Windows 未重跑。Antigravity 只读审核 PASS；此项不等于完整 R8 验收。另：Colab 已跑 `python -m v22_fog e01_recheck --gae --zip outputs/E01/run01/snapshots.zip` 完成 320 回合（16 成员；GAE 最大实现误差 v21 5.2e-8、v22 7.2e-16，均 <1e-6；截断差见日志），日志在本机执行端，未改仓库数据；`v21_final verify` 因未上传 428 MB 旧档案未在 Colab 完成，留待 Windows 或完整档案环境。

## 2026-12-24 · V2.2 Colab 准备，尚未授权开跑

基线 main `e4bf5db`，本轮云端准备已提交并推送。项目仍为 UAV4000-V2.1，未改预登记、依赖锁、训练参数或断点格式。`v22_fog` 新增显式 `--cloud`，仅 Linux CUDA 可用，默认 Windows 门禁未变。Mac 通过 30 个文件的 `py_compile`；Colab T4 实测 `check --cloud` 通过，修订后 77/77 单测通过（修订前 75 项中 73 过 2 失败），P0 8 组均 50/50 成功与全采，CUDA smoke 6/6 完成 12,000 步并含 11,008→12,000 恢复。未执行 03/04/05 作业；云端日志仅备份在本机执行端，未回传权重或并入仓库，正式训练仍未放行。

按[云端运行指南](docs/V22_CLOUD_RUN.md)移交含隐藏目录的工作树源码。获相应授权后先核对进程、日志、队列、断点和输出位置，再执行 `python -m v22_fog check --cloud`，依次验收单测、P0 和 CUDA smoke。云端和 Windows 各自留存环境及验收证据。研究者确认执行设备、冻结 [plan.md](experiments/V2.2/E01_position_channel/plan.md) 未决判据、完成前置验收并明确授权后，04 只派发 `bilinear-42`。中断从原 `outputs/V22/E01/` 核对断点恢复，`pilot_review` 须审核通过并获扩批授权后才可在 05 加 `--pilot-passed`。

## 2026-12-24 · V2.2 第二棒待 Windows 验收

基线 main `289092f`，新增内容仅本机，正式名仍 UAV4000-V2.1。第一棒 B 的 PASS 只覆盖当时审核范围。第二棒已有串行队列、监控与交付入口，尚无本轮实验结果。先核对 [E01 方案](experiments/V2.2/E01_position_channel/plan.md)、[冻结记录](experiments/V2.2/E01_position_channel/freeze/README.md) 和 [共享入口](README.md)。研究档案增量保持原样。未获提交、推送、执行或升级授权。

**第二棒独立审核为 PASS WITH FIXES。** B2-01 至 B2-06 已修改源码与用例，待独立复核，正式训练仍未放行。Mac 仅做静态核对和语法检查。Windows 另获授权后核对工作树、进程、队列、断点、日志和环境。离线移交 V2.1-E01 快照至 `outputs/E01/run01/snapshots.zip`，SHA-256 为 `88ee8223e1a39337db7af34bc445bd9bac3dea1280bc6d9a201dd834501297d0`。先在 PyCharm 01 检查，再按以下顺序逐项验收并保存控制台输出。命令以项目根目录已选定 .venv 为前提。

~~~powershell
python -m v22_fog check
python -m v21_final verify
python -m unittest -v uav_runtime.test_runtime v21_final.test_batched
python -m v22_fog tests
python -m v22_fog e01_recheck --gae --zip outputs/E01/run01/snapshots.zip
python -m v22_fog p0 --limits 600 800 --maps dev
python -m v22_fog smoke --lanes 1 8 16 --device cuda --out outputs/V22/smoke_gate
~~~

仅 `--gae` 不复评快照。R8 要检查 8 个旧作业 × 两时点 × 20 图共 320 回合，GAE 实现误差小于 10⁻⁶。P0 为四机型半径组合各两个时域。smoke 的 11008→12000 恢复、更新数、显存或 CUDA 检查有异常即停，禁止静默降级或重跑覆盖。

Windows 授权后按 [README](README.md) 演练 03。01–09 不固定项目模块名，先检查解释器和宏展开。03 填 `--authorized`，08 和 09 填 `--quick`，在 12000 步前请求停止。09 默认等待 180 秒，超时保留请求，核对 PID、锁和状态再操作。05 填 `--authorized --quick` 接续同一作业。旧 smoke 身份的 quick 不兼容。07–09 留空均操作 E01。

03 到 12000 步后核对一次 50 图带轨迹开发验证，检查 Run、网页、TensorBoard 的 win/full、步数和 `quick-42` 的 best.pt、dev.json、latest.json。07 填 `--quick`，断网检查默认 12000 步、半径和剩余步数。可另用 `python -m v22_fog quick --authorized --stage dev --folder outputs/V22/quick/checkpoints/quick-42` 复查 best。记录关闭页面、AI、IDE 后行为和重连结果。

另验 Windows 短暂读冲突、完成断点已写但状态滞后时原 attempt 曲线保留、网页最近 5000 行及 [F19.2](docs/FORMULAS.md) 的告警分级。03 全程低于 40000 步，只能观察运动留警，预热后多路暂停另用合成用例验收。正式先导前补齐冻结记录及未决门槛并另获授权。04 完成先导后，开发复查可用 `python -m v22_fog validate outputs/V22/E01/checkpoints/bilinear-42 --actor final.pt`。经研究者审核先导后才可从 05 扩批，禁用 06 反馈。

恢复沿用输出根和身份。队列锁由系统释放，PID 文件仅供核对。断流先确认进程和上次有效断点。无有效断点时保留失败现场，禁止自行从头替代。开发评估明细位于各作业 logs 子目录的 dev.json，断点轮换位于 checkpoints 子目录。仅基础报告已编码，静态用例未执行，Windows 交互、吞吐、恢复一致性、独测与报告验收均未验证。后续提交按 A3 分开核对归档与代码，另等授权。

## 2026-12-22 · V2.1 默认批量训练

[正式入口](v21_final/README.md)中 PPO、SAC 默认走 uav_runtime，保留其他算法和显式串行复现。E01 的断点不可迁移。验证先于该步的训练断点提交，暂停后须用相同参数和新的输出目录读取 `--from-run`。旧目录只读，恢复继承已提交的验证曲线、权重与轨迹。监控与资源日志按尝试分目录保存。

本轮仅作代码替换，未运行实验。目标机获准后先执行 `python -m unittest -v uav_runtime.test_runtime v21_final.test_batched`。下一步核验单作业 CUDA、固定开发图、暂停与连续运行一致性，确认 `pair` 能加载数字权重及 best、final。按[规范](docs/EXPERIMENT_RULES.md)另行登记。PyCharm 队列、实时网页、TensorBoard 和告警仍未通过正式验收，不自动开跑。

## 2026-12-22 · V2.1-E01 云端工程验证

先核对 [E01 结果](experiments/V2.1/E01_colab_gpu/report.md)、[配置](experiments/V2.1/E01_colab_gpu/config.yaml) 与[本轮接力](research/dialogues/20261222-1728-Mac-Codex-E01.md)。8 组测速完成，2 组恢复终点一致，合计 20 万步。 源提交 21f2759，云端只读源码包，没有本地训练。原始日志和快照留在执行端 outputs/E01/run01。查看汇总用 `git show HEAD:experiments/V2.1/E01_colab_gpu/report.md`，无需启动任务。不得沿用本轮授权。

## 2026-12-22 · Q9-C 已确认，覆盖下方旧状态

先读[本轮原话](research/dialogues/20261222-1710-Mac-Codex-Q9.md)与[架构说明](uav_runtime/README.md)。当前仅搭建 V2.1 CPU/CUDA 单作业测速和恢复入口。下一步准备目标机验证，先看 `python -m uav_runtime plan --algo PPO --device cpu --envs 1` 的预算，再按实验规范登记。尚未执行测试、训练或同步到云端。新恢复目录只接受同配置，勿加载旧权重。尚无正式队列、监控验收或迷雾入口。

## 2026-12-22 · 新会话先恢复论证

先读 [AGENTS](AGENTS.md) 和 [档案入口](research/README.md)。按[状态](research/STATE.md) → [取舍与反例](research/DECISIONS.md) → [原话目录](research/INDEX.md)接续。最新两轮为 [Q7 到 Q8](research/dialogues/R101.md) 与 [Q8 到 Q9](research/dialogues/R102.md)。研究者选 Q8-C，首轮各自独立的 CNN 与 MLP，共享 CNN 留 D09。Q9 的 GPU 改造顺序未确认。V2.1 最新归档 006，下一步只讨论，无训练授权。

## 2026-12-21 · 讨论交接

请先看[研究点子与评审题](docs/RESEARCH_IDEAS.md)，按条目编号反馈。当前仍为 V2.1，最新实验为 006。V2.2 拟按航程主动询问，节点应答带坐标。通信先用同半径 600/600 m 和 800/800 m。V2.2.1 留给策略决定询问时机，V2.3 再研究无坐标应答。旧版地面信标、直接双机和先做复杂信道的安排不再适用。仅讨论，无新运行指令。

## 2026-12-20 · 接手先看

按 [AGENTS](AGENTS.md) 和[十项强制规范](docs/EXPERIMENT_RULES.md)接手。下文历史任务书与命令不自动执行。最近结果仍为 006，保留原归档。新版本方案待讨论，不启动训练。此次仅更新文档，九个 PyCharm 入口、[实时监控](docs/TRAINING_MONITOR.md)及断点恢复须在后续对应版本逐项实施和实测。

## 2026-12-20 · V2.1 完成归档

先读 [006 最终档案](docs/experiments/006-v21-final/README.md)、[F17](docs/FORMULAS.md) 与 [新入口](v21_final/README.md)。在根目录运行 `python -m v21_final verify`。原 144 组、216 组及最终配对已完成，禁止据旧“待运行”记录重复启动。历史原始数据和模型仅存台式机。最终代码的特征维度、训练奖励及动作语义与 005 不兼容。未增加多链路或迷雾机制。当前只讨论 V2.2 单机主动询问 B，探索前须隔离未知位置、已知目标排序、奖励和访问路线，不能直接套用可读取全图的规划器。

## 2026-12-19 · 实验分析交付

完成分析后请按 [报告规范](docs/INTERACTIVE_REPORT.md) 生成可筛选的离线 HTML、轨迹图和复核包，并在回复中给出可直接打开的链接。保留实验编号与来源版本。

## 2026-12-19 · 项目名称统一为 UAV4000-V2.1

为便于辨认版本，GitHub、Windows 项目目录和 PyCharm 使用同一名称。已核对 Git 历史和 1,017 项实验文件。现有其他设备请先检查工作目录，再用 `git remote set-url origin https://github.com/JiaJu814/UAV4000-V2.1.git` 更新地址。其他设备尚未核验。训练代码、超参数、相对输出路径及权重格式不变，未重新训练。

## 2026-12-19 · Windows 预实验已验收（V2.1）

V2.1 预实验 144/144 完成，失败 0。末轮在 8 个条件等权下，PPO 采集率 88.49%、任务成功率 67.29%，Greedy 分别为 100%、73.75%。10 m 下六种学习策略均未全采，PPO 采集率 54.17%，Greedy 全采率 100%、成功率 45%。固定 20 张验证图，未做独立测试。 [004 单作业](docs/experiments/004-v21-cuda-smoke.md) · [结果摘要](docs/experiments/README.md) · [005 完整档案](docs/experiments/005-v21-144-pilot.md)。仅补录实验结果，训练参数、版本、路径与断点兼容性不变。下文待验证事项以本条为准，请勿重复启动。

在 WJJ 台式机接到 V2.1 预实验执行任务时，按 [Windows 运行指令](docs/V21_WINDOWS_RUN.md) 操作。先检查已有进程和输出，避免重复启动。

## 2026-12-18 · 接手时先读（V2.1，无版本变更）

1. [公式 F01–F16](docs/FORMULAS.md) 区分当前代码和候选模型。Q4 有限并行、共享总带宽、短任务接入，保留单链路。Q5 先数学调度再 RL。Q6 先恒定速率 A，再距离相关 B。尚未实现这些扩展。
2. [001 与 002](docs/experiments/README.md) 有按条件、种子和地图的真实数据。[003](docs/experiments/003-v21-plan.md) 只有预案。先核对当前提交、配置和已有输出。实际运行用 [模板](docs/experiments/TEMPLATE.md) 另建下一空号，填入本次实测并更新索引。禁止沿用旧数据填充连续版。
3. 实测后仍需用户明确通知才升级。公式更新时保留历史编号和适用版本。本次仅文档与数据追溯，不修改代码、输出目录或训练参数。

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

## Windows 验收顺序

在现有项目根目录使用配置好的 PyCharm PowerShell 终端，先拉取主线并运行测试。测试通过后再做单作业 CUDA 冒烟。正式队列需要另行启动。

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m unittest -v uav_cont.tests.test_continuous
.\.venv\Scripts\python.exe -u pilot_cont.py --worker M4E 10 PPO 42 --device cuda --steps 2000 --eval-every 2000
```

检查 s2000_e2000 下的 eval_2000.json。逐图核对 sum(required_s − remaining_s) ≈ rx_s ≤ elapsed_s，rx_energy_J ≈ 0.5 × rx_s。确认六种算法都能完成更新，再运行正式队列。后续用同一路径比较 0.1 s 与 0.05 s 物理网格的接触时长和能耗误差，尤其检查擦边与反向。

```powershell
.\.venv\Scripts\python.exe -u pilot_cont.py --limit 12
```

默认 2 机型 × 4 半径 × 6 算法 × 3 种子，共 144 组，每组 40,000 步，每 10,000 步验证一次。另有 8 组 Greedy。正式结果位于 outputs/pilot_cont_v21/continuous/s40000_e10000/。同目录有 done.json 会跳过。若更改其他实验常量，先分离输出目录。

---
## 以下为 V2.0 历史交接记录，已由上文替代

> **最后更新**：2026-12-18  
> **当前主线**：`main`（当前版本 `v2.0-step1-continuous`；第一版离散基准永久保留在标签 `v1.0-discrete-2d` 与 `uav92/` 目录中）  
> **目的**：供 Windows 训练机 / Mac 开发机上的 Antigravity 与 Codex 在 `git pull` 后第一时间读懂项目思路、当前改动与下一步计划。

---

## 一、总体演进路线（三步走，先做好二维再转三维）

1. **第一周（已完成，冻结在 `main` / `v1.0-discrete-2d`）**：
   - 4000×4000 m 离散网格（81×81，50 m 步长），20 目标点，4 动作，DJI M4E / M3E。
   - 关键突破：将 64D 无序状态升级为 **66D（近邻排序 + 显式目标方向 + 节点块 `[4:64]` 乘 `1/√20` 缩放）**，Q 学习加 8 步持续探索。40k 预实验 4 种算法采集率均达 99.2%–99.7%、全采返航率 59.4%–61.3%，全部超越 Greedy（56.9%）。
2. **Step 1（当前主线 `main`，代码已搭好，待 Windows 验证与跑实验）**：
   - **单机二维连续化全观测**（平行包 `uav_cont/`，1:1 镜像 `uav92/` 结构，不动第一版任何代码）。
   - 先用 **二维速度分量 `(vx, vy)`** 动作空间，跑通后后续再扩展极坐标 `(θ, v)`。
3. **Step 2（下一阶段，待 Step 1 跑通后启动）**：
   - **引入第二架无人机 + 战争迷雾（500–800 m 无线信标感知半径，远大于采集半径）**。
   - 先做同构双机（2×M4E / 2×M3E）、分层飞行免碰撞、地面站实时全局共享迷雾；后续扩展同高度防碰撞、异构双机（M4E + M3E）。
   - *备选创新点（暂存）*：双机**局部机间通信共享**（仅在机间通信半径内同步迷雾地图）。
4. **Step 3（远期）**：
   - **部分目标随机移动**（动态目标 + 信息新鲜度 AoI），全部二维成熟后再向三维扩展。

---

## 二、本次 Step 1 更新思路与设计方案

1. **为什么新建 `uav_cont/` 而不是直接改 `uav92/`？**
   - 保护第一周实验 100% 可复现；`uav_cont/` 直接复用 `uav92.config.get_spec` 中的冻结 M4E/M3E 物理参数和 `uav92.agents.networks.StateTrunk`。
2. **核心物理与几何改动**：
   - **连续运动**：`(vx, vy)` 映射到速度圆 `||v|| <= 20 m/s`，`DT_S = 2.5 s`（对齐第一周 50 m / 20 m/s）。
   - **防高速穿模**：`uav_cont/geometry.py` 使用**飞行线段到目标点的最短欧氏距离 <= R**判定采集。
   - **半径与基地**：连续浮点平面精确 `0 m` 概率为 0，故 `RADII = (10, 50, 75, 100) m`，基地降落圆 `BASE_LAND_RADIUS_M = 20 m`。
   - **旋翼能耗曲线**：`uav_cont/energy.py` 引入 Zeng Yong 旋翼推进功率模型 $P(v)$，并用 M4E/M3E 冻结的 `hover_power_w` ($v=0$) 与 `cruise_power_20ms_w` ($v=20$) 校准端点，保证跨周数据可比。
   - **66D 状态与奖励量级**：延续 66D 布局 + `1/√20` 节点块缩放，末 2 维升级为连续单位方向向量 `(dx/d, dy/d)`；欧氏距离 shaping 按 `/ 50.0 m` 缩放保持奖励量级一致。
3. **对比算法梯队（共 6 个 RL + 1 个连续 Greedy）**：
   - **主力连续**：`SAC`（自动温度 + 双 Q）、`TD3`（双 Q + 延迟更新 + 目标平滑）、`ContinuousPPO`（高斯策略 + Clip）。
   - **弱连续对照**（凸显主力优势）：`DDPG`（单 Q 原版，对比 TD3/SAC）、`ContinuousA2C`（无 Clip 单轮更新，对比 PPO）。
   - **离散对照**（凸显连续化收益）：`DiscreteDoubleDQN`（8 方向匀速动作包装器 + 8 步持续探索）。
   - 全部超参数详见 `uav_cont/training_config.py` 与 `CHANGELOG.md`。

---

## 三、另一台设备（Windows CUDA 12.8）立即执行的验收步骤

```powershell
git checkout main
git pull --ff-only

# 1. 运行 Step 1 单元测试（验证 P(v) 校准、线段-圆防穿模、6 个算法前向与梯度更新）
.\.venv\Scripts\python.exe -m unittest -v uav_cont.tests.test_continuous

# 2. 启动 Step 1 预实验（默认 12 进程，40,000 步，输出至 outputs/pilot_cont_v1/）
.\.venv\Scripts\python.exe -u pilot_cont.py --limit 12
```

> **给 Windows 端 Codex / Antigravity 的提示**：
> - 若发现 `pilot_cont.py` 需要补充与 `pilot40k.py` 一致的 `comparison.csv` / `epochs.csv` / 轨迹图自动汇总，或需要断点续训 `latest.pt` 与可用内存 < 4 GiB 保护，可直接基于 `pilot_cont.py` 扩展，并在提交时按 `AGENTS.md` 同步更新 `README.md`、`CHANGELOG.md` 和本文件 `HANDOFF.md`。
