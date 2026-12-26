# 更新日志 (CHANGELOG)

## 2026-12-26 · Windows 协作接入验收

新增[Windows 接力验收文档](research/integration/windows/README.md)及只读检查工具，核对了九个本机入口和独立 GPU 计算。另一设备的实际消息回执尚缺。未发布设备配置，训练参数、物理模型、目录与断点格式未变。

## 2026-12-24 · R8 旧版回归

- Colab 旧版回归 9 项中 2 项报错。因缺少 `os` 导入，`status()` 调用 `os.getpid()` 时触发 `NameError`，中断状态写入。在 `v21_final/training.py` 顶部补一行 `import os`，未改算法、逻辑或参数。Colab T4 重跑 `python -m unittest -v uav_runtime.test_runtime v21_final.test_batched`：9 项 OK（exit 0，41.1 s）。Windows 尚未重跑。

## 2026-12-24 · V2.2 显式云端入口准备（未升级）

- `v22_fog` 的 `check/train/resume/quick` 增加 `--cloud`，默认关闭。云端仅限 Linux CUDA，检查输出 `profile=cloud`、实际资源和依赖差异，验证 CUDA 张量和 TensorBoard 事件写入。默认检查仍要求 Python 3.11、CUDA 12.8 和锁定版本，默认派发仍要求 win32 和 CUDA 12.8。
- 队列沿用 `--authorized`、`--pilot-passed`、互斥锁、监控和摘要校验。未改物理、奖励、网络、调度、预登记、依赖基线、断点格式或项目版本。详见[云端运行指南](docs/V22_CLOUD_RUN.md)。
- 测试将张量标量取回 CPU，双线性权重比较到小数点后 5 位（Colab float32 实测差 1.22e-6），掩码和重置标记保持精确比较。补 2 项命令与门禁用例，保留 9 个共享配置检查。
- 2026-12-24 Colab T4 工程验收准备实跑：`check --cloud` 通过（Python 3.13.18、torch 2.14.1+cu130、CUDA 13.0、T4、2 vCPU/12 GiB）；`python -m v22_fog tests` 77/77 OK；`p0 --limits 600 800 --maps dev` 8 组均 50/50 成功与全采；`smoke --lanes 1 8 16 --device cuda` 6/6 完成 12,000 步（含 11,008→12,000 恢复）。未执行 03/04/05 作业，未改预登记或依赖锁。

## 2026-12-24 · V2.2 研究实现与第二棒接入（未发布）

- B2-01/02　状态、停止请求和占用标记统一安全读取，PermissionError 共尝试 5 次，间隔 25 ms。无接收 120 步留轨迹，贴同侧边界 5 m 且包围盒对角线 ≤5 m 为停滞，转圈改用对角线 ≤250 m 且航程 ≥max(300 m, 3 倍对角线)。全局步 ≥40000 且预热结束后，至少两路各连续命中两窗才暂停，可跨相邻回合。普通 no_rx 控制台限每 30 秒一次，日志不限频。
- B2-03/04　03 在 12000 步做一次 50 图正常开发验证，保存轨迹和 best，报告分母为 50。smoke 无验证。quick 使用独立断点身份，原 smoke 身份的快速作业不可混用。01–09 省略固定模块名，03–09 由提示框传参，07–09 留空指向 E01，填 `--quick` 指向 03。
- B2-05/06　网页指标从 400 行增至 5000 行，去除固定 256 KiB 截断。报告按作业选择最新已有验证步，回放读取 radius_m、horizon。恢复先校验完成断点与 final，已完成项不新建尝试。09 默认等待从 60 秒增至 180 秒，超时仍保留请求。补充测试，未运行。

- 同步第一棒口径。4000 m 方图、20 点、需求 2–5 s、2.5 s 控制、0.1 s 物理、20 m/s、2 m/s²、600 步。每 100 m 触发 0.5 s 首尾圆交集询问，询问和接收分别 0.5 W。85 维加 2×40×40，动作全阶段世界系。覆盖和发现各封顶 +8，探测半径等于采集半径。无 +Plan。
- R4 三臂为双线性、高斯 σ=200 m、半径掩码。PPO 16×125，γ=0.99、λ=0.95、学习率 0.0003、裁剪 0.2、5 遍、批 100，每作业 8000 更新。仅 PPO 的 log_std 初值 −1.2。SAC 使用 Linear 默认权重和偏置，8 路、预热 10000、批 256、每 2 步更新，16 万步共 75000 轮，未纳入 E01。与早期零权重、−1.2 偏置草案初始分布不同，旧实验结果不可混算。
- 复核第一棒 B 已有修订，Conv1 方差仅以活跃帧计权，shuffle 保留终帧供体。R6 固定当前位置和基地，首站可参与 2-opt。补短程合法冻结包、三类碰撞、活跃路与首站回归。固定梯度测例 RNG，强化跨首次更新切分恢复的损失、随机状态、缓冲和权重比较。
- 新增 queue、monitor、alerts、report、PyCharm 01–09 与环境锁。沿用 README 四个版本，新增 TensorBoard 固定 2.20.0（工程选值，兼容性待验）。每 10000 步和安全停止保存，4/8/16 万步开发验证并保留正常轨迹、置零和 shuffle 诊断。5 秒心跳，告警分级见 [方案](experiments/V2.2/E01_position_channel/plan.md)。V22 队列单进程串行，不接收 V2.1 断点，旧四包无变更。
- 本轮无实际实验、无正式升级或上传。仅 Mac 语法检查范围，执行端待验证。

## 2026-12-22 · V2.1 默认批量训练

- PPO 默认 CUDA 16 路，每路 125 步组成 2000 条，100 条小批、5 遍。SAC 默认 CUDA 8 路，预热 10000 条，每 2 条更新一次，批量 256，容量 100000。160000 步分别为 8000 和 75000 次更新。沿用 F17、F19，未改模型、物理、地图、奖励或能耗参数。
- 共享 [runner](uav_runtime/runner.py)，新增 [训练输出与验证](v21_final/batched.py)、[入口测试](v21_final/test_batched.py)。`--device`、`--envs`、`--from-run` 仅供批量 PPO/SAC，`--serial` 复现旧版。复用原 CPU 验证和配对评估，新增 best、final 及独立续训快照。Mac 仅语法检查，尚未运行新入口。

## 2026-12-22 · V2.1-E01 云端工程验证

新增 [E01 证据与结论](experiments/V2.1/E01_colab_gpu/report.md)。仅同步实验记录，无算法、参数、公式或版本变动。

## 2026-12-22 · Q9-C 工程基准

新增 uav_runtime 入口、物理批次适配、PPO 分路 GAE、SAC 批量回放、断点与边界测试。M3E 40 m，每作业 20,000 步，1/8/16 环境，PPO 2000/100/5、SAC 预热 10,000、间隔 2、批量 256、容量 100,000。旧入口与权重格式不变。新目录独立，尚无速度或学习质量结论。

## 2026-12-22 · 研究讨论可追溯交接

[research/](research/README.md) 新增状态、决策、讨论目录、逐轮问答与追加模板，更新两端 Agent 的读写约定。标出缺少最终答复的轮次、历史指令的边界以及 Q8 与 Q9 的不同确认状态。仅文档变更，未改模型、环境、参数、实验或版本。

## 2026-12-20 · 跨版本强制实验规范

新增[十项规范及自查表](docs/EXPERIMENT_RULES.md)、[实时训练监控验收](docs/TRAINING_MONITOR.md)与[路线索引](docs/ROADMAP.md)。更新 Agent 指令、实验模板、交接和报告标准。旧授权仅适用于原任务。本次只改文档，版本、公式、运行代码、权重、实验数据与断点格式不变。

## 2026-12-20 · V2.1 最终实验归档和复核入口

增加 [006](docs/experiments/006-v21-final/README.md) 和 [v21_final](v21_final/README.md)。基线 e0cffce 保留。增加 8 项输入、目标相对坐标系、稠密训练信号、Q8/Q16 动作表、2-opt 闭环与边界恢复。0–99 训练，3000–3019 开发，4/8/16 万步检查。Q16 M3E 100 m 学习率 1e−4 → 5e−5，另保留开发最优权重。详见 F17。新增输出目录必须为空缺路径；未迁移旧检查点。已检查报告、分组计数、14 条既有轨迹，未重新做完整训练。未启动 V2.2。

## 2026-12-19 · 交互式实验分析报告

将 [离线报告制作与验收](docs/INTERACTIVE_REPORT.md) 纳入 AI 交接和实验模板。仅改文档，无训练变更。

## 2026-12-19 · 项目名称统一为 UAV4000-V2.1

为便于辨认版本，GitHub、Windows 项目目录和 PyCharm 使用同一名称。已核对 Git 历史和 1,017 项实验文件。现有其他设备请先检查工作目录，再用 `git remote set-url origin https://github.com/JiaJu814/UAV4000-V2.1.git` 更新地址。其他设备尚未核验。训练代码、超参数、相对输出路径及权重格式不变，未重新训练。

## 2026-12-18 · 新增 [WJJ 台式机运行指令](docs/V21_WINDOWS_RUN.md)

补充 V2.1 单测、CUDA 冒烟、144 组预实验与数据验收步骤。仅更新文档，训练代码和版本保持不变，Windows 实测待执行。

## 2026-12-18 · 研究文档归档（无版本变更）

新增 [公式推导](docs/FORMULAS.md)、[两批历史实测、连续预案与后续模板](docs/experiments/README.md)，同步 Q4–Q6 及跨设备记录规范。仅复算归档和检查文档，未运行训练，无超参、模型与输出路径变化。

## 2026-12-18 · v2.1 单机二维连续运动与移动采集

原先只要线段碰到通信圆就完成采集，无法检验减速与悬停的价值。当前版本让策略控制目标速度，环境按圆内实际分配的通信时间累计进度。固定 20 节点、4 km × 4 km、全观测。保留 uav92 离散基线和 v2.0-step1-continuous 标签。

- 改动涉及 uav_cont 环境、六种策略的输入与回放、Greedy 制动、评估和 pilot_cont.py。固定加减速 2 m/s²，速度上限 20 m/s，2.5 s 控制周期，物理间隔最多 0.1 s。单链路分时，需求 2–5 s，支持中断续传。接收机增量 0.5 W 为可替换假设。
- 状态 66 → 68 维。旧模型及回放不兼容。输出按地图模式、步数及验证间隔隔离在 `outputs/pilot_cont_v21/<map_mode>/s<steps>_e<eval_every>/`。数据续传只限同一回合，训练中断仍需重跑未完成作业。
- Mac 已对 14 个变更 Python 文件做 py_compile 语法检查。Windows 单测、CUDA 冒烟、正式训练、动力学实测与时间步收敛均待验证。旧版得分不代表本版本效果。

- 地图仍为连续或网格对齐两种，通信半径 10/50/75/100 m，最多 600 步。观测 0:4 不变，4:44 相对坐标，44:64 由掩码改为剩余秒数/5，64:66 单位方向，66:68 速度/20。仅 4:64 缩放一次。回放行宽连续 141、离散 140。
- 修复不存在的 VAL_SEEDS 导入，验证种子为 3000–3019。服务随机流使用 [地图种子, 210]。PPO/A2C 保存高斯原始动作，环境执行时再裁剪以保持概率一致。Greedy 提前减速。未更改 uav92、奖励系数、训练步数或节点数。
- 每张图记录 required_s、remaining_s、elapsed_s、rx_s、hover_s、rx_energy_J、service_fraction。elapsed_s 为控制区间总时间，不含起降。hover_s 与 rx_s 可重叠。service_fraction 按服务秒数加权，collection_pct 按已完整采完的节点数统计。旧 collect_energy_J 在 v2.1 只代表接收增量。
- 新增匀加速、提前匀速、反向、切圆、断点续传、并发互斥、悬停计费与地图需求复现用例，尚未在目标平台运行。

## [v2.0-step1-docs] - 2026-12-18（主线 `main`）
- **跨设备交接规范落地**：
  - 按项目规范将 2026-12-17 / 2026-12-18 的更新思路、方案、关键超参数与验证状态同步写入 `README.md` 顶部；
  - 新增 `HANDOFF.md`（跨设备交接方案书），方便另一台设备的 Antigravity 与 Codex 拉取后第一时间理解改动思路与下一步计划；
  - 更新 `AGENTS.md`，将“每次更新同步留档思路与方案”固化为强制协作规范。

## [v2.0-step1-continuous] - 2026-12-17（主线 `main`）

### 版本保护说明
- 第一周离散网格版本（`uav92/` 与 `pilot40k.py`）保持**完全冻结不变**，并已在 `main` 分支（commit `f2000f5`）打上永久标签 **`v1.0-discrete-2d`**。
- 本次新增平行包 **`uav_cont/`** 与连续调度入口 **`pilot_cont.py`**，实现路线图 **Step 1：单机二维连续化全观测**。

### 核心架构与物理模型改动
1. **连续平面与运动学（`uav_cont/config.py`, `uav_cont/geometry.py`）**
   - 取消 81×81 网格，地图为连续平面 `[0, 4000] × [0, 4000] m`。
   - 动作空间采用二维速度分量 `(vx, vy)`，归一化输入 `(ax, ay) ∈ [-1, 1]^2` 映射至速度圆 `||v|| <= 20.0 m/s`，固定时间步 `DT_S = 2.5 s`（与第一周 `50m / 20m/s` 节奏一致）。
   - 采集判定改为**飞行线段到目标点的最短欧氏距离 <= R**（防止高速跨过小半径目标发生穿模漏采）。
   - 通信半径调整为 **`RADII = (10.0, 50.0, 75.0, 100.0) m`**（连续浮点平面精确 `0 m` 概率为 0，故以 `10 m` 代表近场悬停采集）；基地降落判定圆设为 **`BASE_LAND_RADIUS_M = 20.0 m`**。
2. **旋翼速度-功率曲线校准（`uav_cont/energy.py`）**
   - 引入 Zeng Yong 旋翼推进功率模型 $P(v)$，并用第一周冻结的 `hover_power_w`（$v=0$）与 `cruise_power_20ms_w`（$v=20\text{ m/s}$）对 **DJI M4E / DJI M3E** 精确校准端点。
   - `return_cost` 改为按欧氏距离和最优经济巡航速度估算最低返航能耗 + 降落能耗。
3. **状态表征与奖励对齐（`uav_cont/observation.py`, `uav_cont/reward.py`）**
   - 延续第一周验证成功的 **66 维状态**（欧氏近邻排序 + 末 2 维连续单位方向向量 `(dx/d, dy/d)`），所有算法共用 `StateTrunk` 对节点特征块 `[4:64]` 乘以 **`1 / √20`**。
   - 奖励结构保持 5 项分拆（`collect=+20`, `energy=-0.001*cost`, `wall=-2`, `success=+150`, `failure=-100`），欧氏距离 `shaping` 按 `/ 50.0 m` 缩放对齐量级。

### 算法梯队与关键超参数（`uav_cont/training_config.py`）
所有算法共享：`gamma = 0.99`，隐藏层 `66 → 256 → 256`，种子 `(42, 43, 44)`，默认预实验 `steps = 40,000`、`eval_every = 10,000`（20 张验证图 `3000–3019`）。

| 算法 | 定位 | 学习率 (lr) | 批次 / Rollout | 更新频率 / 目标网络 | 关键专属超参数 |
|---|---|---|---|---|---|
| **SAC** | 主力连续 | Actor/Critic/Alpha 均 `3e-4` | `batch_size = 256` | `train_freq = 2`, 软更新 `tau = 0.005` | 自动温度调节 $\alpha$，`target_entropy = -2.0`，双 Critic |
| **TD3** | 主力连续 | Actor/Critic 均 `3e-4` | `batch_size = 256` | `train_freq = 2`, 软更新 `tau = 0.005` | `expl_noise = 0.1`, `policy_delay = 2`, `policy_noise = 0.2`, `noise_clip = 0.5`，双 Critic |
| **Continuous PPO** | 主力连续 | `3e-4` | `rollout_size = 2000`, `mini_batch = 100`, `update_epochs = 5` | 每 2000 步更新 | `clip_range = 0.2`, `gae_lambda = 0.95`, `ent_coef = 0.01`, `vf_coef = 0.5`, `ppo_grad_norm = 0.5` |
| **DDPG** | 弱连续对照 | Actor/Critic 均 `3e-4` | `batch_size = 256` | `train_freq = 2`, 软更新 `tau = 0.005` | 单 Critic、无延迟更新、无目标平滑，`expl_noise = 0.1` |
| **Continuous A2C** | 弱连续对照 | `3e-4` | `a2c_rollout_size = 200`, 单轮更新 | 每 200 步更新 1 次 | 无 Clip 裁剪，`gae_lambda = 0.95`, `ent_coef = 0.01`, `vf_coef = 0.5` |
| **DiscreteDoubleDQN** | 离散对照 | `1e-4` | `q_batch_size = 1024` | `q_train_freq = 4`, 硬更新 `target_every = 1000` | `discrete_dirs = 8` 方向匀速，$\varepsilon: 1.0 \to 0.05$ (`decay_steps = 200,000`)，`q_persistence = 8` |

> 离线策略算法（SAC / TD3 / DDPG / DiscreteDoubleDQN）共用 GPU/CPU 经验回放：`buffer_size = 100,000`，`warmup = 10,000`，`grad_norm = 10.0`。
> Windows 调度默认并发 `--limit 12`（对齐主分支 `f2000f5` 及 Windows 台式机 PyTorch 2.9.1+cu128 配置）。

---

## [v1.0-discrete-2d] - 2026-12-16（Tag: `v1.0-discrete-2d`）
- 第一周 4000×4000 m 离散网格（81×81，50 m 步长）基准冻结版本。
- 统一 66 维状态（近邻排序 + 方向提示 + 节点块 `1/√20` 缩放）、Q 学习 8 步持续探索与 GPU 回放。
- 40,000 步 96 组预实验完成，四种 RL 算法采集率均达 99.2%–99.7%，全采返航成功率达 59.4%–61.3%，全部超越 Greedy 基线（56.9%）。
