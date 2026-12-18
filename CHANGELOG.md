# 更新日志 (CHANGELOG)

## [v2.0-step1-docs] - 2026-12-18（分支：`step1-continuous`）
- **跨设备交接规范落地**：
  - 按项目规范将 2026-12-17 / 2026-12-18 的更新思路、方案、关键超参数与验证状态同步写入 `README.md` 顶部；
  - 新增 `HANDOFF.md`（跨设备交接方案书），方便另一台设备的 Antigravity 与 Codex 拉取后第一时间理解改动思路与下一步计划；
  - 更新 `AGENTS.md`，将“每次更新同步留档思路与方案”固化为强制协作规范。

## [v2.0-step1-continuous] - 2026-12-17（分支：`step1-continuous`）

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
