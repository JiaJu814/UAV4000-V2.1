# 跨设备交接方案书（面向 Antigravity & Codex）

> **最后更新**：2026-12-18  
> **当前活动分支**：`step1-continuous`（第一版离散基准冻结在 `main` 分支及标签 `v1.0-discrete-2d`）  
> **目的**：供 Windows 训练机 / Mac 开发机上的 Antigravity 与 Codex 在 `git pull` 后第一时间读懂项目思路、当前改动与下一步计划。

---

## 一、总体演进路线（三步走，先做好二维再转三维）

1. **第一周（已完成，冻结在 `main` / `v1.0-discrete-2d`）**：
   - 4000×4000 m 离散网格（81×81，50 m 步长），20 目标点，4 动作，DJI M4E / M3E。
   - 关键突破：将 64D 无序状态升级为 **66D（近邻排序 + 显式目标方向 + 节点块 `[4:64]` 乘 `1/√20` 缩放）**，Q 学习加 8 步持续探索。40k 预实验 4 种算法采集率均达 99.2%–99.7%、全采返航率 59.4%–61.3%，全部超越 Greedy（56.9%）。
2. **Step 1（当前分支 `step1-continuous`，代码已搭好，待 Windows 验证与跑实验）**：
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
git fetch origin
git checkout step1-continuous
git pull --ff-only

# 1. 运行 Step 1 单元测试（验证 P(v) 校准、线段-圆防穿模、6 个算法前向与梯度更新）
.\.venv\Scripts\python.exe -m unittest -v uav_cont.tests.test_continuous

# 2. 启动 Step 1 预实验（默认 12 进程，40,000 步，输出至 outputs/pilot_cont_v1/）
.\.venv\Scripts\python.exe -u pilot_cont.py --limit 12
```

> **给 Windows 端 Codex / Antigravity 的提示**：
> - 若发现 `pilot_cont.py` 需要补充与 `pilot40k.py` 一致的 `comparison.csv` / `epochs.csv` / 轨迹图自动汇总，或需要断点续训 `latest.pt` 与可用内存 < 4 GiB 保护，可直接基于 `pilot_cont.py` 扩展，并在提交时按 `AGENTS.md` 同步更新 `README.md`、`CHANGELOG.md` 和本文件 `HANDOFF.md`。
