# UAV4000 · 无人机数据采集实验

## 最新更新记录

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

当前维护目录为本机的 `~/Downloads/uav_dqn`。Git 主线为 `main`（当前版本 `v2.0-step1-continuous`，第一周离散基准完整保留在标签 `v1.0-discrete-2d` 及 `uav92/` 目录中）。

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
git clone https://github.com/JiaJu814/uav_dqn.git
cd uav_dqn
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
