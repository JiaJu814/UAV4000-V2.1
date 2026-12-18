# UAV4000 · Windows 部署与运行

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

## 内存与暂停恢复

Windows 归档记录中，RTX 5060 Ti 16 GB、系统内存 32 GB 的台式机在 16 个任务时可用内存不足 1 GiB，随后采用 12 并发完成剩余任务。每个进程的 OMP 和 MKL 各用一个线程。可用系统内存低于 4 GiB 时队列暂缓补位，仍需按机器资源调整并发。

在另一个 PowerShell 窗口进入项目根目录，执行以下命令暂停派发。已启动的作业会继续完成。

```powershell
New-Item -ItemType File -Path .\outputs\pilot40k_all_b1024_gpu_v4\pause.flag
```

要继续训练，先确认原队列已退出，再执行以下两行。

```powershell
Remove-Item -LiteralPath .\outputs\pilot40k_all_b1024_gpu_v4\pause.flag
.\.venv\Scripts\python.exe -u pilot40k.py
```

每 10,000 步保存一次滚动断点。中断后未完成的任务从 `latest.pt` 恢复，首次保存前中断的任务从零开始。默认完成后删除滚动断点，`final.pt` 仅用于推理。若需保留完整续训状态，请从首次启动到每次重启都加上 `--keep-resume`。训练期间关闭 Excel 中打开的汇总表。
