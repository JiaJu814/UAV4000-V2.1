# WJJ 台式机 · Windows PowerShell

使用 64 位 Python 3.11、Git、支持 CUDA 12.8 的 NVIDIA 驱动。在独立目录克隆 main，已有工作区先核对 git remote -v，确认是同一仓库再 git pull --ff-only。不要覆盖旧训练目录。

## 首次配置

在含 pilot40k.py 的项目根目录执行。若已有可用环境可直接进入检查步骤。安装命令参考 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/)。
```powershell
nvidia-smi
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 matplotlib==3.10.3 psutil==7.0.0
.\.venv\Scripts\python.exe -m pip check
```

## 开跑前检查

每条都通过后再运行下一条。GPU 回放测试必须显示 ok，不能是 skipped。冒烟测试在临时目录中执行四算法与 Greedy 的 CPU 短训和恢复检查。GPU 回放测试另做一次 CUDA 更新和断点恢复。两者均不代表 18 进程压力验证。
```powershell
.\.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item())"
.\.venv\Scripts\python.exe -m unittest -v tools.test_continuous_uav92 tools.test_control_uav92
.\.venv\Scripts\python.exe -m unittest -v uav92.tests.test_smoke uav92.tests.test_gpu_replay uav92.tests.test_unified66
```

## 运行 96 组小试

```powershell
.\.venv\Scripts\python.exe -u pilot40k.py --limit 18
```

PyCharm 选择项目 .venv 的解释器，直接 Run pilot40k.py 或选 UAV 16。与命令行二选一。--workers 是 --limit 的别名，允许 1–18。每个训练子进程 OMP 和 MKL 各限制为 1 线程。旧 08、09 调度入口不是本轮小试，勿同时启动。可用内存不足 4 GiB 时暂停补位，不能保证避免显存或内存不足。如遇资源紧张，等原作业退出后改用 --limit 10 重启，已完成组跳过。

暂停派发时在另一个项目根目录 PowerShell 中执行：
```powershell
New-Item -ItemType File -Path .\outputs\pilot40k_all_b1024_gpu_v4\pause.flag
```
已启动的作业会继续完成。删除 pause.flag 后重新运行。每 10000 步保存一次断点。完成后查看 outputs/pilot40k_all_b1024_gpu_v4/核心指标对照.csv，完整结果应有 32 个组合、每组合 3 个种子。说明见 [PILOT40K.md](PILOT40K.md)。
