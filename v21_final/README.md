# V2.1 最终运行入口

[实验档案](../docs/experiments/006-v21-final/README.md) · [建模口径 F17](../docs/FORMULAS.md)

本目录按 e0cffce 的仿真环境整理 76 维训练、权重选择和配对评估。原 `pilot_cont.py` 继续对应历史 68 维实验。每项命令单独开一个进程，避免两种输入宽度和新增半径在进程内互相影响。输出路径必须是尚不存在的目录。不要在现有实验目录重跑。以下从仓库根目录执行。

## 只核对归档

```powershell
python -m v21_final verify
```

Python 3.11 标准库即可。核对文件哈希、98 个条件、地图与种子、逐回合和汇总。查看交互页不依赖模型。

## 可选的单作业复现

需要原 [Windows 环境](../docs/V21_WINDOWS_RUN.md) 中的 Python 3.11、NumPy、PyTorch、Gymnasium 等依赖。实验时使用 PyTorch 2.9.1+cu128、NumPy 2.2.6，CPU 线程上限为 1。以下第一条命令会训练新权重，第二条会做配对推理。

```powershell
python -m v21_final train --algo SAC --drone M3E --radius 10 --seed 42 --out outputs/repro_sac
python -m v21_final pair --algo SAC --drone M3E --radius 10 --seed 42 --weights outputs/repro_sac/160000.pt --out outputs/repro_pair
```

- 策略为 PPO、SAC、TD3、DDPG、A2C、Q8、Q16。M3E 或 M4E，半径 10、20、30、40、50、75、100 m，种子 42、43、44。各自独立训练 16 万步，4/8/16 万步保存并评估开发图。Q8、Q16 的 50/75/100 m 组要求 CUDA 训练，其余 CPU。评估均使用 CPU。硬件及依赖变化可能导致学习结果差异。
- Q16 的 M3E 100 m 条件沿用学习率 0.00005，加 `--original-lr` 可复现原 0.0001 对照。训练完成后保留末轮，并将开发集选优版本另存为 `selected/best.pt`，旁边的 selection.json 记录选优依据。仅后者用于独立部署复核。保存文件仅用于推理，不含优化器或回放池恢复状态。
- 配对默认在 16000–16099 飞行。可用 `--first` 和 `--count` 指定仅供复核的范围。这些地图都已使用，今后调参不得将它们当作新测试集。输出为原控制与 +Plan 两份 rows.json 和逐图 NPZ。每回合核对接收与能量守恒。
- 这台台式机可将 `--weights 路径` 改为 `--lab 原实验室根目录`，依据 [权重清单](../docs/experiments/006-v21-final/weights.csv) 校验并加载已保存的主实验模型。GitHub 不含权重、原始数据或机器专用环境。切勿从不可信来源加载检查点。
- 归档时实际用七种策略各一组同图重放，两种控制共 14 条轨迹与研究目录逐数组一致。完整的 16 万步训练由原实验脚本完成，打包后未再跑整批训练。
