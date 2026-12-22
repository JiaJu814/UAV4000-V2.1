# V2.1 最终运行入口

[实验档案](../docs/experiments/006-v21-final/README.md) · [建模口径 F17](../docs/FORMULAS.md)

本目录按 e0cffce 的仿真环境整理 76 维训练、权重选择和配对评估。原 `pilot_cont.py` 继续对应历史 68 维实验。每项命令单独开一个进程，避免两种输入宽度和新增半径在进程内互相影响。输出路径必须是尚不存在的目录。不要在现有实验目录重跑。以下从仓库根目录执行。

## 只核对归档

```powershell
python -m v21_final verify
```

Python 3.11 标准库即可。核对文件哈希、98 个条件、地图与种子、逐回合和汇总。查看交互页不依赖模型。

## PPO 与 SAC 的默认单作业训练

原命令直接进入 [共享循环](../uav_runtime/runner.py)。不同机型、半径、种子仍各自独立。只替换已做过 E01 工程验证的两个算法。各运行一个进程和一个共享模型，CPU 按路处理飞行动力学，GPU 批量推理、更新。SAC 回放驻留所选设备。CUDA 不可用时明确报错。

|策略|默认设备与环境数|每次采样后的更新|160000 步累计|
|---|---|---|---:|
|PPO|CUDA × 16|每路 125 步，每 2000 条做 100 次小批更新|8000|
|SAC|CUDA × 8|前 10000 条预热，此后每 8 条做 4 次更新|75000|

- `--device cpu` 或 `--device cuda` 只改设备。`--envs 1`、`8`、`16` 只改路数。复核同一训练循环的 CPU 单路时加 `--device cpu --envs 1`。历史 CPU 串行复现用 `--serial`，不能混用上述参数或续训。新默认依据 T4 单次测速，学习质量与 Windows 性能未验收。
- 与 2 万步测速入口的快照严格隔离。每 10000 步和暂停时保存 `resume.pt`，上一份为 `previous.pt`。在本次输出目录创建空文件 `pause.flag`，训练每 400 步检查，在验证期间等本轮验证结束。确认暂停及进程退出后，将相同命令的 `--out` 改为新目录并加 `--from-run 原目录`。恢复只读原目录，复制已提交的开发图结果、相应权重与损失历史。每次尝试独立记录 `manifest.json`、`metrics.jsonl` 和 `state.json`。不得并发恢复同一作业。
- 4、8、16 万步保存数字命名的权重，在 CPU 上用 3000–3019 固定开发图无探索评估。分别报告平均采集率、全采次数与全采且安全返航次数，保存逐图 NPZ、rows.json、validation.json。按成功数、全采数、较晚步数依次比较，记录 `best.pt` 与 `selection.json`，末轮另存 `final.pt`。数字权重、best 和 final 可用于 `pair`，不得当成续训快照。结果与历史表对照应使用相同步数，勿用开发选优替换历史末轮。
- 单作业示例仅供获准验证后使用。正式队列按 [开发规范](../docs/EXPERIMENT_RULES.md) 另行验收。

## 训练与配对示例

需要原 [Windows 环境](../docs/V21_WINDOWS_RUN.md) 中的 Python 3.11、NumPy、PyTorch、Gymnasium 等依赖。实验时使用 PyTorch 2.9.1+cu128、NumPy 2.2.6，CPU 线程上限为 1。以下第一条命令会训练新权重，第二条会做配对推理。

```powershell
python -m v21_final train --algo SAC --drone M3E --radius 10 --seed 42 --out outputs/repro_sac
python -m v21_final pair --algo SAC --drone M3E --radius 10 --seed 42 --weights outputs/repro_sac/160000.pt --out outputs/repro_pair
```

- 策略为 PPO、SAC、TD3、DDPG、A2C、Q8、Q16。M3E 或 M4E，半径 10、20、30、40、50、75、100 m，种子 42、43、44。各自独立训练 16 万步，4/8/16 万步保存并评估开发图。Q8、Q16 的 50/75/100 m 组要求 CUDA 训练，PPO、SAC 见上表，其余使用 CPU。评估均使用 CPU。硬件及依赖变化可能导致学习结果差异。
- Q16 的 M3E 100 m 条件沿用学习率 0.00005，加 `--original-lr` 可复现原 0.0001 对照。训练完成后保留末轮，并将开发集选优版本另存为 `selected/best.pt`，旁边的 selection.json 记录选优依据。仅后者用于独立部署复核。Q16 保存文件仅用于推理，不含优化器或回放池恢复状态。
- 配对默认在 16000–16099 飞行。可用 `--first` 和 `--count` 指定仅供复核的范围。这些地图都已使用，今后调参不得将它们当作新测试集。输出为原控制与 +Plan 两份 rows.json 和逐图 NPZ。每回合核对接收与能量守恒。
- 这台台式机可将 `--weights 路径` 改为 `--lab 原实验室根目录`，依据 [权重清单](../docs/experiments/006-v21-final/weights.csv) 校验并加载已保存的主实验模型。GitHub 不含权重、原始数据或机器专用环境。切勿从不可信来源加载检查点。
- 归档时实际用七种策略各一组同图重放，两种控制共 14 条轨迹与研究目录逐数组一致。完整的 16 万步训练由原实验脚本完成，打包后未再跑整批训练。
