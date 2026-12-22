# V2.1 全观测批量训练与单作业测速

[共享训练循环](runner.py) 同时服务 [V2.1 训练入口](../v21_final/README.md) 与下述工程测速。训练和测速使用独立任务标识与预算，不能互相续训。下文仅描述测速协议。

仅供目标机验证。基于 77d8215 的 76 维 FrameDense、M3E、40 m、默认种子 42。保持原地图、动力学、奖励、成功判据和 PPO/SAC 更新函数。旧入口仍可独立复现。没有 V2.2 迷雾、CNN、正式训练队列、远程控制或自动云同步。

## 边界与调用顺序

1. [测速入口](__main__.py)管理测速配置，[共享循环](runner.py)管理设备、预算、计时和独立输出目录。每个作业单独启动一个 Python 进程，避免旧版 68/76 维全局配置冲突。默认不并发跑多个模型。
2. [FlightBatch](batch.py)在一个进程中按路推进 CPU 物理环境。GPU 批量处理同一个模型的多个观测。只传回一批动作，CPU 物理仍串行。每路独立重置，先保存终止观测再重置。离散事件和能量结算复用旧实现。
3. [采样与更新](learners.py)复用旧网络。PPO 的策略、采样动作、对数概率和价值计算使用指定设备。按轨迹在 CPU 分路估计优势，统一标准化并更新。SAC 在指定设备保存批量经验，沿用原 NumPy 无放回索引和更新函数。现阶段仍有模型损失取值引起的同步。优化前先测它占用多少时间。
4. [快照](checkpoint.py)按批次边界保存模型、优化器、SAC 目标网络和温度、回放或未完成轨迹、各环境及使用中的随机数流。快照专用于新入口，不能替换旧模型或正式实验的最优、最终权重。

## 下一次获准验证时

先按[实验规则](../docs/EXPERIMENT_RULES.md)独立编号、登记预算、锁定环境。每条命令在项目根目录以单独进程运行。优先用 Windows PyCharm 的现有 Python 3.11、NumPy 2.2.6、PyTorch 2.9.1+cu128 环境核验。安装了 psutil 时记录进程内存，缺失则写 null。下列命令是后续验证示例，不提供运行授权。

```text
python -m uav_runtime plan --algo PPO --device cpu --envs 1
python -m unittest -v uav_runtime.test_runtime
python -m uav_runtime bench --algo PPO --device cpu --envs 1 --out outputs/q9/ppo-cpu-1
python -m uav_runtime bench --algo PPO --device cuda --envs 1 --out outputs/q9/ppo-gpu-1
python -m uav_runtime bench --algo SAC --device cuda --envs 8 --out outputs/q9/sac-gpu-8
```

plan 仅输出参数，不分配模型或创建实验目录。bench 每次只跑一个 20,000 步工程作业，必须明确设备和新目录，CUDA 不可用时报错。先在 CPU 执行单元测试，核对相同权重、固定随机输入的动作和损失。测速先比较同算法 CPU 1 路与 CUDA 1 路，再比较 CUDA 1、8、16 路。不要把这两套算法的速度相加。后续接入 PyCharm 九项入口、告警、实时网页与 TensorBoard 并验收后，才能考虑正式批次。

## 统计与恢复

- manifest.json 保存配置、版本、实际设备和起始步。metrics.jsonl 每 2,000 步或暂停时输出一步记录。仅比较未中断且 timed 为真的四个窗口，报告中位数与波动。另报含断点的运行时间。训练回合计数仅用于诊断，不能替代独立地图验证。
- GPU 在计时窗口边界同步，显存为进程内 PyTorch 已分配和保留字节峰值。RSS 每 400 步及写盘后采样，可能漏掉短峰值。Windows 另记录系统提供的进程峰值工作集。整机与其他进程资源另测。CPU 时间与墙钟时间分别记录，不能仅用显存占比判断加速。
- 每 10,000 步及安全暂停时流式写临时文件，先保留 previous.pt 再替换 resume.pt。恢复优先读 resume.pt，缺失时读 previous.pt。只加载本人可信快照。同版本、同设备类型和相同配置下才比较连续性，不承诺跨 GPU 位级复现。若发生断连，只能恢复已持久保存的进度。
- 在输出目录创建 pause.flag，最多等到下个 400 步检查点。确认日志为 paused 且原进程已退出，恢复时新建目录，保留原件。示例针对上面尚未完成的 SAC 作业。

```text
python -m uav_runtime bench --algo SAC --device cuda --envs 8 --from-run outputs/q9/sac-gpu-8 --out outputs/q9/sac-gpu-8-r1
```

在 PPO 中途及 SAC 预热后各试一次安全停止。对照连续运行的下一批数据、计数、环境状态、损失与权重。正式推广前再补进程故障、断点损坏、资源报警、独立评测和持续吞吐验证。测速入口不具备多机抢占锁，不能同时恢复同一任务。

## 云端候选

[Google AI Pro 权益](https://support.google.com/googleone/answer/14534406?hl=en-001)与[Colab 限制](https://research.google.com/colaboratory/faq.html)按实际账号复核。云端仅作为后续验证候选。先核对提交、环境和实际 GPU，再在单独进程调用同一入口。使用独立的任务标识和输出目录。云端本地磁盘可被回收，后续应将已关闭且已校验的快照复制到获准的持久存储并读回复核，勿依赖挂载盘的文件替换语义。没有自动上传。先按每万有效步的时间和实际消耗单位评估成本。
