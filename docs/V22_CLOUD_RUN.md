# V2.2 在 Google Colab 上的运行准备

**2026-12-24，尚未放行训练。** 项目版本仍为 UAV4000-V2.1。本轮只准备入口，未改 [E01 方案](../experiments/V2.2/E01_position_channel/plan.md)、配置或[冻结记录](../experiments/V2.2/E01_position_channel/freeze/README.md)。当前草案以 Windows 为执行端，云端正式运行前须由研究者明确确认执行设备、冻结判据并授权。命令行标志不会替研究者完成审核。

## 已知环境与差异

以下为 2026-12-24 在 Colab T4 运行时实测记录（同轮完成 `check --cloud`、77 项单测、P0 与 smoke 的工程验收）。每次重新申请运行时仍须重新检查。

|项目|Colab 实测|Windows 基线|
|---|---|---|
|平台与 GPU|Linux，NVIDIA T4|Windows，CUDA GPU|
|Python|3.13.18|3.11|
|torch / CUDA|2.14.1+cu130 / 13.0|2.9.1+cu128 / 12.8|
|numpy|2.4.6|2.2.6|
|matplotlib|3.10.0|3.10.3|
|psutil|5.9.5|7.0.0|
|tensorboard|2.22.0|2.20.0|
|CPU / RAM / 磁盘|2 vCPU / 12 GiB / 236 GiB|执行时另记|

改动前云端单测 75 项，73 通过、2 失败。`test_inputs` 在 GPU 上直接比较张量和数字，`test_shell` 收到的源码包缺少隐藏目录 `.run/` 下的 9 个 V22 配置。修订已调整 GPU 标量断言容差（`places=5`；实测 float32 差 1.22e-6）、取回 CPU 比较并补两个入口测试，保留 9 个配置完整性检查（源码包补入 `.run/` 后通过）。

**2026-12-24 本轮实跑结果**：`python -m v22_fog check --cloud` 通过（`profile=cloud`，版本见上表，CUDA 张量操作与 SummaryWriter 写入均通过）；`python -m v22_fog tests` **77/77 OK**（22.1 s）；`p0 --limits 600 800 --maps dev` 8 组（M3E/M4E × R600/R800 × 600/800 步）均为 50/50 安全成功、50/50 全采；`smoke --lanes 1 8 16 --device cuda` **6/6 finished**（PPO/SAC × 1/8/16，均 12,000 步，含 11,008→12,000 恢复；PPO 1/8/16 路 141.7/387.7/484.5 steps/s，峰值 CUDA 32.6 MB；SAC 1/8/16 路 50.3/60.6/61.8 steps/s，峰值 CUDA 45.9 MB）。以上均为 Colab 工程验收准备结果；**未执行** `03 quick` 授权作业、`04` 先导或 `05` 扩批，也不代表 Windows 验收。

## 上传与依赖

1. 从**当前工作树**按下表选取文件，保留相对路径和隐藏目录。仅打包 HEAD 会漏掉未提交的修改。上传到获准的 Colab GPU 运行时，解压到新的工作目录。不要覆盖已有作业。

   |内容|应包含的路径|
   |---|---|
   |共享配置|整个 `.run/`，包括 `V22 01` 至 `V22 09`|
   |源码和测试|完整的 `v22_fog/`（含 `tests/`）、`uav_cont/`、`uav92/`、`v21_final/`、`uav_runtime/`|
   |预登记|`experiments/V2.2/` 下的 `plan.md`、`config.yaml`、`freeze/README.md`、`freeze/draft.sha256`，保留 E01 子目录|
   |根文件和说明|`requirements.txt`、`README.md`、`docs/FORMULAS.md`、`docs/V22_CLOUD_RUN.md`|

2. 排除 `outputs/`、权重、快照、断点、任务报告（含 `任务报告.md`）、日志、私有冻结材料、缓存、虚拟环境、密钥和 `.git/`。需要复评的旧快照按[交接](../HANDOFF.md)单独授权移交。
3. 以下均为项目根目录下的终端命令。在 notebook 中用 `%cd` 切到解压后可见 `v22_fog/` 的目录，逐条运行 shell 命令时在行首加 `!`。先用 `ls -1 .run/V22*.run.xml` 核对 9 项。缺项就补齐源码包，保留原测试。
4. 沿用预装的 **torch 2.14.1+cu130**。不要执行 `pip install -r requirements.txt`，也不要安装其中的 `torch==2.9.1+cu128`。保留 Windows 锁文件。检查报缺包时先用 `python -m pip show 包名` 核实，仅补确实缺失且兼容的包，记录改动后重做检查。若预装 torch 或 GPU 不可用，先核对运行时并停止派发。

## 按顺序验收

获得相应执行许可后，逐条核对退出状态和输出。任一步失败就停下并保留现场。记录源码提交及未提交差异、运行时间、实际命令、设备、驱动、软件版本、配置摘要、测试数和完整控制台输出。

~~~bash
python -m v22_fog check --cloud
python -m v22_fog tests
python -m v22_fog p0 --limits 600 800 --maps dev
python -m v22_fog smoke --lanes 1 8 16 --device cuda --out outputs/V22/smoke_gate
~~~

- `check --cloud` 只接受 Linux。保存带 `profile=cloud` 的输出。版本差异逐包显示，缺依赖、CUDA 不可用、CUDA 张量操作失败、SummaryWriter 无法写事件或 E01 配置不一致均停止。省略 `--cloud` 时沿用原严格检查，队列默认仍只允许 Windows。
- 单测全部通过后再做 P0。P0 只跑开发图，保存 600/800 步结果。smoke 会实际执行 PPO 和 SAC 短作业，核对 1/8/16 路显存、更新数及 11008 → 12000 步恢复。保留失败目录，禁止用 CPU 补跑或覆盖同名输出。
- 上述四步不代替[实验规范](EXPERIMENT_RULES.md)和 R8 前置验收。还要核查旧版回归、320 回合复评和 GAE，演练单作业、告警、停止、恢复、控制台、实时网页和 TensorBoard。未满足的项目要记录并暂停正式批次。云端网页与 TensorBoard 都绑定运行时的回环地址，需在同一运行时或通过获准的私有转发查看，不能把本机浏览器的回环地址当成远端地址。
- 另获授权后可用 `python -m v22_fog quick --cloud --authorized` 做隔离的 03 作业，输出在 `outputs/V22/quick/`。恢复用 `resume --quick --cloud --authorized`。`quick --stage dev` 等非 job 阶段仍需 `--authorized`，可省略 `--cloud`，传入也不改变该阶段设备。

## 先导与扩批

**04 先导**　研究者须先冻结 plan.md 未决的种子一致性、双候选过线、沉底饱和、跨半径容差、收敛、先导退化暂停线和 8/16 路追加条件，另存带时间戳的 freeze 记录及实际代码、方案、配置和依赖摘要，确认云端执行并明确授权。核对旧进程、队列、锁、日志和断点后才能启动。

~~~bash
python -m v22_fog train --cloud --authorized
~~~

仅派发 `bilinear-42`，16 万步，计入 9 个作业。正常完成后队列停在 `pilot_review`。先导失败或中断时保留原因和证据，不能据此扩批。

**05 扩批**　仅在研究者审核先导通过并授权扩批后，在原队列目录执行以下命令。配置摘要、作业身份和完成记录仍须匹配。

~~~bash
python -m v22_fog resume --cloud --authorized --pilot-passed
~~~

## 失联、停止与下载

- 在同一运行时另一个终端执行 `python -m v22_fog stop` 请求安全停止，03 加 `--quick`。默认等待 180 秒，超时后请求仍保留。确认 PID 退出、锁释放、队列状态和断点落盘。关闭网页或 notebook 不能证明作业已停。
- 失联后先确认原运行时是否存活。核对 `outputs/V22/owner.json`、PID、`outputs/V22/E01/logs/status.json` 的会话与心跳、`logs/queue.jsonl` 和各作业日志。超过 10 秒未更新需排查。锁只保护同一运行目录，禁止在另一实例盲目重启。
- 运行时可能被回收。及时将已落盘的证据备份到获准的私有持久存储，安全停止或完成后下载完整 `outputs/V22/` 和另存的控制台、P0 输出，核对文件清单与 SHA-256。保留 `logs/`、`tensorboard/`、`checkpoints/<作业>/` 内的身份、配置、`resume.pt`、`previous.pt` 及已有的 best/final。备份单独保存，不并入源码包或仓库。
- 仅在确认旧实例退出、故障已复核并重新获准后，恢复同一云端作业的完整目录和环境，重做环境检查。未到先导审核点的中断使用 `python -m v22_fog resume --cloud --authorized`。没有匹配的队列和有效断点就停止，不能只载入权重声称续训。到达 `pilot_review` 后须走上述审核流程。
- 云端与 Windows 的环境、吞吐、训练结果、恢复证据和验收记录按设备分开保存。禁止混用输出目录或将云端结果计作 Windows / PyCharm 验收。跨设备逐位一致性未验证。
