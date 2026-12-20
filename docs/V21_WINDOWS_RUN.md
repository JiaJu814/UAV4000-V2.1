# WJJ 台式机 Codex 执行任务 · UAV4000 V2.1

> **历史任务书，已归档。** 下文的启动、自动继续和推送授权仅适用于当时的 V2.1 任务。接手时遵循[十项强制规范](EXPERIMENT_RULES.md)，不得按本页自动重跑或推送。

请在这台 Windows 台式机上实际执行以下任务。依次同步 GitHub、配置环境、运行单测与单作业 CUDA 冒烟、启动并跟进 144 组连续二维预实验、建档并推送实验记录。通过检查后自动继续，无需逐步等我确认。下文的数量都是验收目标，实测后才能填写结果。

## 1 先确认项目与版本

使用 PowerShell。先查找已有的 JiaJu814/UAV4000-V2.1 工作目录及正在运行的 pilot_cont.py 进程。只维护一个项目。若完全没有本地项目，才执行以下命令，目标目录已被占用时禁止覆盖。

~~~powershell
git clone --branch main https://github.com/JiaJu814/UAV4000-V2.1.git "$HOME\Downloads\UAV4000-V2.1"
Set-Location "$HOME\Downloads\UAV4000-V2.1"
~~~

已有项目则进入实际根目录。核实 origin 为上述仓库、工作树状态和本地提交。保护用户修改，遇到冲突、分叉或未确认的本地训练修改时停下说明，不强推、不清空、不擅自暂存。每条原生命令检查 $LASTEXITCODE，失败时先排查。

~~~powershell
git remote get-url origin
git status --short --branch
git fetch origin main
git switch main
git pull --ff-only origin main
$codeSHA = git rev-parse HEAD
git rev-parse origin/main
git log -1 --oneline
~~~

确认 HEAD 与 origin/main 一致。记录完整 $codeSHA，并在文档提交后仍用它标识本次训练代码。读 AGENTS.md、README.md、HANDOFF.md、CHANGELOG.md、WINDOWS.md、docs/FORMULAS.md、docs/experiments/README.md、TEMPLATE.md、003-v21-plan.md。核对 pilot_cont.py、uav_cont/training_config.py、config.py、evaluate.py 与预案。若主线已经改变协议，先说明差异，禁止静默改参或回退。运行期间不要切换代码。

本次只执行 V2.1 的 pilot_cont.py。不要启动 pilot40k.py、旧版 18 并发队列或额外 GPU 监控程序。不要修改训练代码、奖励、算法、地图、能耗、并发或超参数，不升级版本、不打标签。

## 2 先建档，再运行

按 docs/experiments/TEMPLATE.md 新建下一空号的 004-v21-cuda-smoke.md 和 005-v21-144-pilot.md，编号占用就顺延。分别在对应实验启动前建档，反向链接 003 预案。写清研究问题、假设、固定量、对照、指标分母、代码 SHA、环境、命令、输出路径、预期数量及时间。状态按计划、运行中、部分完成、失败或已验收如实填写。保留 003 和历史实验。记录实际时间和时区。

检查磁盘空间、内存、GPU 占用与运行中的父子进程。检查下列两个输出目录。已有 done.json 会导致程序直接跳过作业，Greedy 文件也可能被覆盖。新实验必须使用干净的目标目录。先将确认已停止的旧批次完整移至带时间戳的本地归档目录并记录路径与 SHA-256 清单，禁止删除。发现同批在运行则接管观察，避免重复启动。若已有同批未完成，按第 6 节处理。对身份不明的数据先保留并报告。

~~~powershell
$root = (Get-Location).Path
$run = Get-Date -Format 'yyyyMMdd-HHmmss'
$logs = Join-Path $root "outputs\run_logs\v21-$run"
New-Item -ItemType Directory -Path $logs -ErrorAction Stop | Out-Null
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$smoke = 'outputs\pilot_cont_v21\continuous\s2000_e2000\M4E_R10_PPO_42'
$pilot = 'outputs\pilot_cont_v21\continuous\s40000_e10000'
~~~

## 3 配置环境并验证 GPU

核对 Windows、CPU、内存、NVIDIA 驱动、RTX 5060 Ti 16GB、Python 3.11 x64。按照项目 WINDOWS.md 的已验证组合配置。已有兼容虚拟环境直接复用，仅缺失时创建或补装。不要更改全局 Python，不覆盖其他项目的虚拟环境。PyCharm 选择项目 .venv 的 python.exe，工作目录为仓库根目录。

~~~powershell
nvidia-smi
py -0p
# 仅在没有 .venv 时执行
py -3.11 -m venv .venv
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
# 以下安装命令仅在需要配置时执行
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install numpy==2.2.6 matplotlib==3.10.3 psutil==7.0.0
~~~

每次均执行以下检查，将环境信息、输出与退出码保存在本地日志中。CUDA 不可用或实际计算失败时停止，禁止退回 CPU 训练。

~~~powershell
& $py -m pip check
& $py -m pip freeze | Set-Content "$logs\packages.txt"
& $py -c "import sys,struct,torch; print(sys.version,torch.__version__,torch.version.cuda); assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0)); x=torch.ones((256,256),device='cuda'); y=x@x; torch.cuda.synchronize(); assert y.is_cuda and (y==256).all().item(); print('CUDA PASS')"
if ($LASTEXITCODE -ne 0) { throw 'CUDA check failed' }
~~~

## 4 单元测试和单作业冒烟

在同一 PowerShell 会话执行。保存 stdout、stderr、起止时间和返回码。先逐项检查单测结果。本次核对时共 8 项，包括动力学、圆形覆盖、服务中断续传、串行服务、悬停、能耗和六算法更新。不得以零用例、遗漏、跳过或失败作为通过。

~~~powershell
& $py -m unittest -v uav_cont.tests.test_continuous > "$logs\unit.log" 2>&1
$unitCode = $LASTEXITCODE
Get-Content "$logs\unit.log"
if ($unitCode -ne 0) { throw 'Unit tests failed' }
~~~

通过后运行一个 M4E、10 m、PPO、seed 42 的 CUDA 作业，独立于 144 组。

~~~powershell
& $py -u pilot_cont.py --worker M4E 10 PPO 42 --device cuda --map-mode continuous --steps 2000 --eval-every 2000 > "$logs\smoke.log" 2>&1
$smokeCode = $LASTEXITCODE
Get-Content "$logs\smoke.log"
if ($smokeCode -ne 0) { throw 'CUDA smoke failed' }
Get-ChildItem $smoke
Get-Content "$smoke\done.json"
~~~

验证本次新生成的 config.json、eval_2000.json、final.pt、done.json。核对 job、device=cuda、step=2000、updates>0、模型非空且可读取，maps 正好 20 幅且 map_seed 为 3000–3019，无重复、NaN、Inf，按第 6 节做物理检查。采集率低也保留，不能擅自调参。此项只证明 PPO 跑通 CUDA，其他五个算法的 GPU 更新要在实际作业里核实。记录详细结果，失败则保留证据并停止扩量。

## 5 自动启动 144 组

先完成 005 或对应空号的预登记。研究问题为在 10 m 小半径下，连续控制能否提高完整采集和安全返航表现，其他半径作对照。固定 4 km × 4 km、20 个已知静态节点、68 维观测、加减速 2 m/s²、限速 20 m/s、控制周期 2.5 s、物理子步最多 0.1 s、需求 2–5 s、单链路 SRTF、回合内断点续传和接收增量 0.5 W。有限并行、战争迷雾、移动节点和三维均留待后续。

- M4E、M3E × 10、50、75、100 m × PPO、SAC、TD3、DDPG、A2C、DiscreteDoubleDQN × 种子 42、43、44。每算法 24 组，每机型 72 组，总计 144 组。
- 每组 40,000 环境步，共 5,760,000 训练步。在 10k、20k、30k、40k 各验证 20 幅固定地图。四个验证时点与 episode 数、优化器更新次数分别记录。
- 调度器先运行 8 个 Greedy 条件，再自动补位运行最多 12 个训练作业。无需单独再跑 Greedy。不要把 --worker 用在整批命令中。

在本机交互式 PowerShell 使用独立进程启动，确认关闭聊天不会终止训练。若执行工具会回收子进程，改在持久的 Windows 终端运行同一命令。禁止重复启动。

~~~powershell
$trainArgs = @('-u','pilot_cont.py','--device','cuda','--map-mode','continuous','--limit','12','--steps','40000','--eval-every','10000')
$p = Start-Process -FilePath $py -ArgumentList $trainArgs -WorkingDirectory $root -RedirectStandardOutput "$logs\pilot.stdout.log" -RedirectStandardError "$logs\pilot.stderr.log" -PassThru
$p.Id | Set-Content "$logs\scheduler.pid"
Get-Process -Id $p.Id
Get-Content "$logs\pilot.stdout.log" -Tail 20
Get-Content "$logs\pilot.stderr.log" -Tail 20
~~~

立即报告启动时间、PID 和日志路径。Greedy 计算期间可能没有终端输出。等到出现 [START]、真实子进程及新 config.json 后确认队列运行，再核对首份 eval_10000.json。记录实际并发、已完成、运行中、失败、待运行数量及首轮结果。用日志和文件跟进至完成，若会话中断，写明最后核查时间、恢复命令和未完成项，不宣称后台已验收。

## 6 运行中与结束时核查

- 检查两个日志中的 [FAIL]、Traceback、MemoryError、CUDA OOM 和非零退出码。调度器可能在子进程失败后仍正常退出。遇到系统性故障停止继续扩量，保留失败任务、日志与现场，只处理本批进程。不得擅自降低并发、改 batch、改算法或用 CPU 代跑。
- 恢复前确认无父子进程仍在写入，代码、参数、地图与种子一致。校验所有已完成目录。对确实损坏或未完成的目录先完整归档，备份原 Greedy 文件和日志，再以新的日志路径重启相同队列。有效 done.json 会跳过，未完成作业从头重跑。回合内通信续传不等于训练断点恢复。同批恢复追加记录，独立重跑或改变协议另开编号。
- 用本地只读分析脚本生成期望组合清单，逐一比对目录、config.job、训练设置、设备、模型、done.step=40000、updates>0。应有 144 个有效完成任务、576 份 eval 文件、11,520 条 RL 逐图记录，其中末轮 2,880 条。另有 8 份 greedy_*.json、greedy.csv 和 160 条基线记录。不能只数文件。每个作业每轮恰有 3000–3019 各一次，检查训练与验证地图生成是否重叠，无法证实则写明。
- 逐图按节点 ID 检查 20 个 required_s 和 remaining_s，允许浮点误差并记录容差。核对 0 ≤ remaining_s ≤ required_s、sum(required_s − remaining_s) ≈ rx_s ≤ elapsed_s、rx_energy_J ≈ 0.5 × rx_s、elapsed_s ≈ 2.5 × steps。悬停与接收可以同时发生。核对采齐数与 success 条件，采齐 20 个仍需返航且满足着陆能量条件。无法由输出独立复算的项目单列。
- 以末轮验证为主，展示四轮趋势。分开报告采集率 collected/20、服务进度 service_fraction、全采齐比例、任务成功率、有效交付节点/MJ、距离、能耗、剩余电量、悬停时间、接收时间、撞墙步数和奖励。有效交付效率按 20 × 成功次数 / 全部地图总能耗(MJ)，包括失败消耗。没有轨迹或独立返航字段时死循环率、单独返航率等写 NA，禁止用撞墙或任务失败替代。10 m 单独分析。不要从总量推断具体减速、重访行为。
- 先逐种子汇总地图，再按机型、半径、算法计算 3 个种子的均值和样本标准差。跨条件总览对 8 种机型与半径组合等权。Greedy 单列。缺失值不补零，保留失败和负结果。固定复用地图属于验证，不能写成独立测试或证明泛化。

## 7 实验档案与 GitHub 交接

每个实验在自己的 Markdown 内保存方案、时间线、机器环境、代码 SHA、实际命令和配置、测试结果、异常和恢复、逐组逐种子汇总、逐轮及逐图数据、分析局限与下一步计划。按模板使用折叠 CSV，逐图保留所有原始字段及节点数组，标明单位、精度、唯一键和复算方式。保留原始文件相对路径及 SHA-256 清单，记录取数脚本或可复算命令。模型、原始输出目录、日志、虚拟环境与敏感路径留本地。

在冒烟结束、整批确认启动、结束或中断时更新档案、docs/experiments/README.md 和 HANDOFF.md，按项目要求同步 README.md 最新记录。仅提交本次相关文档，逐个指定 git add 路径，检查 git diff --cached --stat 和 git diff --cached --check。提交并 git push origin main 后核实远端提交和文档链接。远端有冲突时保护现场，不强推，不在训练中换代码。若推送失败，保留本地记录并明确说明，勿将未上传说成已同步。未经我确认禁止升级版本。

最后用中文给我两次可核查的汇报。启动时给出代码 SHA、GPU、单测和冒烟证据、PID、现有任务计数、输出位置、GitHub 记录链接。结束时给出实际完成数、缺失清单、校验结果、10 m 和全条件对比、局限、下一步及最终文档提交。只报告实际发生的结果。
