# UAV4000 V2.1 · 台式机本地研究交接

本地工作目录在原实验室下的 study，2026-12-20。未修改正式项目，未提交，未上传。所有新代码、模型和结果均可通过移开 study 撤回。主入口 index.html，完整逐轮报告在各编号目录，zip 内含报告、数据字典、逐回合、种子、飞行指标及校验清单。正式 e0cffce 和此前实验室脚本仍是运行依赖。交付压缩包用于查看结果，权重和原始逐步 NPZ 仅留台式机。

## 操作顺序
从 UAV4000_local_20261219 根运行。环境同 notes.txt。Python 使用上级 .venv-gpu，第三方库沿用 005。训练入口 fit.py 和原训练算法 completion/train_radius.py 实际运行了三份新模型。后续只加载权重。先按 freeze.py 对照开发图，封存 locked.json，其后 evaluate.py 在不同图上复验并做七算法配对。原始输出只读，避免重新执行已完成任务。

- L26：原学习率 0.0001 与 0.00005，M3E 100 米 Q16，种子 42/43/44 同 NVIDIA RTX 5060 Ti。开发图 3000–3019。validation.csv、loss.csv、best_dev.csv、各子目录 config.json 和 device.json。额外从原 42 的 4 万步轨迹提取 6808 个最近未采节点距离大于 100 米的状态，复核同一组状态上的动作。dev_actions.csv 中 forward_20 为正向满速指令百分比，reverse 为相对角 135、180、225 度的合计百分比，slow_0_1 为 0 或 1 m/s 指令百分比，last20k_loss 为近 2 万步记录的训练损失均值。此诊断不额外计入测试。
- L27：末轮配对，15000–15099。低学习率的最差种子 78%，未通过预设线。主表按预案仍用该末轮模型，以便与其他算法采用相同训练预算与部署步数。锁定后没有按 L27 成绩重新挑学习率。
- L27B：select_q.py 仅用 L26 已记录的规则，比较两种学习率下末轮和保留版本。17000–17099，实际 800 条推理，400 条重复权重复用。两种学习率的选优均改善。训练仍为 16 万步，实际推理权重看 checkpoint 列。
- L28–L34：evaluate.py matrix，16000–16099，每个种子每张图每个算法对比两臂。预设 98 个主条件，294 份权重，58800 次独立于训练的飞行。末轮 M3E 100 米 Q16 为 L26 低学习率，另加 Q16-Old 三份原权重 600 次作敏感性对照。Q8 和 Q16 在后三档为 GPU 训练，其他为 CPU，全部确定性评估用 CPU。三种子对同图重复，不将 58800 视为独立地图数。原控制仍有环境提供的最近目标方向。加规划使用同一 Recover(route=True) 包装器。已知坐标上多起点最近邻加 2-opt，目标未完成时更新状态中首个节点、需求和方向；同侧贴边至少 6 步、位置变化小且无接收时最多接管 8 步。未限速，没有非学习算法参赛。weights.csv 的 interventions 为接管启动次数，并非异常飞行条数。
- L35：checkpoint.py 实际拷贝低学习率的三个选优模型到 selected/LowLR_42、43、44/best.pt。deploy.py 复核其 SHA 和开发图 3000 全动作，再于 18000–18099 配对评估，单独列示。L35 不能与 L27B 相加后当作 200 张图上同一项改动的配对结论。

## 可用代码
use_model.py 中 get_policy(a,d,r,s,assisted,version) 返回控制器与权重路径。version 可为 matrix、original、deploy；仅 M3E 100 m Q16 有别，分别使用学习率减半末轮、原始末轮与低学习率开发选优。assisted 开启上述统一辅助。entry.log 是 600 个入口首动作检查。train_q16.py 是后续本机 M3E 100 米可用的独立入口，要求新 run ID，结束后保留三个检查点并按既定规则额外保存 selected/best.pt。test_retain.py 回放本轮已有输出验证选优、禁覆盖和拒绝混入测试地图。该封装未再训练，以免重复作业。原版 GitHub 和现有 PyCharm 运行配置未更换。

## 复核
verify.py 检查逐轮 ZIP、哈希、计数、终止互斥、种子和配对。overview_new.py 生成总览，paired_audit.py 额外生成每图差、分种子终止和区间。map_intervals.csv 是事后探索性区间，地图有放回抽 100 张重复一万次，固定 20261220，每张保留全部种子，给出百分比点差的 2.5%、97.5% 分位。区间只反映地图抽样，不反映重新训练、多个比较或未见环境。全体失败也计入分母。相同图两臂均成功时才比较完成时间和耗能，不能解读为对全部地图的无条件节能。失败可按 regressions.csv 或 seed_terminal.csv 在相应轮次网页筛机型、算法、种子和地图。
运行环境和主命令见 notes.txt，补充命令依次为 python -B study/select_q.py、python -B study/checkpoint.py、python -B study/deploy.py、python -B study/report_queue.py、python -B study/overview_new.py、python -B study/paired_audit.py。所有代码以本地实际目录结构为准，不从 ZIP 启动训练。
