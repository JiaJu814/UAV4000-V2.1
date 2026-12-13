# UAV92

无人机采集实验项目。当前地图为4000 m × 4000 m，每轴81个可达位置，步长50 m。代码包名uav92保留历史命名。当前只做Greedy基线评估，结果见reports/UAV4000-baseline.md。2000m试训、400m说明和原UAV-PLAN-92.pdf保留为历史方案。

在PyCharm选择 UAV 15 Greedy4000 Only，只运行两机型四半径的Greedy基线，结束后退出。UAV92 09 Start or Resume All 为整套104项队列，当前未启动。UAV 11为历史2000m试训入口，会拒绝当前4000m几何。UAV92 10 Stop All Training 可停止试验或队列。

当前基线结果保存在outputs/uav4000/greedy_时间戳，逐图数据、汇总和最低剩电轨迹均在其中。2000m试训保留在outputs/uav2000/pilot。地图尺寸会写入配置和检查点，旧地图模型无法恢复到当前几何环境。此前大地图与400m结果已经打包移到桌面，详见reports/训练结果归档记录.md。

2026-12-12 清理旧项目后，目录路径仍为 E:/DSH/uav_dqn，PyCharm 项目显示名称为 UAV92。保留今天新建的文件，包括当天 Excel 数据。重建 .venv-gpu，依赖复用 D:/DSH/D08_Win11_Stage1/D08_Win11_Stage1/.venv/Lib/site-packages，因此迁移电脑时需重新配置依赖。tools/task_report.py 作为报告生成工具重新写入。清理清单见 reports/cleanup-20261212.json。

