# UAV4000 统一 66 维训练版

使用 Windows 原有 PyCharm 解释器，在本项目根目录执行以下验证。不要覆盖原项目的 outputs 或复用 64 维断点。

```powershell
python -m unittest discover -s uav92/tests -v
python -m unittest tools.test_dqn_math tools.test_state_exploration -v
```

通过后用原 PyCharm 配置 03、05、06 或 09。默认结果目录为 outputs/uav4000_66d，断点格式 v2。环境按曼哈顿距离稳定排序，等距保留原编号，已采点置零排尾。最后两维指向最近未采目标，全采后指向基地。网络每次前向只缩放 4:64，回放和 PPO 轨迹保存未缩放观测。

三种 Q 算法每 8 步决定一次探索模式，随机方向遇边界重抽，贪心逐步比较四动作。新回合重置，评估不消耗训练块。PPO 继续按分类分布采样。旧 tools/compare_* 消融脚本依赖旧默认值，复现历史对照请使用原 ZIP。下方为原项目历史说明，源代码包不含旧结果和虚拟环境。

---

# UAV92

无人机采集实验项目。当前地图为4000 m × 4000 m，每轴81个可达位置，步长50 m。代码包名uav92保留历史命名。当前只做Greedy基线评估，结果见reports/UAV4000-baseline.md。2000m试训、400m说明和原UAV-PLAN-92.pdf保留为历史方案。

在PyCharm选择 UAV 15 Greedy4000 Only，只运行两机型四半径的Greedy基线，结束后退出。UAV92 09 Start or Resume All 为整套104项队列，当前未启动。UAV 11为历史2000m试训入口，会拒绝当前4000m几何。UAV92 10 Stop All Training 可停止试验或队列。

当前基线结果保存在outputs/uav4000/greedy_时间戳，逐图数据、汇总和最低剩电轨迹均在其中。2000m试训保留在outputs/uav2000/pilot。地图尺寸会写入配置和检查点，旧地图模型无法恢复到当前几何环境。此前大地图与400m结果已经打包移到桌面，详见reports/训练结果归档记录.md。

2026-12-12 清理旧项目后，目录路径仍为 E:/DSH/uav_dqn，PyCharm 项目显示名称为 UAV92。保留今天新建的文件，包括当天 Excel 数据。重建 .venv-gpu，依赖复用 D:/DSH/D08_Win11_Stage1/D08_Win11_Stage1/.venv/Lib/site-packages，因此迁移电脑时需重新配置依赖。tools/task_report.py 作为报告生成工具重新写入。清理清单见 reports/cleanup-20261212.json。

