# 编号 · 实验名称

状态：计划 / 运行中 / 中断 / 失败 / 已完成。建档日期、执行起止时间与时区、设备代号、前序实验链接。

## 研究问题与预注册

假设和可证伪结果、主要指标与公式编号、对照组、自变量、控制变量、种子与地图拆分、预算、停止规则及预期数量。

## 可复现环境

代码 SHA、分支或标签、未提交差异、操作系统、GPU、Python、PyTorch、CUDA、依赖版本、入口与完整命令、配置快照、并发、恢复记录。版本标签需由用户确认。

## 证据清单

归档相对路径、SHA-256、日志字段和单位、解析步骤、舍入精度、排除项与理由。训练、验证、独立测试分开。

## 数据与自检

实际组数与样本数、缺失与重复、守恒核验、均值和样本标准差、最差案例、失败分布。无数据写 NA。下列字段按协议增补，不删失败记录。

~~~csv
algorithm,drone,radius_m,seed,step,split,n_maps,success_pct,collection_pct,mean_energy_J
~~~

<details><summary>逐图与分轮明细</summary>

~~~csv
algorithm,drone,radius_m,seed,step,split,map_seed,success,collected,elapsed_s,hover_s,rx_s,service_fraction,distance_m,energy_J,reason
~~~

</details>

## 结果、局限和后续规划

观测事实、解释假设和需验证机制分别写。说明下一台机器应执行哪条命令、验收条件、失败后的处理方式和仍需用户决定的问题。

## 分析交付

按 [交互式报告规范](../INTERACTIVE_REPORT.md) 记录 HTML、ZIP、静态图、复算文件的位置、数据覆盖、重放核验和未验证项。
