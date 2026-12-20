# 006 · UAV4000 V2.1 最终实验档案

[交互总览](index.html) · [实验方案](plan.md) · [最终结论与例外](报告.md) · [对照表](matrix.md) · [全采与安全返航](rates.csv) · [按种子拆分](seed_terminal.csv) · [变差地图](regressions.csv) · [运行说明](../../../v21_final/README.md)

在 GitHub 上可直接阅读 Markdown 和 CSV。交互报告请下载仓库并解压，使用新版 Edge 或 Chrome 打开本目录的 `index.html`。无需联网、服务器或模型文件。从首页切换机型、种子与指标，点击某个半径的数字可进入对应轮次。也可以单独下载任一轮的 HTML 后离线回放。为减小传输量，轨迹坐标采用无损差分和 gzip 压缩，浏览器在本地还原。原始报告中的坐标精度保持不变。

## 结论与实验边界

2026-12-20 收尾。单机二维 4000 × 4000 m，20 个已知静态点，SRTF 单链路，2–5 秒有效服务，2.5 秒决策，600 步上限。每次成功要求全采、进入基地 20 m 范围、结算降落能量并保留 20% 储备。安全返航率分母为全部回合。采到部分节点不能算全采。各项定义见 [公式 F01–F09、F16–F17](../../FORMULAS.md)。

- [原始预案](../003-v21-plan.md) 与 [005 预实验](../005-v21-144-pilot.md) 保留历史口径。68 维、4 万步，10 m 六种学习算法 0/720 成功。后续 76 维方案不回填 005。[原版追加验收](acceptance_20261219/验收报告.md) 及 [A1/A2 回放](acceptance_20261219/UAV4000-V2.1-A1-A2.html) 同样保留阴性结果。
- [L01–L16 交互总览](L01-L16.html) 与 [历史半径核对](radius_audit/audit.html) 记录早期探索。训练图 0–99，开发图 3000–3019。L12、L14、L15 分别使用 6000、7000、8000 起的 100 张地图。L15 此后用作诊断。
- [L17–L25 总览](L17-L25.html) 和 [分条件成绩](summary/报告.md) 记录贴边恢复与闭环规划。L17B、L18B 及 L19–25 共享 13000–13099，不重复计数。早期辅助 PPO 4200/4200 不能替代新地图成绩。[设备实测](hardware.html) 和 [GPU 开发验证](accelerator_check/G01.html) 不并入效果比较。
- L26 至 L27B 验证 Q16 学习率与保留权重。L35 只验证 M3E 100 m 的选优部署，和统一末轮表分开。L27 的最差种子 78% 未过线，L27B 的低学习率选优与 L35 的无辅助部署均为 293/300，使用不同地图。
- L28–34 主对照使用 16000–16099，2 机型 × 7 算法 × 7 半径 × 3 种子 × 100 图 × 2 种控制，合计 58,800 回合。每个条件复用同一权重。Q16 仅 M3E 100 m 改用学习率减半的末轮，原版另列 600 回合。两组均使用相同的成败定义。没有新增传统规则对照。两种组合控制的差值包含规划和贴边恢复两项作用。


|算法|每臂回合|全采率|安全返航率|败转胜|胜转败|均成功|能耗差kJ|用时差s|
|---|---|---|---|---|---|---|---|---|
|PPO|4200|99.95% → 99.98%|98.40% → 99.98%|66|0|4133|-28.41|-142.73|
|SAC|4200|100.00% → 99.98%|99.40% → 99.98%|25|1|4174|-28.38|-143.29|
|TD3|4200|99.88% → 99.90%|98.31% → 99.90%|71|4|4125|-28.69|-140.49|
|DDPG|4200|99.64% → 99.43%|97.05% → 99.26%|119|26|4050|-27.72|-135.97|
|A2C|4200|96.07% → 97.90%|64.86% → 91.55%|1124|3|2721|-25.42|-131.89|
|Q8|4200|96.57% → 97.02%|91.29% → 96.50%|237|18|3816|-27.69|-142.65|
|Q16|4200|99.98% → 100.00%|98.76% → 99.83%|50|5|4143|-28.05|-146.63|

每行包含已核验的两机和各半径。能耗、用时只比较两边均成功的配对。详细结果见 rates.csv、pairs.csv、seeds.csv。Q16-Old 独立列示，不在主对比中。

66 组安全返航率提高、29 组持平、3 组降低。逐图 1692 次败转胜、57 次胜转败。共有 9 组全采数下降。达到每机型安全成功率至少 90%、最差种子至少 80% 的条件由 85/98 提高到 93/98。此为后续研究参考线。10 m 的 A2C、20 m 的 M3E A2C 和 40/50 m 的 M4E Q8 仍有缺口。以上结果仅适用于本次仿真条件。

## 逐轮方案、结果与回放

L 是实验轮次。带 B 的轮次是单独的复核。历史 Markdown 及报告保留当时的本机状态、命令和实验室相对路径；其中“待复核”“不上传”描述的是当时的安排。本次按用户要求统一归档。相同预案会覆盖多轮，具体干预以该轮记录为准。

|轮次与问题|方案|结果|离线查看|明细|
|---|---|---|---|---|
|L01 · 延长训练能否恢复 10 m 成功率|[计划](L01/plan.md)|[报告](L01/report.md)|[HTML](L01/UAV4000-V2.1-L01.html)|[逐图](L01/flights.csv) · [种子](L01/by_seed.csv)|
|L02 · 10 m 可行性与导航消融|[计划](L02/plan.md)|[报告](L02/report.md)|[HTML](L02/UAV4000-V2.1-L02.html)|[逐图](L02/flights.csv) · [种子](L02/by_seed.csv)|
|L03 · 只放宽时限能救回多少失败|[计划](L03/plan.md)|[报告](L03/report.md)|[HTML](L03/UAV4000-V2.1-L03.html)|[逐图](L03/flights.csv) · [种子](L03/by_seed.csv)|
|L04 · PPO 近场信息与探索噪声|[计划](L04/plan.md)|[报告](L04/report.md)|[HTML](L04/UAV4000-V2.1-L04.html)|[逐图](L04/flights.csv) · [种子](L04/by_seed.csv)|
|L05 · 相对动作坐标和稠密奖励|[计划](L05/plan.md)|[报告](L05/report.md)|[HTML](L05/UAV4000-V2.1-L05.html)|[逐图](L05/flights.csv) · [种子](L05/by_seed.csv)|
|L06 · 保留旧策略，分别干预远近场速度|[计划](L06/plan.md)|[报告](L06/report.md)|[HTML](L06/UAV4000-V2.1-L06.html)|[逐图](L06/flights.csv) · [种子](L06/by_seed.csv)|
|L07 · 剩余时间和奖励究竟起什么作用|[计划](L07/plan.md)|[报告](L07/report.md)|[HTML](L07/UAV4000-V2.1-L07.html)|[逐图](L07/flights.csv) · [种子](L07/by_seed.csv)|
|L08 · 冻结 PPO 后处理返航能耗|[计划](L08/plan.md)|[报告](L08/report.md)|[HTML](L08/UAV4000-V2.1-L08.html)|[逐图](L08/flights.csv) · [种子](L08/by_seed.csv)|
|L09 · 将同一方法迁移至其他五种学习算法|[计划](L09/plan.md)|[报告](L09/report.md)|[HTML](L09/UAV4000-V2.1-L09.html)|[逐图](L09/flights.csv) · [种子](L09/by_seed.csv)|
|L10 · 通信半径与训练预算的关系|[计划](L10/plan.md)|[报告](L10/report.md)|[HTML](L10/UAV4000-V2.1-L10.html)|[逐图](L10/flights.csv) · [种子](L10/by_seed.csv)|
|L11 · 独立候选实现的等价性复验|[计划](L11/plan.md)|[报告](L11/report.md)|[HTML](L11/UAV4000-V2.1-L11.html)|[逐图](L11/flights.csv) · [种子](L11/by_seed.csv)|
|L12 · 冻结方案后检验 100 张未见地图|[计划](L12/plan.md)|[报告](L12/report.md)|[HTML](L12/UAV4000-V2.1-L12.html)|[逐图](L12/flights.csv) · [种子](L12/by_seed.csv)|
|L13 · A2C 学习缓慢的预算与更新频率对照|[计划](L13/plan.md)|[报告](L13/report.md)|[HTML](L13/UAV4000-V2.1-L13.html)|[逐图](L13/flights.csv) · [种子](L13/by_seed.csv)|
|L14 · 算法迁移的独立检验与离散策略复核|[计划](L14/plan.md)|[报告](L14/report.md)|[HTML](L14/UAV4000-V2.1-L14.html)|[逐图](L14/flights.csv) · [种子](L14/by_seed.csv)|
|L15 · 最小通信半径的独立配对检验|[计划](L15/plan.md)|[报告](L15/report.md)|[HTML](L15/UAV4000-V2.1-L15.html)|[逐图](L15/flights.csv) · [种子](L15/by_seed.csv)|
|L16 · 等动作数量下区分转向与减速能力|[计划](L16/plan.md)|[报告](L16/report.md)|[HTML](L16/UAV4000-V2.1-L16.html)|[逐图](L16/flights.csv) · [种子](L16/by_seed.csv)|
|L17 · 贴边停滞恢复|[计划](L17/plan.md)|[报告](L17/report.md)|[HTML](L17/UAV4000-V2.1-L17.html)|[逐图](L17/flights.csv) · [种子](L17/by_seed.csv)|
|L17B · 边界恢复新图复核|[计划](L17B/plan.md)|[报告](L17B/report.md)|[HTML](L17B/UAV4000-V2.1-L17B.html)|[逐图](L17B/flights.csv) · [种子](L17B/by_seed.csv)|
|L18 · 优化闭环访问顺序|[计划](L18/plan.md)|[报告](L18/report.md)|[HTML](L18/UAV4000-V2.1-L18.html)|[逐图](L18/flights.csv) · [种子](L18/by_seed.csv)|
|L18B · 七档半径闭环规划新图复核|[计划](L18B/plan.md)|[报告](L18B/report.md)|[HTML](L18B/UAV4000-V2.1-L18B.html)|[逐图](L18B/flights.csv) · [种子](L18B/by_seed.csv)|
|L19 · 10 米独立对比|[计划](L19/plan.md)|[报告](L19/report.md)|[HTML](L19/UAV4000-V2.1-L19.html)|[逐图](L19/flights.csv) · [种子](L19/by_seed.csv)|
|L20 · 20 米独立对比|[计划](L20/plan.md)|[报告](L20/report.md)|[HTML](L20/UAV4000-V2.1-L20.html)|[逐图](L20/flights.csv) · [种子](L20/by_seed.csv)|
|L21 · 30 米独立对比|[计划](L21/plan.md)|[报告](L21/report.md)|[HTML](L21/UAV4000-V2.1-L21.html)|[逐图](L21/flights.csv) · [种子](L21/by_seed.csv)|
|L22 · 40 米独立对比|[计划](L22/plan.md)|[报告](L22/report.md)|[HTML](L22/UAV4000-V2.1-L22.html)|[逐图](L22/flights.csv) · [种子](L22/by_seed.csv)|
|L23 · 50 米独立对比|[计划](L23/plan.md)|[报告](L23/report.md)|[HTML](L23/UAV4000-V2.1-L23.html)|[逐图](L23/flights.csv) · [种子](L23/by_seed.csv)|
|L24 · 75 米独立对比|[计划](L24/plan.md)|[报告](L24/report.md)|[HTML](L24/UAV4000-V2.1-L24.html)|[逐图](L24/flights.csv) · [种子](L24/by_seed.csv)|
|L25 · 100 米独立对比|[计划](L25/plan.md)|[报告](L25/report.md)|[HTML](L25/UAV4000-V2.1-L25.html)|[逐图](L25/flights.csv) · [种子](L25/by_seed.csv)|
|L26 · Q16 学习率与后期退化|[计划](L26/plan.md)|[报告](L26/report.md)|[HTML](L26/UAV4000-V2.1-L26.html)|[逐图](L26/flights.csv) · [种子](L26/by_seed.csv)|
|L27 · Q16 冻结末轮新图确认|[计划](L27/plan.md)|[报告](L27/report.md)|[HTML](L27/UAV4000-V2.1-L27.html)|[逐图](L27/flights.csv) · [种子](L27/by_seed.csv)|
|L27B · Q16 末轮与开发选优|[计划](L27B/plan.md)|[报告](L27B/report.md)|[HTML](L27B/UAV4000-V2.1-L27B.html)|[逐图](L27B/flights.csv) · [种子](L27B/by_seed.csv)|
|L28 · 10 米 · 统一辅助规划|[计划](L28/plan.md)|[报告](L28/report.md)|[HTML](L28/UAV4000-V2.1-L28.html)|[逐图](L28/flights.csv) · [种子](L28/by_seed.csv)|
|L29 · 20 米 · 统一辅助规划|[计划](L29/plan.md)|[报告](L29/report.md)|[HTML](L29/UAV4000-V2.1-L29.html)|[逐图](L29/flights.csv) · [种子](L29/by_seed.csv)|
|L30 · 30 米 · 统一辅助规划|[计划](L30/plan.md)|[报告](L30/report.md)|[HTML](L30/UAV4000-V2.1-L30.html)|[逐图](L30/flights.csv) · [种子](L30/by_seed.csv)|
|L31 · 40 米 · 统一辅助规划|[计划](L31/plan.md)|[报告](L31/report.md)|[HTML](L31/UAV4000-V2.1-L31.html)|[逐图](L31/flights.csv) · [种子](L31/by_seed.csv)|
|L32 · 50 米 · 统一辅助规划|[计划](L32/plan.md)|[报告](L32/report.md)|[HTML](L32/UAV4000-V2.1-L32.html)|[逐图](L32/flights.csv) · [种子](L32/by_seed.csv)|
|L33 · 75 米 · 统一辅助规划|[计划](L33/plan.md)|[报告](L33/report.md)|[HTML](L33/UAV4000-V2.1-L33.html)|[逐图](L33/flights.csv) · [种子](L33/by_seed.csv)|
|L34 · 100 米 · 统一辅助规划|[计划](L34/plan.md)|[报告](L34/report.md)|[HTML](L34/UAV4000-V2.1-L34.html)|[逐图](L34/flights.csv) · [种子](L34/by_seed.csv)|
|L35 · Q16 保留权重与规划复核|[计划](L35/plan.md)|[报告](L35/report.md)|[HTML](L35/UAV4000-V2.1-L35.html)|[逐图](L35/flights.csv) · [种子](L35/by_seed.csv)|

## 校验与证据

- 仓库根目录执行 `python -m v21_final verify`，仅用 Python 标准库核对归档和 29,400 对主实验记录。原始轨迹 NPZ、模型、回放池、机器配置和私有路径不发布。CSV 为仿真统计与复核索引。历史数据中的 file、path 为原实验室相对路径。原报告中的配套 ZIP 在台式机保留，无需这些包即可浏览归档。
- [指标字典](L34/dictionary.md) · [原模型指纹](weights.csv) · [逐图配对](flights_paired.csv) · [按图重采样](map_intervals.csv) · [原报告与归档指纹](report_manifest.csv) · [归档清单](SHA256.txt)。原始及归档 HTML 因无损编码不同而具有不同指纹。全量复核与训练请参考新入口。历史 [本地交接快照](HANDOFF.md) 中的脚本名称对应原实验目录。
- 在 Windows 台式机上用 Edge 检查 38 份逐轮报告及 6 个辅助页面。七种策略各抽取一个条件，在同一地图 16000 上检查原控制和规划控制，14 条重放轨迹的动作、坐标、速度和剩余需求与原始保存文件一致。整理期间未重新训练整个矩阵。
