# V2.2-E01 · 冻结与验收记录

2026-12-24 23:49 UTC+8，研究者批示 `1A, 2A, 3A, 4A，然后继续`；本案已由研究者确认冻结判据与 Colab T4 执行端，签署记录见 [20261224-2349-freeze.md](20261224-2349-freeze.md)。草案哈希见 [draft.sha256](draft.sha256)（历史草稿记录）。

|字段|记录|
|---|---|
|冻结人、时区时间、研究者许可、独立审核|研究者 2026-12-24 23:49 UTC+8；[本轮问答](../../../research/dialogues/20261224-2345-Mac-Hermes-e01-freeze.md)；c/agy 两轮只读评审|
|实际代码 SHA、差异摘要、plan/config/requirements SHA-256|代码 `4f9ad2b`；plan `66370a0d251cd087512b72f1dbd65ab38ceb808c8281bc89135b5a03142b438a`；config `a15115de26e9a4f8d94500860102f2b19a65cba523104487fbca0100b3a376ea`；requirements `05071f12a17c181269d8b4a67fb4677bd2248ac583b8dff941a5cb8805723c87`（本轮仅档案/预登记更新）|
|R4 未决判据、R8 退化线、先导审核与扩批依据|已冻结 1A/2A/3A/4A；03 quick 前置；详见冻结记录与 plan.md|
|Windows、解释器、依赖、CUDA 驱动、CPU、内存、GPU、线程、确定性|执行端已定为 Colab T4（Linux，实际版本见 docs/V22_CLOUD_RUN.md）；Windows 未检查|
|快照离线核验、地图三哈希与初权重摘要|E01 快照 SHA-256 已核对；V2.2 地图/初权重待首作业|
|01–03、旧版回归、R8、P0、smoke、三端与告警恢复证据|check/77 tests/P0 8/smoke 6/旧回归 9/R8 320+GAE 已完成于 Colab；03 quick（12k、6k stop→resume、monitor/TB HTTP200、report）已完成；v21_final verify 留 Windows|
|04/05 实际作业、失败和中断、恢复尝试、断点摘要|04 先导 attempt1 于 66,592/160,000 步因 `circling` 自动 paused（40k 开发 win/full=0/50；8 作业仍 waiting，未扩批）；证据已备份+HTML/ZIP；05 未执行；待独立复核与研究者裁决|
|06 冻结配置、actor、独测清单及三个独立摘要|NA，保持封存|
|07–09、报告、ZIP 校验与断网检查|03 quick 时演练；完整报告待实验后|
|结论、最差种子、逐条件达标、收敛、十项清单|NA，待实验后按模板生成 report.md|

原始日志、私人路径、权重和独测凭证留执行端；本文件不构成 04/05 执行授权。