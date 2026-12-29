# V2.3-E137 数据字典

所有 CSV 用 UTF-8 BOM。逐图键为 split、seed、group。dev 是原开发集，old 的 seed 为 E105 的 k，random 的 seed 是独立 PCG64 生成器种子。group 顺序见 plan.md。无训练种子、权重或评估轮次。空白为不适用或未发生。

- pairs.csv 中 map_hash 是 v22_fog.maps.map_hashes 的坐标与需求合并摘要。k 为簇内节点数。scenes.csv 逐节点列出边、格距、沿边位置、内缩量、坐标（m）和公开前的仿真需求（s），仅供造图和事后复核。节点编号从 1 起。
- steps、elapsed_s 为终局步数和仿真秒。reason、failure 为原终止与失败类型。found、done、full、win 分别为发现数、严格完成数、全采、严格全采安全返航。first_s 为第 20 个节点首次出现的窗口结束秒。query 是完整询问数，repeat_pct、coverage、service 为重复覆盖、图内覆盖及累计有效接收占总需求的百分数。rx_s、hover_s、overlap_s 为接收、悬停、可收时握手重叠秒数。distance_m 是实际航程。approach_m 和 approach_s 沿用 EpisodeAudit 的采集阶段净接近距离与时间。
- energy_kJ 为实耗，含实际起降，失败未执行的降落不虚扣。left_kJ 是最低余能（能量只减）。added_kJ 相对同图 A。radius 终点半径 m，speed 与 terminal_mps 都是终速 m/s。walls 为碰壁步数。holds 主动悬停步数，idle 其中无接收的步数，wait_rx_s 等待中收到的秒数。base_idle 为原路线结束后耗至超时的步数。lost_s 欠收秒，missed_ids 未完编号，cluster_done 簇内完成数，other_missed 簇外漏收数。
- public_step、strict_step 是公开与真实首次全采的步号。public_win、public_land_step 是平行核算的公开降落与首次发生步。mismatch_steps 与 max_gap_s 统计公开全采但严格未完的步数与其最大欠收秒。direct 是开始直返前已用步数，0 为未触发。slack、reserve_j 为触发时预留的步数和能量余量 J（另设 1 J 安全缓冲）。rejected 是未获直返预算或几何不可行次数。
- slow_steps、yaw_steps 是限速、微偏航模式步数。brake_n 重制停次数，brake_exits、brake_misses 是起始在圈未完、停车时圈外的节点次数及其中未完数。deviation_m 是跟踪器抽查的横向偏差，偏航峰值另看 geometry.csv。距离为 m，速度为 m/s。
- legacy.csv 为原图 A/B 子集。native-*.csv 由旧函数在隔离目录生成。regression.csv 的 exact_fields 是本机原函数与新驱动逐项相同字段数，archive_diff 是相对历史原件不同字段数，明细见 native_delta.csv。vs_B.csv 是各项相对同图 B 的有符号差。summary.csv 含逐组均值、样本标准差 sd_s/sd_kJ、最高耗能场景 worst、最低余能、失败名单和等待合计。delivered_per_MJ 为成功交付节点数除以全部实耗 MJ，approach_mps 按有效秒加权，node_pct 为采完比例。gates.csv 按未舍入均值判断。
- legacy.jsonl.gz 与 rest.jsonl.gz 各行是 [split,seed,group,轨迹]。pos 为从起点算起五位小数坐标，actions 是实际归一化速度指令，modes 是各步模式，events 为 [结束步号,从零起节点序号,真实剩余秒]，初值 demand。brakes 为 [起始已用步数,初速,停车位移,在圈未完数,出圈数,出圈未完数]。first_attempt 是首次对历史 CSV 停查的重复证据，不参与统计。geometry.csv 核对航点、偏航峰值、回线残差和制动。replay.csv 按动作重建每轴最大位置误差、找齐时刻和碰壁。
