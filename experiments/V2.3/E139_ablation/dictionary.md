# E139 数据字典

CSV 使用 UTF-8 BOM。空格分隔的编号从 1 开始，轨迹事件的节点索引从 0 开始。空白为不适用或未发生。计分键为 split、seed、group，map_hash 对应全图坐标和需求。dev、old、random、fixture 分母为 50、20、20、8。old 的 seed 为原压力 k，fixture 为 CE/NE 名称。NE4 单步不进分母。各组配置与旧对照来源见 [计划](plan.md)。

- pairs.csv 保留 [E138 字段](../E138_repair/dictionary.md)。source=E138 表示复用，live 表示本轮实跑。win/full 为严格成功/全采，done 为严格完成数，found 为发现数。energy_kJ、left_kJ 为实际总耗、余能，elapsed_s、rx_s、lost_s 为仿真用时、已收、欠收秒。steps 为控制步数。public_step、strict_step 为首次公开、严格全采步。public_win 只作并行诊断。mismatch_steps 计公开完工但严格未完的步数，max_gap_s 是期间最大真实欠收。direct 为启动直返前已用步，零为未触发。short_lock 为旧锁，risk_lock 为新锁，recent_fast 为 L2/P3 首次公开全采的高速完成节点数，未启用或未全采记零。filtered 计活跃积压不足而排除的重停候选帧，exhausted 计等待已满的候选帧，均在二次预算检查前。discarded 是预览名义动作后切入限速的次数。新计数未用于冻结行，空值不代表已测。brake_n 和 max_leg_stops 为全程停次和单段峰值。holds 合计角点和直段主动等待。
- summary.csv 逐集逐组。n、win、full、direct、short、risk、locks 分别为图数、严格成功、全采、直返、短锁、风险锁和任一种锁的图数。mismatch 是失配步数之和。energy_kJ、elapsed_s 是全分母均值，sd_kJ、sd_s 为样本标准差，worst 为最高耗能图，failures 列所有失败。node_pct=100×Σdone/(20n)，service_pct 为逐图服务百分比的均值，delivered_per_MJ=20000×Σwin/Σenergy_kJ，approach_mps=Σapproach_m/Σapproach_s。first_s 仅在找齐图统计，分母 first_n。计数不混入单测或精度探针。
- vs_B.csv 是逐图差，contrasts.csv 的 delta 为逐图 group−ref 的算术平均。win 越大越好，耗能和用时越低越好，better/tie/worse 是改善/持平/变差图数，worst 是最不利差值对应首图。gates.csv 根据未舍入值判断。probes.csv 给出 NE4、R4/R5 的动作、段内停次、制动状态、前后游标及真实步末速度。
- geometry.csv、audit.txt 记录过角、偏航、制动和服务事件。runs.jsonl.gz 含 698 条 [图集,标识,组,轨迹]。另 380 条从 E137 的 legacy/rest 和 E138 的 runs 按组过滤。pos 从原点起保留五位小数米坐标，xy、demand 是诊断坐标与需求秒数。actions 为归一化速度目标，modes 为动作模式，events 为 [步,节点,余秒]。brakes 为 [制动前步,初速 m/s,距离 m,初始圈内未完数,滑出数,滑出未完数]。隐藏量仅用于驱动、诊断和离线核对。
- replay.csv 的 max_axis_error_m、energy_diff_J 为位置每轴最大绝对误差和重算减原计分的能量差。verify.txt 按动作重建首次发现并由服务事件反推同档时刻，列举部分节点，未重启控制器。tests.txt 中 live139 与 live 分别是新增与旧回归，不计入主表。local_only.txt 记录本机大文件字节数和 SHA-256。
