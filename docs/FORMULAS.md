# UAV4000 数学模型与推导

[项目入口](../README.md) · [实验档案](experiments/README.md) · [运行交接](../HANDOFF.md)

**基准代码 [9a3c22d](https://github.com/JiaJu814/uav_dqn/tree/9a3c22d)，V2.1 尚无目标机验证结果。** 下列 F 编号供报告长期引用。历史、已实现、待验证方案和远期假设分开记录。公式表达仿真假设，不能视作 DJI 实测。

|编号|范围|对应代码或状态|
|---|---|---|
|F01–F02|地图、观测、旧版|[uav92](../uav92)、[observation](../uav_cont/observation.py)|
|F03–F06|运动、接触、服务|[geometry](../uav_cont/geometry.py)、[环境](../uav_cont/uav_env.py)|
|F07–F09|电池、奖励、评价|[energy](../uav_cont/energy.py)、[reward](../uav_cont/reward.py)、[evaluate](../uav_cont/evaluate.py)|
|F10–F13|共享资源、窗口、调度、距离信道|Q4–Q6 研究计划，尚未实现|
|F14–F16|探索、三维、学习目标|候选扩展与既有算法说明|

统一单位为 m、s、m/s、m/s²、W、J、bit、Hz。向量位置 $\mathbf q$，目标 $\mathbf w_i$，水平通信半径 $R_i$，节点数 $N=20$。需求 $T_i$ 和剩余 $\tau_i$ 均以独占满速链路的等效秒计，实际接触秒、已分配秒、等效服务秒应分别记录。

## F01　地图、排序与方向

旧网格每轴有 $G$ 个位置，格距 50 m，跨度 $(G-1)50$ m。历史 $G=92$ 对应 4550 m，V1.0 的 $G=81$ 对应 4000 m。旧版四邻接运动，节点判定用终点欧氏距离。旧版返航估计为

$$
E_{\rm home}^{grid}=(|x_g|+|y_g|)E_{\rm step}+E_{\rm land}.
$$

V1.0 使用未采节点曼哈顿距离排序，方向为 $(\mathrm{sign}(\Delta x),\mathrm{sign}(\Delta y))$。更早的 64 维实验没有两个方向分量。连续版以米为单位，$\mathbf q\in[0,4000]^2$，在连续坐标采样或使用 grid_aligned 映射原网格。基地在原点，通信半径取 10、50、75、100 m。10 m 与旧 0 m 不是相同条件。

$$
d_i=\|\mathbf w_i-\mathbf q\|_2,\quad
j=\arg\min_{i:\tau_i>0}d_i,\quad
\mathbf g=\frac{\mathbf w_j-\mathbf q}{d_j}.
$$

稳定排序，同距保留原 ID，全部完成则目标改为基地，距离为零时方向取零向量。已完成节点相对坐标清零并排到最后。

## F02　全观测与特征缩放

V2.1 的 68 维依序为位置/4000（2）、非负剩余任务能量与返航估计各除以任务预算（2）、排序后的相对位置/4000（40）、对应 $\tau_i/5$（20）、目标方向（2）、当前速度/20（2）。V2.0 用二值标记且没有速度。全观测在此指所有未完成节点位置与需求均可读，有限时域的剩余步数并未显式输入。

若 20 组节点特征具有相同平均平方范数 $m$，拼接后期望平方范数为 $20m$。缩放后为 $20m/20=m$。这解释尺度设计，不证明训练优势。

$$
x'_k=\begin{cases}x_k/\sqrt{20}&4\le k<64\\ x_k&\text{otherwise}\end{cases}
$$

零起始索引。回放保存原值，每次前向只缩放一次。[网络实现](../uav_cont/agents/networks.py)。

## F03　连续运动与时间尺度

动作先逐分量截到 $[-1,1]$ 得到 $\mathbf u$，再映射到速度圆盘。控制周期 $\Delta=2.5$，最大速度 $V=20$，加减速模长 $a_0=2$。令

$$
\mathbf v_d=V\frac{\mathbf u}{\max(1,\|\mathbf u\|)},\quad
\Delta\mathbf v=\mathbf v_d-\mathbf v_0,\quad
t_a=\|\Delta\mathbf v\|/a_0,\quad
\mathbf a=\Delta\mathbf v/t_a .
$$

速度差为零时取 $\mathbf a=\mathbf 0$。对步内 $0\le t\le\Delta$，置 $u=\min(t,t_a)$，对速度积分得到

$$
\mathbf v(t)=\mathbf v_0+\mathbf a u,\qquad
\mathbf q(t)=\mathbf q_0+\mathbf v_0u+\tfrac12\mathbf a u^2+\mathbf v_d(t-u).
$$

直线制动由 $v_f^2=v^2-2a_0d$ 得 $t_b=v/a_0,\ d_b=v^2/(2a_0)$。20 m/s 时需 10 s、100 m。从静止加速 2.5 s 末速 5 m/s，移动 6.25 m。由 +20 变为 −20 m/s 需 20 s。

每步切成最多 0.1 s 的子段，到达目标速度时再切开。恒加速弧与弦的偏差为 $\|\mathbf a\|s(h-s)/2$，在 $s=h/2$ 最大，即 $a_0h^2/8=0.0025$ m。仅限未裁剪段，擦边时不能由位置误差直接推出时长误差。每组 4 万控制步通常对应至少 100 万子段，不增加 RL 样本条数。边界硬裁剪是仿真近似。

## F04　圆内接触时间

可用性 $C_i(t)=\mathbf1[\|\mathbf q(t)-\mathbf w_i\|\le R_i]$。直线与圆心垂距 $d<R$，半弦长由勾股定理得 $\sqrt{R^2-d^2}$。匀速完整穿越、独占信道时

$$
L=2\sqrt{R^2-d^2},\quad T_{\rm contact}=L/v,\quad
v_{\max,\rm collect}=L/\tau_i.
$$

例如 $R=10,d=0,v=20$，只能接触 1 s。需求 3.5 s 时完成 28.57%，余 2.5 s。一次贯穿需 $v\le 5.714$ m/s。减速、换路径、悬停、以后再来均有可能，环境不强制悬停。

对时长 $h$ 的有限弦段，令 $\mathbf p(\lambda)=\mathbf p_0+\lambda\mathbf l$，$\mathbf l=\mathbf p_1-\mathbf p_0$。最短距离对应

$$
\lambda_*=\mathrm{clip}\left(\frac{(\mathbf w_i-\mathbf p_0)\cdot\mathbf l}{\|\mathbf l\|^2},0,1\right).
$$

V2.0 接触即完成。V2.1 代入圆方程，令 $\mathbf r=\mathbf p_0-\mathbf w_i$，$A=\mathbf l\cdot\mathbf l$，$B=\mathbf r\cdot\mathbf l$，$C=\mathbf r\cdot\mathbf r-R_i^2$，求解 $A\lambda^2+2B\lambda+C\le0$。

$$
\lambda_\pm=\frac{-B\pm\sqrt{B^2-AC}}{A},\quad
t_{\rm in}=h\max(0,\min(1,\lambda_+)-\max(0,\lambda_-)).
$$

无实根贡献零，运动相切贡献零，静止时圆内含边界贡献 $h$，圆外为零。合并所有进入、离开事件后在每个区间分配资源。

## F05　采集进度与续传

每张地图独立生成 $T_i\sim U(2,5)$，固定到回合结束。独立随机流种子为 [地图种子, 210]，重访不重抽。期望每节点 3.5 s，20 点合计 70 个满速服务秒。V2.1 单链路，$a_i\in\{0,1\}$，$a_i\le C_i$，$\sum_i a_i\le1$。剩余最少者优先，同值按 ID，完成时剩余时间立刻转给下一点。

$$
\tau_i(0)=T_i,\quad \tau_i(t+\Delta)=\max\left(0,\tau_i(t)-\int_t^{t+\Delta}C_i(s)a_i(s)\,ds\right),\qquad
\eta_i=1-\tau_i/T_i.
$$

离开保留进度，重连无开销，$\tau_i=0$ 才算完整节点。两点需求 2、4 s，均在圆内 2.5 s 时余 0、3.5 s。续传指同一回合内的数据进度，与训练断点无关。当前实现已有续传，单独对照留待后续。

## F06　通信窗口与刹车自检

若当前在圆内，令 $\mathbf r=\mathbf q-\mathbf w_i$，解 $\|\mathbf r+\mathbf v t\|^2=R_i^2$ 取非负离开根：

$$
W_i=\frac{-\mathbf r\cdot\mathbf v+\sqrt{(\mathbf r\cdot\mathbf v)^2+\|\mathbf v\|^2(R_i^2-\|\mathbf r\|^2)}}{\|\mathbf v\|^2}.
$$

这是待实现的匀速预测。悬停时取有限预测时域，加速时可按 F03 和 F04 预测当前命令下的接触，禁止读取未来策略动作。当前命令以外的预测须声明延拓假设。若剩余需求大于预测窗口，独占也不能一次收完，策略仍可改变速度或方向。Greedy 预留一控制周期和制动距离，由 $v\Delta+v^2/(2a_0)\le d$ 得 $v\le\sqrt{(a_0\Delta)^2+2a_0d}-a_0\Delta$，属于接近速度启发式。

## F07　旋翼功率、电池与返航

[Zeng、Xu、Zhang，式 (6)](https://arxiv.org/pdf/1804.02238) 的稳态功率包含桨叶型阻、诱导和机身寄生阻力。当前代码将 $\tfrac12 d_0\rho sA$ 合为系数 $c$。

$$
P(v)=P_0(1+3v^2/U_{\rm tip}^2)+P_i\left(\sqrt{1+v^4/(4v_0^4)}-v^2/(2v_0^2)\right)^{1/2}+cv^3.
$$

取 $U_{\rm tip}=120,v_0=4.03,P_0=0.45P_h,P_i=0.55P_h$，记前两项之和为 $f(v)$，则 $c=\max(0,(P_{20}-f(20))/20^3)$。$P(0)=P_h$，无独立加速功率项。额定电量 $E_0=3600E_{\rm Wh}$，平均悬停功率估算 $P_h=E_0/(60t_{\rm min})$。标准电池与悬停时间见 [M4E](https://enterprise.dji.com/matrice-4-series/specs) 和 [M3E](https://enterprise.dji.com/mavic-3-enterprise/specs)。20 m/s 端点沿用项目设定。

|机型|Wh / 悬停 min|额定 J|任务预算 J|起飞 / 降落 J|悬停 / 20 m/s 功率 W|
|---|---|---:|---:|---|---|
|M4E|99.5 / 42|358200|286560|710.7143 / 888.3929|142.1429 / 215.05|
|M3E|77 / 38|277200|221760|759.8684 / 1013.1579|121.5789 / 184.40|

旧版步耗为 $2.5P_{20}$，每点另扣 $2(P_h+0.5)$。V2.1 按弦段速度积分，停留已算悬停。$P_{\rm rx}=0.5$ W 为假设，非厂家测量。70 s 对应 35 J 增量。

$$
E_{\rm step}\approx\sum_j h_jP(\|\Delta\mathbf q_j\|/h_j)+P_{\rm rx}t_{\rm rx},\quad
E_{\rm rem}=0.8E_0-E_{\rm takeoff}-\sum_t E_{\rm step,t}-I_{\rm land}E_{\rm land}.
$$

平飞时间 $L/v$，所需能量 $LP(v)/v$。续航最大对应最小 $P(v)$，航程最大对应最小 $P(v)/v$，最快完成则在采齐和预算约束下最小化实际经过时间。飞行中接收不重复加时间。

$$
E_{\rm ret}=\max(0,\|\mathbf q\|-20)\min_{v\in\mathcal V} P(v)/v+E_{\rm land},\quad
E_{\rm margin}=E_{\rm rem}-E_{\rm ret}.
$$

默认速度采样 1 至 20 m/s 共 191 点。未计刹车、转向与障碍，非安全保证。到达半径 20 m 内且全采才结算降落，结算后非负方为成功。最多 600 步即 1500 s 控制时间，不含起降；能量按整步结算，末步可能超预算。

## F08　奖励

令 $k$ 为本步新完成数，$d_0,d_1$ 为到步前最近未完成目标（已全采则基地）的前后欧氏距离，$I_w$ 为越界标记。终端项成功 +150、失败或超步 −100、其他 0。

$$
r=20k-0.001E_{\rm step}+0.2(d_0-d_1)/50-2I_w+r_{\rm terminal}.
$$

起降不重复加入步耗奖励。未设置人工反循环惩罚。旧网格距离塑形按格计算。迷雾阶段不得通过最近目标、排序或塑形泄露未发现位置。

## F09　报告指标与统计单位

对 $M$ 次验证、成功标记 $s_m$、采齐点数 $n_m$、单回合能耗 $E_m$（含失败，单位 J）、总步数 $H_m$：

$$
p_s=\frac{\sum s_m}{M},\quad p_c=\frac{\sum n_m}{20M},\quad
Y=\frac{20\sum s_m}{10^{-6}\sum E_m},\quad
Y_{\rm raw}=\frac{\sum n_m}{10^{-6}\sum E_m}.
$$

前两个乘 100 报百分数。$Y$ 只算全采返航交付，$Y_{\rm raw}$ 算已采节点，单位节点/MJ。V2.1 部分进度 $1-\sum_i\tau_i/\sum_i T_i$ 按需求加权，不能替代完整采集率。单链路应满足 $\sum_i(T_i-\tau_i)=t_{\rm rx}\le t_{\rm elapsed}$，允许浮点误差。

历史离散回合令 $c_{mt}$ 表示位置及已采集集合与两步前相同，含撞墙停留。$L_m$ 为最长连续触发次数。

$$
p_{\rm cycle}=\frac{\sum_{m,t}c_{mt}}{\sum_m(H_m-1)},\qquad
p_{\rm stuck}=\frac{\sum_m\mathbf1[L_m\ge8]}{M}.
$$

连续版尚无等价诊断。后续需定义空间容差和无进展时间，排除有效悬停。共同成功路径取同机型、同半径、所有方法与种子都成功的地图交集，在交集上平均各自路径长度。交集为空记 NA。每个种子先对条件等权，再算跨种子均值及样本标准差 $s=\sqrt{\sum_j(x_j-\bar x)^2/(n-1)}$。重复地图不能当作独立地图。

## F10　有限并行与共享资源 A（已选路线，未实现）

节点选择、资源分配和速率模型是三个不同决策。基线 $K=1$，建议主对照 $K=2$，扩展 $K=4$ 待确认。每个接触事件选择剩余需求最短的至多 K 个可用节点，同值按 ID。总带宽固定。设 $b_i=B_i/B_{\rm total}$。

$$
a_i\in\{0,1\},\quad a_i\le C_i\mathbf1[\tau_i>0],\quad
\sum_i a_i\le K,\quad 0\le b_i\le a_i,\quad\sum_i b_i\le1.
$$

先用距离无关的满速净速率 $R_0$，带宽份额线性缩放速率，$R_i=b_iR_0$。令 $D_i=R_0T_i$，积分传输量再除以 $R_0$ 得

$$
\tau_i(t+\Delta)=\max(0,\tau_i(t)-\int_t^{t+\Delta}b_i(s)C_i(s)\,ds).
$$

任务完成后即刻释放资源。守恒式 $\sum_i\Delta\tau_i^{\rm served}\le\Delta$。静止、同窗、零开销、链路满载时总时长为 $\sum T_i$，分时和共享均如此。2 s 与 4 s 的两点都需要 6 s。旧讨论中独立通道下 2、3、4、5 s 双通道最短 7 s，固定共享资源下至少 14 s，不能混用。多链路接收电耗待定，必须区分整机忙时和各链路活动时间。

## F11　数学分配规则与截止时间（候选实现）

给定选中集合，平均分配 $b_i=1/|S|$。对比启发式 $b_i=w_i/\sum_{j\in S}w_j$，可取以下权重（$\epsilon$ 仅用于除零保护）。

- 短任务倾斜 $w_i=1/(\tau_i+\epsilon)$。
- 早离开倾斜 $w_i=1/(W_i+\epsilon)$。
- 紧迫度 $w_i=\tau_i/(W_i+\epsilon)$。因 $b_iW_i\ge\tau_i$，所需平均份额为 $\tau_i/W_i$，大于 1 则按预测轨迹一次不可完成。归一化不能保证截止时间。

按 $W_1\le\cdots\le W_K$ 重排已接入任务。若全部此刻可用、到各自截止时间前一直可用、允许抢占且切换无开销、总速率固定，则前 k 个任务必须在 $W_k$ 内完成。按最早截止时间依次满速处理时，第 k 项完成时刻恰为累计需求，故下式也充分：

$$
\forall k:\quad \sum_{j=1}^{k}\tau_j\le W_k .
$$

仅对当前集合和预测窗口成立，不保证后来的新节点、SRTF 未选节点或真实改向后仍可行。可行性证明允许某些份额为零，若要求所有激活节点同时获得正的最低份额，需重新建约束。

例：需求 (2,4)，窗口 (3,10)。紧迫度归一化给首点 62.5%，3 s 内只完成 1.875 s。可改为前三秒按 2/3 与 1/3 分，后三秒第二点独占。需求 (3,4)，窗口 (4,5) 时 $7>5$，必须改变轨迹、延期或放弃一次收齐。

### 一种可复现的动态分配候选，尚未选定为唯一解

设 $W_0=0$，在每个区间 $j$ 定义服务秒数 $x_{ij}$，令 $h_j=W_j-W_{j-1}$。只保留正时长区间。

$$
x_{ij}\ge0,\quad x_{ij}=0\ (j>i),\quad
\sum_i x_{ij}\le h_j,\quad\sum_j x_{ij}=\tau_i,\quad b_{ij}=x_{ij}/h_j .
$$

可行时在这些约束下最小化 $\sum_{ij}h_j(b_{ij}-b_{ij}^{\rm equal})^2$，其中均分参考只覆盖未到期者。不可行时记录缺口，以 EDF 作为透明回退基线。只执行至下一次控制、进出圈或完成事件，再重新求解。此二次规划是建议，未写进训练。公平比较须补单链路 EDF，避免把调度收益误记成并行收益。

## F12　距离相关模型 B（A 验证之后）

先固定与 A 一致的文件大小 $D_i=R_0T_i$，改为按实际 bit 积分，不再直接累计墙钟秒。二维固定高度 H、天线高度 $h_i$ 时斜距 $d=\sqrt{\|\mathbf q-\mathbf w_i\|^2+(H-h_i)^2}$。若仍用水平通信圆，明确它只作接入门限。

$$
PL=20\log_{10}(4\pi f_cd/c)+\eta,\qquad
g_i=10^{(G_t+G_r-PL)/10}.
$$

损耗和增益用 dB，天线增益用 dBi。若 $P_i$ 为固定发射功率 W，$N_0$ 为含噪声系数的噪声谱密度 W/Hz，正交无干扰，带宽为 Hz，则当 $B_i>0$：

$$
\gamma_i=\frac{P_i g_i}{N_0B_i},\quad
R_i=B_i\log_2(1+\gamma_i),\qquad D_i^{left}(t+\Delta)=\left[D_i^{left}(t)-\int_t^{t+\Delta}C_i(s)R_i(s)\,ds\right]_+ .
$$

零带宽取零速率。若按 dBm 计算，$P_r=P_t+G_t+G_r-PL$，$\gamma=10^{(P_r-N)/10}$，N 是相应带宽内总噪声。香农上限不等于净速率。固定功率下速率对带宽非线性，F11 的线性可行性推导不再直接适用。需明确功率、参考速率、频段、协议效率与带宽来源。

## F13　调度控制与比较

先由数学规则分配带宽，后续 RL 联合输出。双连接可用 $(u_x,u_y,\alpha)$，$0\le\alpha\le1$，带宽比例 $(\alpha,1-\alpha)$，单节点独占，无节点空闲。多节点仅对合法集合归一化 $b_i=\exp(z_i)/\sum_{j\in S}\exp(z_j)$。不可用节点不参加分配。环境每次重新排序时必须保留稳定 ID，定义份额如何映射。仅为方案，不改现有二维动作。

## F14　探索与地图分布（推迟）

正方形面积 $A=L^2$，均匀独立点，发现面积 $A_s$。期望可见数 $NA_s/A$，一个都看不到的概率 $(1-A_s/A)^N$。内区 $A_s=\pi R_s^2$，角点约为四分之一，未计基地排除区。两等半径圆重叠要求中心距离低于 $2R$，忽略边界时预计重叠对数

$$
\mathbb E[M]\approx \frac{N(N-1)}2\frac{\pi(2R)^2}{A}.
$$

4 km、20 点、100 m 时约 1.49 对，不代表实际同时可服务的次数。建议记录多点可服务时间占比，另设聚簇图，保持总节点数不变。

先单机迷雾，主动询问 B 获得 ID、位置与需求，再 C 仅测信号。与 Q6 信道 A/B 的字母独立。历史覆盖候选奖励 $\Delta A_{\rm known}/A$，仅首次发现计奖。发现率 $N_{\rm found}/N$，发现后完成率 $N_{\rm done}/N_{\rm found}$，分母零记 NA。公平性可用 $J=(\sum_i x_i)^2/(N\sum_i x_i^2)$，$x_i$ 为完成比例，全零记 NA。状态新鲜度 $\mathrm{AoI}_i(t)=t-u_i(t)$，$u_i$ 是接收端最近有效状态的生成时刻，与最近一次位置观测时间分开。双机共享、移动目标尚未进入当前训练。

## F15　三维与返航扩展（推迟）

垂直俯视平地的对角覆盖半径 $H\tan(\mathrm{FOV}_{diag}/2)$，不是识别距离。视线是否穿楼决定 F12 的 LoS/NLoS 附加损耗。剖面上距地面节点 x 处高度为 $h_i+(H-h_i)x/D$，若天线高 2 m、屋檐距 80 m、楼高 40 m、水平总距 200 m，越过屋檐需 $H>97$ m。通信求交与运动线段避障分开。三维斜距用三轴欧氏范数，垂直动作 $\Delta z=v_z\Delta t$，上升、下降需单独标定功率。障碍条件下的返航候选成本为 $\min_\pi\sum_{e\in\pi}E(e)+E_{\rm land}$，全局地图可见性须单独披露。

## F16　学习规则索引

历史 DQN 目标 $y=r+\gamma(1-d)\max_a Q_{\rm target}(s',a)$，DoubleDQN 改用在线网络选动作、目标网络估值。Dueling 合并 $Q=V+A-\mathrm{mean}_a A$。历史三种 Q 学习的探索概率按 $\max(0.05,1-0.95t/200000)$ 衰减，V1.0 以 8 步为块选择探索模式。PPO 不使用该机制。

PPO 比率 $\rho=\exp(\log\pi_\theta(a|s)-\log\pi_{\rm old}(a|s))$，最大化 $\mathbb E[\min(\rho\hat A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)\hat A)]$。V2.1 用裁剪前同一高斯动作算两次概率，执行端再限制速度。SAC 最大化 $\mathbb E\sum_t\gamma^t(r_t+\alpha\mathcal H(\pi(\cdot|s_t)))$，熵系数与带宽分配比例独立。算法实现见 [agents](../uav_cont/agents)。

## 维护记录

- 2026-12-18 · V2.1 文档补录。历史结果引用 F09。有限并行、距离信道、探索和三维均无本轮实测。
- 每次公式或代码迭代，在此追加日期、提交、公式编号、旧式与新式、参数单位、影响范围、数值自检与对应实验链接。未运行写待验证。保留旧编号便于复现。
