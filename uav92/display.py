"""Human-readable progress and reproducible final evaluation tracks."""
import csv
import time
from pathlib import Path

import numpy as np

from .config import GRID_SIZE, N_TARGETS, STEP_M


class Progress:
    def __init__(self, folder, cfg, start):
        self.path = folder / "progress.log"
        self.cfg = cfg
        self.start = start
        self.clock = time.monotonic()
        self.loss = None
        self.reward = 0.
        self.episodes = 0
        self.partial = start > 0

    def write(self, text):
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf8") as file:
            print(line, file=file)

    def step(self, state, info, reward, done):
        self.reward += reward
        step = state["step"]
        if done or step % min(1000, self.cfg.eval_every) == 0:
            elapsed = max(time.monotonic() - self.clock, 1e-6)
            rate = (step - self.start) / elapsed
            status = "成功" if info["success"] else ("结束" if done else "进行中")
            loss = "暂无" if self.loss is None else f"{self.loss:.5g}"
            self.write(f"训练 {step}/{self.cfg.steps} ({step/self.cfg.steps:.1%}) "
                       f"本次回合 {self.episodes+1} {status} 飞行 {info['steps']} 步 "
                       f"采集 {info['collected_nodes']}/{N_TARGETS} "
                       f"{'续跑段' if self.partial else '回合'}奖励 {self.reward:.2f} "
                       f"任务余额 {info['energy_rem_J']:.2f} J 电量 {info['battery_remaining_pct']:.3f}% "
                       f"更新 {state['updates']} 最近损失 {loss} 平均 {rate:.1f} 步/s")
        if done:
            self.episodes += 1
            self.reward = 0.
            self.partial = False

    def update(self, state, loss):
        self.loss = loss
        self.write(f"PPO 批次完成 环境步 {state['step']} 累计梯度更新 {state['updates']} "
                   f"末批损失 {loss:.5g}")


class Tracks:
    def __init__(self, folder, ids, algorithm, seed):
        self.root = Path(folder) / "trajectories"
        self.root.mkdir(exist_ok=True)
        self.ids = ids
        self.algorithm = algorithm
        self.seed = seed

    def begin(self, index, env, info):
        self.name = f"map_{self.ids[index]}"
        self.rows = []
        self.add(env, info, None, 0., env.mask)

    def add(self, env, info, action, reward, previous):
        x, y = env.pos
        collected = np.flatnonzero(previous != env.mask)
        self.rows.append(dict(step=info["steps"], x=x, y=y, x_m=x*STEP_M, y_m=y*STEP_M,
                              action=action, hit_wall=info.get("hit_wall", False),
                              new_ids=" ".join(map(str, collected)), collected=info["collected_nodes"],
                              reward=reward, task_remaining_J=info["energy_rem_J"],
                              battery_J=info["battery_remaining_J"],
                              battery_pct=info["battery_remaining_pct"]))

    def finish(self, env, info, truncated):
        prefix = self.root / self.name
        with prefix.with_suffix(".csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        np.savetxt(self.root / (self.name + "_targets.csv"),
                   np.column_stack((np.arange(len(env.mask)), env.targets, 1-env.mask)),
                   delimiter=",", header="id,x,y,collected", comments="", fmt="%d")
        self.draw(prefix.with_suffix(".png"), env, info, truncated)

    def draw(self, path, env, info, truncated):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import LineCollection
        from matplotlib.font_manager import FontProperties
        from matplotlib.ticker import PercentFormatter
        font = Path("C:/Windows/Fonts/msyh.ttc")
        cn = FontProperties(fname=str(font)) if font.exists() else FontProperties()
        def label(zh, en):
            return zh if font.exists() else en
        fig = Figure(figsize=(10.8, 6.6), dpi=120, facecolor="#f5f8fa")
        FigureCanvasAgg(fig)
        ax = fig.add_axes([.075,.13,.49,.78])
        side = fig.add_axes([.64,.19,.32,.26])
        dark = "#15344a"
        def text(x, y, value, size=12, color=dark):
            fig.text(x,y,value,fontsize=size,color=color,fontproperties=cn)
        xy = np.array([(r["x_m"],r["y_m"]) for r in self.rows])
        line = LineCollection(np.stack((xy[:-1], xy[1:]),axis=1), cmap="viridis",
                              linewidths=2.2, zorder=2)
        line.set_array(np.linspace(0,.85,len(xy)-1))
        line.set_clim(0,1)
        ax.add_collection(line)
        for flag, color, desc in [(0,"#008378",label("已采","Collected")),
                                  (1,"#bd5935",label("未采","Missed"))]:
            pts = env.targets[env.mask == flag] * STEP_M
            ax.scatter(*pts.T,s=46,c=color,edgecolors="white",label=desc,zorder=3)
        ax.scatter(0,0,s=185,c=dark,marker="*",label=label("基地","Base"),zorder=5)
        ax.scatter(*xy[-1],s=210,facecolors="none",edgecolors="#d14350",lw=2,
                   label=label("终点","End"),zorder=4)
        extent=(GRID_SIZE-1)*STEP_M
        margin=max(STEP_M*.4,extent*.03)
        lim=(-margin,extent+margin)
        ax.set(xlim=lim,ylim=lim,aspect="equal",xlabel="X (m)",ylabel="Y (m)")
        ax.set_xticks(np.linspace(0,extent,5))
        ax.set_yticks(np.linspace(0,extent,5))
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.102),ncol=4,
                  prop=cn,frameon=False,columnspacing=1.2,handletextpad=.25)
        for panel in (ax,side):
            panel.set_axisbelow(True)
            panel.grid(color="#e3eaf0")
            panel.tick_params(colors=dark,labelsize=9)
            for spine in panel.spines.values():
                spine.set_color("#c7d7e1")
        text(.075,.942,label("飞行轨迹   /   ","Flight path   /   ")+self.name,16)
        text(.64,.895,f"{env.spec.name}    /    {self.algorithm}",16)
        text(.64,.84,f"R = {env.radius} m     |     seed {self.seed}",11)
        text(.64,.80,f"{extent:g} m × {extent:g} m",10)
        status = (label("全采返航成功","Success") if info["success"] else
                  label("超时","Timeout") if truncated else label("任务预算耗尽","Budget exhausted"))
        text(.64,.755,status,16,"#008378" if info["success"] else "#bd5935")
        text(.64,.695,label("采集 ","Collected ")+f"{info['collected_nodes']}/{N_TARGETS}     "
             +label("步数 ","Steps ")+str(info["steps"]))
        text(.64,.635,label("剩余电量 ","Battery ")+f"{info['battery_remaining_pct']:.3f}%")
        text(.64,.575,label("任务余额 ","Budget ")+f"{info['energy_rem_J']:,.2f} J")
        text(.64,.48,label("电量变化","Battery history"),11)
        side.plot([r["battery_pct"] for r in self.rows],color="#147589",lw=2)
        side.axhline(100*env.spec.fixed_reserve_ratio,color="#bd5935",ls="--")
        side.yaxis.set_major_formatter(PercentFormatter(100))
        side.set(ylim=(0,105),xlim=(0,len(xy)-1),xlabel="Step")
        text(.64,.065,label("虚线为 20% 预留电量","Dashed line: 20% reserve"),10)
        fig.savefig(path)
        fig.clear()

