"""Combined radio and missed-contact review. Use the existing E37–41 viewer."""
from .review41 import DEST, Path, OUT, plt, csv, base64, zipfile, shutil
import statistics

TARGET=DEST.parent/"V2.3_E37-E45"


def build():
    TARGET.mkdir(exist_ok=True)
    for p in DEST.iterdir():
        if p.suffix in {".csv",".md",".png",".svg",".npz",".txt",".yaml",".json"}:
            shutil.copyfile(p,TARGET/p.name)
    values={}
    for i in range(42,46):
        d,=OUT.parent.glob(f"E{i}_*")
        for name in ("plan.md","report.md","pairs.csv","tests.txt","config.yaml","report.html"):
            p=d/name
            (TARGET/f"E{i}_{name}").write_text(p.read_text(encoding="utf-8-sig"),encoding="utf-8-sig")
        with (d/"pairs.csv").open(encoding="utf-8-sig") as f:
            values[i]=list(csv.DictReader(f))
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    sums=[]
    for n,arm in enumerate(("independent","persistent")):
        label=("独立","持续")[n]
        color=("#146ba4","#c34210")[n]
        pending=[sum(int(r[f"p{j}"]) for r in values[44] if r["arm"]==arm) for j in range(1,5)]
        lost=[float(r["distance"]) for r in values[45] if r["arm"]==arm and not int(r["found"])]
        assert len(lost)==[615,609][n] and min(lost)>600
        hits=[]
        for sigma in ("0","2","5"):
            rows=[r for r in values[42]+values[43] if r["arm"]==arm and r["sigma"]==sigma and r["error"]]
            assert len(rows)==371
            hits.append(sum(int(r["close"]) for r in rows))
            sums.append((arm,42,sigma,len(rows),hits[-1],*pending,len(lost),statistics.median(lost)))
        ax[0].plot([0,2,5],hits,"o-",color=color,label=label)
        ax[1].bar([i-.17+.34*n for i in range(1,5)],pending,width=.34,color=color,label=label)
        ax[2].plot(sorted(lost),[(i+1)/len(lost) for i in range(len(lost))],color=color,label=label)
    ax[2].axvline(600,color="grey",ls=":")
    for axis,title,x in zip(ax,["百米内定位命中 / 371","仍需服务且有后续决策","未发现节点累计比例"],["测量噪声标准差 dB","应答序号","到航线最近距离 m"]):
        axis.set_title(title)
        axis.set_xlabel(x)
        axis.legend()
        axis.grid(alpha=.15)
    for ext in ("png","svg"):
        fig.savefig(TARGET/f"radio.{ext}",dpi=220)
    with (TARGET/"radio.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow("arm,seed,sigma_db,valid,within100,p1,p2,p3,p4,missed,median_m".split(","))
        w.writerows(sums)
    img=base64.b64encode((TARGET/"radio.png").read_bytes()).decode()
    html=(DEST/"report.html").read_text(encoding="utf8").replace("E37–41","E37–45")
    extra="""<section><h2>为什么没采完？</h2><p>1225 个未完成机会里，1224 个从未进入 600 米范围，另一个在首次应答当步离开。仅对这两组固定航线成立。满四条历史的 742 个机会均已完成接收。下图为固定动作离线诊断，重复的节点不是独立试验。</p><img alt="定位误差、可用控制机会、未发现节点距离" src="data:image/png;base64,"""+img+'"></section>'
    (TARGET/"report.html").write_text(html.replace("<section><h2>同图回放",extra+"<section><h2>同图回放"),encoding="utf8")
    with (TARGET/"README.md").open("a",encoding="utf8") as f:
        f.write("\n另含 E42–45。按编号打开 report.html 后缀的交互表。radio.csv 记录探索组、训练种子、噪声、有效数、百米内命中、四次待服务数、未发现数和最近距离中位数。待服务与未发现固定，不可跨噪声累加。逐节点字段说明见对应报告。以本机 E41 包为基础执行 python -B -m v23_fog.review45。\n")
    archive=TARGET.parent/(TARGET.name+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in TARGET.iterdir():
            if p.suffix in {".csv",".md",".png",".svg",".npz",".txt",".yaml",".json",".html"}:
                z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and "report.html" in z.namelist()
        print(len(z.namelist()),archive.stat().st_size)


if __name__=="__main__":
    build()

