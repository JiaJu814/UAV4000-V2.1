"""Render the E137 offline dashboard from audited CSVs and sparse service events."""
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .audit137 import OUT, read, traces, GROUPS, SPLITS

LABELS = dict(dev="开发图",old="E105 原压力",random="随机聚簇")


def chart(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    cn = FontProperties(fname=font) if font.exists() else FontProperties(family="sans-serif")
    fig, panels = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for panel,(s,label) in zip(panels,LABELS.items()):
        rows = [r for r in summary if r["split"]==s]
        n = int(rows[0]["n"])
        for j,r in enumerate(rows):
            value = int(r["win"])
            panel.barh(j,value,color=("#597184" if j<3 else "#008573"),height=.6)
            panel.text(value+.02*n,j,f"{value}/{n}",va="center",fontsize=10)
        panel.set_yticks(range(6),GROUPS,fontproperties=cn)
        panel.set_xlim(0,1.25*n)
        panel.set_xticks([0,n//2,n])
        panel.invert_yaxis()
        panel.set_title(label,fontproperties=cn,fontsize=14)
        panel.spines[["top","right","left"]].set_visible(False)
    fig.suptitle("V2.3-E137   |   规则组严格安全全采返航数   ·   summary.csv",fontproperties=cn,fontsize=16)
    for ext in ("png","svg"):
        fig.savefig(OUT/f"success.{ext}",dpi=220)
    plt.close(fig)


def display(v):
    try:
        return f"{float(v):.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return v or "NA"


def table(items, headers):
    names = list(headers)
    head = "".join(f"<th>{escape(headers[k])}</th>" for k in names)
    rows = "".join("<tr>"+"".join(f"<td>{escape(display(r[k]))}</td>" for k in names)+"</tr>" for r in items)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"


def dashboard():
    rows,summary,gates = [read(OUT/f"{n}.csv") for n in ("pairs","summary","gates")]
    chart(summary)
    head = dict(group="规则",n="图数",win="成功",full="全采",node_pct="采完 %",service_pct="服务 %",
                delivered_per_MJ="节点/MJ",approach_mps="净接近 m/s",first_s="找齐 s",elapsed_s="用时 s",
                energy_kJ="能耗 kJ",left_min="最低余电 kJ",holds="等待步",timeouts="超时")
    detail = "".join("<h3>"+label+"</h3>"+table([r for r in summary if r["split"]==s],head)
                     for s,label in LABELS.items())
    tracks = {}
    for s,i,g,t in traces():
        tracks[str(i)+"/"+g] = [t["pos"],t["xy"],t["demand"],t["events"],t["modes"]]
    assert len(tracks)==len(rows)==540
    html = (Path(__file__).with_name("viewer137.html").read_text(encoding="utf8")
            .replace("@@GATES@@",table(gates,dict(name="门禁",value="实测",op="条件",target="阈值",result="结论")))
            .replace("@@TABLES@@",detail).replace("@@DATA@@",json.dumps([rows,tracks],ensure_ascii=False,separators=(",",":"))))
    (OUT/"report.html").write_text(html,encoding="utf8")


def pack():
    bundle = OUT/"V2.3-E137_precheck.zip"
    with ZipFile(bundle,"w",ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.suffix != ".zip":
                z.write(p,p.name)
        for p in sorted(Path("v23_fog").glob("*137.*")):
            z.write(p,str(p))
    with ZipFile(bundle) as z:
        assert z.testzip() is None
        assert {"report.md","plan.md","config.yaml","report.html","pairs.csv","success.svg","success.png"} <= set(z.namelist())
        print("ZIP OK",len(z.namelist()),bundle.stat().st_size)


if __name__ == "__main__":
    dashboard()
    if (OUT/"report.md").exists():
        pack()
