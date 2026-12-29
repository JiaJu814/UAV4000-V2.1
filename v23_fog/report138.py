"""Render the E138 offline dashboard from audited CSVs and sparse service events."""
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .audit138 import OUT, OLD, read, traces, GROUPS
from hashlib import sha256

LABELS = dict(dev="开发图",old="E105 原压力",random="随机聚簇", fixture="诊断夹具")


def chart(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    cn = FontProperties(fname=font) if font.exists() else FontProperties(family="sans-serif")
    fig, panels = plt.subplots(1,4,figsize=(16,4.5),layout="constrained")
    for panel,(s,label) in zip(panels,LABELS.items()):
        rows = [r for r in summary if r["split"]==s]
        n = int(rows[0]["n"])
        for j,r in enumerate(rows):
            value = int(r["win"])
            panel.barh(j,value,color=("#597184" if j<5 else "#008573"),height=.6)
            panel.text(value+.02*n,j,f"{value}/{n}",va="center",fontsize=10)
        panel.set_yticks(range(7),GROUPS,fontproperties=cn)
        panel.set_xlim(0,1.25*n)
        panel.set_xticks([0,n//2,n])
        panel.invert_yaxis()
        panel.set_title(label,fontproperties=cn,fontsize=14)
        panel.spines[["top","right","left"]].set_visible(False)
    fig.suptitle("V2.3-E138   |   规则组严格安全全采返航数   ·   summary.csv",fontproperties=cn,fontsize=16)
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
    passed = sum(r["result"] == "PASS" for r in gates)
    head = dict(group="规则",n="图数",win="成功",full="全采",node_pct="采完 %",service_pct="服务 %",
                delivered_per_MJ="节点/MJ",approach_mps="净接近 m/s",first_s="找齐 s",elapsed_s="用时 s",
                energy_kJ="能耗 kJ",left_min="最低余电 kJ",holds="等待步",timeouts="超时",sd_s="用时标准差 s",sd_kJ="能耗标准差 kJ",worst="最高耗能图",failures="失败图")
    detail = "".join("<h3>"+label+"</h3>"+table([r for r in summary if r["split"]==s],head)
                     for s,label in LABELS.items())
    fixtures = [r for r in rows if r["split"] == "fixture"]
    detail += "<h3>诊断逐图</h3>"+table(fixtures, dict(seed="夹具", group="组别", win="严格成功",
        public_win="公开成功", done="采完数", steps="步数", brake_n="重停", brake_misses="滑出未完",
        public_step="公开完工步", strict_step="严格完工步", direct="直返前步数", mismatch_steps="分歧步"))
    tracks = {}
    for s,i,g,t in traces():
        tracks[str(i)+"/"+g] = [t["pos"],t["xy"],t["demand"],t["events"],t["modes"]]
    assert len(tracks)==len(rows)==665
    html = (Path(__file__).with_name("viewer138.html").read_text(encoding="utf8")
            .replace("@@PASS@@",str(passed)).replace("@@GATES@@",table(gates,dict(name="门禁",value="实测",op="条件",target="阈值",result="结论")))
            .replace("@@TABLES@@",detail).replace("@@DATA@@",json.dumps([rows,tracks],ensure_ascii=False,separators=(",",":"))))
    (OUT/"report.html").write_text(html,encoding="utf8")


def pack():
    bundle = OUT/"V2.3-E138_repair.zip"
    with ZipFile(bundle,"w",ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.suffix != ".zip" and p.name != "local_only.txt":
                z.write(p,p.name)
        for p in sorted(Path("v23_fog").glob("*138.*")):
            z.write(p,str(p))
        for name in ("legacy.jsonl.gz", "rest.jsonl.gz", "pairs.csv", "scenes.csv", "summary.csv"):
            z.write(OLD/name, "E137_precheck/"+name)
    with ZipFile(bundle) as z:
        assert z.testzip() is None
        assert {"report.md","plan.md","config.yaml","report.html","pairs.csv","success.svg","success.png"} <= set(z.namelist())
        print("ZIP OK",len(z.namelist()),bundle.stat().st_size)
    with (OUT/"local_only.txt").open("w", encoding="utf8") as f:
        print("# E138 本地留存，相对本目录。ZIP 校验清单在包外。", file=f)
        print("# file\tsize_bytes\tsha256", file=f)
        for p in (OUT/"report.html", OUT/"runs.jsonl.gz", bundle):
            print(p.name, p.stat().st_size, sha256(p.read_bytes()).hexdigest(), sep="\t", file=f)


if __name__ == "__main__":
    import sys
    if "--pack" in sys.argv:
        pack()
    else:
        dashboard()
