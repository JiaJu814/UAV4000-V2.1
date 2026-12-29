"""Render the E139 offline dashboard from audited CSVs and sparse service events."""
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .precheck139 import OUT, OLD, PREV, read, GROUPS
from .replay139 import traces
from hashlib import sha256

LABELS = dict(dev="开发图",old="E105 原压力",random="随机聚簇", fixture="诊断夹具")


def chart(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    cn = FontProperties(fname=font) if font.exists() else FontProperties(family="sans-serif")
    fig, panels = plt.subplots(1,4,figsize=(16,6),layout="constrained")
    for panel,(s,label) in zip(panels,LABELS.items()):
        rows = [r for r in summary if r["split"]==s]
        n = int(rows[0]["n"])
        for j,r in enumerate(rows):
            value = int(r["win"])
            panel.barh(j,value,color=("#597184" if j<9 else "#008573"),height=.6)
            panel.text(value+.02*n,j,f"{value}/{n}",va="center",fontsize=10)
        panel.set_yticks(range(len(GROUPS)),GROUPS,fontproperties=cn)
        panel.set_xlim(0,1.25*n)
        panel.set_xticks([0,n//2,n])
        panel.invert_yaxis()
        panel.set_title(label,fontproperties=cn,fontsize=14)
        panel.spines[["top","right","left"]].set_visible(False)
    fig.suptitle("V2.3-E139   |   规则组严格安全全采返航数   ·   summary.csv",fontproperties=cn,fontsize=16)
    for ext in ("png","svg"):
        fig.savefig(OUT/f"success.{ext}",dpi=220)
    plt.close(fig)


def display(v):
    try:
        return f"{float(v):.6f}".rstrip("0").rstrip(".")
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
                delivered_per_MJ="节点/MJ",approach_mps="净接近 m/s",direct="直返",locks="锁定",mismatch="分歧步",first_s="找齐 s",elapsed_s="用时 s",
                energy_kJ="能耗 kJ",left_min="最低余电 kJ",holds="等待步",timeouts="超时",sd_s="用时标准差 s",sd_kJ="能耗标准差 kJ",worst="最高耗能图",failures="失败图")
    detail = "".join("<h3>"+label+"</h3>"+table([r for r in summary if r["split"]==s],head)
                     for s,label in LABELS.items())
    fixtures = [r for r in rows if r["split"] == "fixture"]
    detail += "<h3>诊断逐图</h3>"+table(fixtures, dict(seed="夹具", group="组别", win="严格成功",
        public_win="公开成功", done="采完数", steps="步数",energy_kJ="总耗 kJ",elapsed_s="时间 s",short_lock="短锁",risk_lock="风险锁", brake_n="重停", brake_misses="滑出未完",
        public_step="公开完工步", strict_step="严格完工步", direct="直返前步数", mismatch_steps="分歧步"))
    detail += "<h3>单步夹具</h3>"+table(read(OUT/"probes.csv"),dict(case="夹具",group="组别",waits="等待",
        mode="模式",stops="已停",pause="制停中",j0="原游标",j1="新游标",speed_mps="末速 m/s"))
    comparison = table([r for r in read(OUT/"contrasts.csv") if r["group"]=="P3" and r["ref"]=="P2+"
                        and r["metric"]=="elapsed_s" and r["split"]!="fixture"],
                       dict(split="图集",delta="均时差 s",better="快",tie="平",worse="慢",
                            worst="最大差值图",worst_delta="最大差值 s"))
    tracks = {}
    for s,i,g,t in traces():
        tracks[str(i)+"/"+g] = [t["pos"],t["xy"],t["demand"],t["events"],t["modes"]]
    assert len(tracks)==len(rows)==1078
    html = (Path(__file__).with_name("viewer139.html").read_text(encoding="utf8")
            .replace("@@PASS@@",str(passed)).replace("@@GATES@@",table(gates,dict(name="门禁",value="实测",op="条件",target="阈值",result="结论")))
            .replace("@@COMPARE@@",comparison).replace("@@TABLES@@",detail).replace("@@DATA@@",json.dumps([rows,tracks],ensure_ascii=False,separators=(",",":"))))
    (OUT/"report.html").write_text(html,encoding="utf8")


def pack():
    bundle = OUT/"V2.3-E139_ablation.zip"
    with ZipFile(bundle,"w",ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and p.suffix != ".zip" and p.name != "local_only.txt":
                z.write(p,p.name)
        for p in sorted(Path("v23_fog").glob("*139.*")):
            z.write(p,str(p))
        for name in ("runs.jsonl.gz", "pairs.csv", "summary.csv", "gates.csv", "config.yaml"):
            z.write(PREV/name, "E138_repair/"+name)
        for name in ("legacy.jsonl.gz", "rest.jsonl.gz", "pairs.csv", "scenes.csv", "summary.csv"):
            z.write(OLD/name, "E137_precheck/"+name)
    with ZipFile(bundle) as z:
        assert z.testzip() is None
        assert {"report.md","plan.md","config.yaml","report.html","pairs.csv","success.svg","success.png"} <= set(z.namelist())
        print("ZIP OK",len(z.namelist()),bundle.stat().st_size)
    with (OUT/"local_only.txt").open("w", encoding="utf8") as f:
        print("# E139 本地留存，相对本目录。ZIP 校验清单在包外。", file=f)
        print("# file\tsize_bytes\tsha256", file=f)
        for p in (OUT/"report.html", OUT/"runs.jsonl.gz", bundle):
            print(p.name, p.stat().st_size, sha256(p.read_bytes()).hexdigest(), sep="\t", file=f)


if __name__ == "__main__":
    import sys
    if "--pack" in sys.argv:
        pack()
    else:
        dashboard()
