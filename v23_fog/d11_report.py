"""Offline E142 assets and package. Uses completed evidence only."""
import argparse
import base64
import gzip
import hashlib
import html
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .d11_stats import OUT, C, read, describe

CODE = Path("v23_fog")
ZIP = OUT/"V2.3-E142_d11.zip"


def plot(effects):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs, axes = plt.subplots(1,2,figsize=(10,2.8),layout="constrained")
    for ax,k,title,cut in zip(axes,("M","L"),("Matched localization error (m)","Capped delay (steps)"),(-10,-1)):
        ax.axvline(0,color="#515661",lw=1)
        ax.axvline(cut,color="#9c410f",ls="--",lw=1)
        for j,a in enumerate(("R5","R2","R0")):
            r = effects[a,k]
            lo,hi,m = [float(r[s]) for s in ("ci_low","ci_high","mean")]
            ax.errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt="o",color="#006d73",capsize=4)
        ax.set(yticks=range(3),yticklabels=["5 dB","2 dB","0 dB"],ylim=(-.6,2.6),title=title)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.25)
    figs.suptitle("E142   /   R minus B   /   50 paired maps   /   95% CI   /   effects.csv",fontsize=11)
    figs.savefig(OUT/"result.png",dpi=240)
    figs.savefig(OUT/"result.svg")
    plt.close(figs)


def table(rows):
    return "<table>"+"".join("<tr>"+"".join("<td>"+html.escape(str(x))+"</td>" for x in row)+"</tr>"
                            for row in rows)+"</table>"


def build():
    effects = {(r["arm"],r["metric"]):r for r in read(OUT/"effects.csv")}
    plot(effects)
    rows = read(OUT/"pairs.csv")
    stats = [["组别","严格成功","采完点数","L 均值","L 中位","L P90","M 均值 / m","能耗 / kJ","航程 / km"]]
    for a in C["arms"]:
        arm = [r for r in rows if r["arm"]==a]
        def value(k,s="mean",scale=1):
            v = describe(float(r[k]) for r in arm if r[k])[s]
            return "—" if v is None else f"{v/scale:.3f}"
        stats.append([a,str(sum(int(r["win"]) for r in arm))+"/50",value("done"),value("L"),
                      value("L","median"),value("L","p90"),value("M"),value("energy_kJ"),value("distance_m",scale=1000)])
    gates = read(OUT/"gates.csv")
    assert gates[-1]["gate"]=="D11" and gates[-1]["result"]=="FAIL"
    header = [["噪声","配对 ΔM / m","配对 ΔL / 步","定位","行动","安全","合判"]]
    for a in ("R0","R2","R5"):
        def ci(k):
            r = effects[a,k]
            return "%.3f [%.3f, %.3f]"%tuple(float(r[s]) for s in ("mean","ci_low","ci_high"))
        header.append([a[1:]+" dB",ci("M"),ci("L")]+[r["result"] for r in gates if r["arm"]==a])
    traces = {}
    with gzip.open(OUT/"runs.jsonl.gz","rt") as src:
        for run in map(json.loads,src):
            key = str(run["seed"])+run["arm"]
            traces[key] = dict(points=[[round(x),round(y)] for x,y in run["xy"]],
                               path=[[0,0]]+[[round(x),round(y)] for x,y,*_ in run["frames"]])
    for r in read(OUT/"nodes.csv"):
        rec = traces[r["seed"]+r["arm"]]
        rec.setdefault("events",[]).append([int(r[k] or 999) for k in ("discovery","first_rx")])
    assert len(traces)==len(rows)==300
    page = (CODE/"d11_viewer.html").read_text()
    for key,val in dict(TABLE=table(stats),GATES=table(header),DATA=json.dumps(rows,separators=(",",":")),
                         TRACE=json.dumps(traces,separators=(",",":")),
                         PLOT=base64.b64encode((OUT/"result.svg").read_bytes()).decode()).items():
        page = page.replace("__"+key+"__",val)
    (OUT/"report.html").write_text(page)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def package():
    scripts = sorted(CODE.glob("d11*.*"))+[CODE/"test_d11.py"]
    (OUT/"postprocess.sha256").write_text("".join(f"{digest(p)}  {p}\n" for p in scripts))
    files = [p for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in (ZIP.name,"local_only.txt",".gitignore")]
    with ZipFile(ZIP,"w",compression=ZIP_DEFLATED) as z:
        for p in files:
            z.write(p,p.name)
        for p in scripts:
            z.write(p,str(p))
    with ZipFile(ZIP) as z:
        assert not z.testzip()
        for p in files:
            assert z.read(p.name)==p.read_bytes()
        print("ZIP CRC and assets PASS",len(z.namelist()))
    (OUT/"local_only.txt").write_text("".join(f"{digest(p)}  {p.name}\n" for p in files+[ZIP]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package",action="store_true")
    if parser.parse_args().package:
        package()
    else:
        build()
