"""Build local offline views and redacted report packages from completed runs."""
import base64
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path("experiments/V2.3")
CODE = Path("v23_fog")


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot(folder, hold):
    if hold:
        rows = [r for r in read(folder/"actions.csv") if r["scope"]=="new" and r["family"]=="primary"]
        fig,axes = plt.subplots(1,3,figsize=(11,3.2),layout="constrained")
        fig.suptitle("E141-A   /   40 new maps   /   pairs.csv")
        for axis,(field,name) in zip(axes,[("mean_d04","Mean D04 (all)"),("exclusive","Unique wins"),("added","New failures")]):
            bars = axis.bar([r["arm"] for r in rows],[float(r[field]) for r in rows],
                            color="#b34222" if field=="added" else "#126577")
            axis.bar_label(bars,fmt="%.2f" if field=="mean_d04" else "%d")
            axis.set_title(name)
            axis.margins(y=.16)
    else:
        events = list(map(json.loads,(folder/"metrics_t4.jsonl").read_text().splitlines()))
        u = [e for e in events if e["event"]=="update"]
        fig,axes = plt.subplots(1,3,figsize=(11,3.2),layout="constrained")
        fig.suptitle("E140   /   seed 42   /   metrics_t4.jsonl + returns.csv")
        for axis,field in zip(axes,["reward_mean","loss"]):
            axis.plot([r["steps"]/1000 for r in u],[r[field] for r in u],"o-",color="#126577")
            axis.set(xlabel="Steps (k)",title=field)
        r = read(folder/"returns.csv")
        axes[2].bar(range(50),[float(x["delta_C3"]) for x in r],color="#b34222")
        axes[2].set(xlabel="Map ID - 23000",title="D04 difference vs C3")
    for axis in axes:
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(folder/"result.svg")
    fig.savefig(folder/"result.png",dpi=240)
    plt.close(fig)


def build(folder,hold):
    plot(folder, hold)
    title = "E141-A · 动作多样性未达标" if hold else "E140 · 探索性试训，远端验收失败"
    note = ("本机 CPU 零训练，138 图 × 16 臂。新 40 图有 36 图出现有效差异，只有 A4 独占最优达到 4 图，新增失败 4 图。停止 B。"
            if hold else "T4 训练 24k 步，单种子 42。远程单测失败后仍训练，评估中止。本机同哈希补评 50/50 严格成功，D04 逐图低于 C3。")
    links = ["report.md","plan.md","config.yaml","local_only.txt"]
    if hold:
        links += ["pairs.csv","actions.csv","oracle.csv","jackknife.csv","observations.jsonl.gz","gates.csv"]
        table = read(folder/"gates.csv")
        table = [["门禁","实测","要求","判定"]]+[list(r.values()) for r in table]
    else:
        links += ["dev_pairs.csv","dev_summary.csv","returns.csv","metrics_t4.jsonl"]
        table = [["开发 50 图","严格成功","均耗 kJ","均时 s","平均 D04"],
                 ["E140","50/50","190.352","1408.90","22.0899"],["C3","50/50","190.864","1390.30","23.5266"],
                 ["P3 含直返","50/50","188.133","1369.85","25.4357"]]
    columns = "split seed arm win full reason steps elapsed_s energy_kJ return_d04 found done coverage_pct service_pct rx_s mismatch_steps".split()
    rows = read(folder/("pairs.csv" if hold else "dev_pairs.csv"))
    if not hold:
        for r in rows:
            r.update(split="dev",arm="E140")
    data = [{k:r[k] for k in columns} for r in rows]
    html = (CODE/"e141_viewer.html").read_text()
    content = dict(TITLE=title,NOTE=note,
                   LINKS=" · ".join(f'<a href="{p}">{p}</a>' for p in links),
                   SVG=base64.b64encode((folder/"result.svg").read_bytes()).decode(),
                   TRACE="runs.jsonl.gz" if hold else "dev_trace.jsonl.gz",
                   DATA=json.dumps(data,separators=(",",":")),
                   TABLE="<table>"+"".join(('<tr class="bad">' if "FAIL" in row else '<tr>')+
                         "".join("<td>"+escape(v)+"</td>" for v in row)+"</tr>" for row in table)+"</table>")
    for key,value in content.items():
        html = html.replace("__"+key+"__",value)
    (folder/"report.html").write_text(html)


def package(folder):
    archive = folder/("V2.3-"+folder.name+".zip")
    manifest = folder/"local_only.txt"
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and p not in (archive,manifest)]
    def entry(p):
        return f"{p.name}\t{p.stat().st_size}\t{sha256(p.read_bytes()).hexdigest()}\n"
    listing = "# Local inventory excluding itself. file\tsize_bytes\tsha256\n"+"".join(map(entry,files))
    with ZipFile(archive,"w",ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            if p.name=="colab_usage.txt" or p.suffix in (".pt",".zip"):
                continue
            if p.suffix!=".gz" and b"/Users/" in p.read_bytes():
                raise ValueError(p)
            z.write(p,folder.name+"/"+p.name)
        z.writestr(folder.name+"/local_only.txt",listing)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        print(archive,len(z.namelist()),"CRC OK")
    manifest.write_text(listing+entry(archive))


if __name__=="__main__":
    import sys
    for folder in [ROOT/"E140_c1rl",ROOT/"E141_hold"]:
        if "--package" in sys.argv:
            package(folder)
        else:
            build(folder, "141" in folder.name)
