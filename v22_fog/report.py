"""Offline, local-only report from committed development evidence; no model loading."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
import html
import io
import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile, ZIP_DEFLATED

from . import monitor
from .metrics import summarize
from .queue import e01, quick_plan, record, STATES

CORE = ("win", "collection", "full", "service", "delivered_per_mj", "approach_mps")
KEY = ("job", "mode", "seed", "algo", "drone", "radius_m", "split", "steps")
RAW = ("map_seed", "success", "full", "reason", "failure", "collected_nodes", "found_nodes",
       "elapsed_s", "total_energy_j", "service_fraction", "approach_m", "approach_s",
       "rx_s", "query_busy_s", "query_overlap_eligible_s", "rx_loss_same_path_s", "coverage",
       "distance_m", "walls", "r_eval", "r_train")
NOTE = """V22 · 本地队列开发集证据。仅使用 logs/<job>/dev.json 已提交的正常评估。
Y_raw.csv 每行一张开发图。steps 是训练步，episode_steps 为回合步。时间 s，距离 m，能耗 J。
seed.csv 按位置编码、训练种子和验证步复算，分母为实际图数 n，计划每格 50。
win=安全成功数/n，full=全采数/n，collection=完整节点数/(20n)，service=逐图服务进度均值。
delivered_per_mj=20×成功数×10^6/总耗能，approach_mps=总净接近距离/采集态有效秒数。
条件表按种子等权，sd 为样本标准差。仅三个完整种子才给出最差种子。
NA 为未测或分母为零。路径仅含正常开发评估位置，不表示隐藏节点或覆盖真值。
曲线按尝试分开保存，发生回退时旧尝试不并入新尝试。缺少数据不得判断收敛。
来源 v22_fog/metrics.py summarize、docs/FORMULAS.md F09/F18/F19。无独测、权重及私人路径。
"""


def csv_bytes(rows, keys):
    f = io.StringIO(newline="")
    out = csv.writer(f)
    out.writerow(keys)
    for row in rows:
        fields = []
        for k in keys:
            v = row.get(k)
            if isinstance(v, dict):
                v = monitor.encode(v)
            if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")):
                v = "'" + v
            fields.append("NA" if v is None else v)
        out.writerow(fields)
    return f.getvalue().encode("utf-8-sig")


def evidence(root):
    status = monitor.read(root / "logs/status.json", {})
    quick = status.get("experiment") == "V22-quick" or root.name == "quick"
    if status.get("experiment") in ("V2.2.1-E04b","V2.2.1-E05_always","V2.2.1-E05_learned"):
        from v221_fog.pair import plan
        jobs,digest=plan(status["experiment"].split("-")[-1])
    elif status.get("experiment")=="V2.2.1-E04":
        from v221_fog.live import plan
        jobs,digest=plan()
    elif status.get("experiment","").startswith("V2.2-E06-"):
        from .e06 import plan
        jobs,digest = plan(status["experiment"].split("-")[-1])
    elif status.get("experiment") in ("V2.2-E03", "V2.2-E04", "V2.2-E05"):
        from .reward_pilot import plan
        jobs, digest = plan(status["experiment"])
    else:
        jobs, digest = quick_plan() if quick else e01()
    if status and status.get("digest") != digest:
        raise ValueError("当前配置与证据摘要不同")
    meta = dict(experiment="V22-quick" if quick else status.get("experiment", "V2.2-E01"),
                state=status.get("state", "未执行"), jobs={},
                expected=sum(len(job.validation_steps) * 50 for job in jobs.values()),
                config_sha256=digest)
    raw, seeds, curves = [], [], []
    groups = defaultdict(list)
    maps = {}
    for name, job in jobs.items():
        info = status.get("jobs", {}).get(name, record(job))
        if info["status"] not in STATES:
            raise ValueError("未知作业状态")
        meta["jobs"][name] = dict(status=info["status"], steps=info["steps"],
                                  attempt=info["attempt"], best_step=info.get("best_step"),
                                  validation_steps=[])
        logs = root / "logs" / name
        if not status:
            continue
        history = monitor.read(logs / "dev.json", [])
        if [r["steps"] for r in history] != list(job.validation_steps[:len(history)]):
            raise ValueError("重复或非计划验证步")
        for item in history:
            rows = item["rows"]
            if [r["map_seed"] for r in rows] != list(range(23000, 23050)):
                raise ValueError("开发图缺失、重复或顺序变化")
            key = dict(job=name, mode=job.cfg.mode, seed=job.seed, algo=job.algo,
                       drone=job.cfg.drone, radius_m=job.cfg.radius_m, split="dev",
                       steps=item["steps"])
            for r in rows:
                if maps.setdefault(r["map_seed"], r["map_hashes"]) != r["map_hashes"]:
                    raise ValueError("跨作业地图哈希冲突")
                raw.append(dict(key, **{k: r.get(k) for k in RAW}, episode_steps=r["steps"],
                                radius_m=r.get("radius_m", job.cfg.radius_m),
                                horizon=r.get("horizon", job.cfg.horizon),
                                path_m=r.get("path_m"), **r["map_hashes"]))
            metric = summarize(rows)
            if metric != item["metrics"]:
                raise ValueError("逐图复算与已存指标不一致")
            meta["jobs"][name]["validation_steps"].append(item["steps"])
            seed = dict(key, **{k: metric[k] for k in (*CORE, "wins", "full_count", "n",
                                                      "failures", "reasons")},
                        best=key["steps"] == info.get("best_step"),
                        shuffle_pp=item.get("shuffle", {}).get("drop_pp"),
                        zero_pp=item.get("zero", {}).get("drop_pp"))
            seeds.append(seed)
            groups[key["mode"], key["steps"]].append(seed)
        log = logs / "metrics.jsonl"
        if log.is_file():
            with log.open(encoding="utf8") as f:
                for line in f:
                    if line.endswith("\n"):
                        row = json.loads(line)
                        if any(k in row for k in ("reward", "loss", "full", "win")):
                            curves.append(dict(job=name, **{k: row[k] for k in
                                ("steps", "attempt", "reward", "loss", "full", "win") if k in row}))
    summary = []
    for (mode, steps), values in groups.items():
        rates = [r["win"] for r in values]
        worst = min(values, key=lambda r: r["win"])
        summary.append(dict(mode=mode, steps=steps, seeds=len(values), mean_win=mean(rates),
                            sd_win=stdev(rates) if len(values)>1 else None,
                            worst_seed=worst["seed"] if len(values)==3 else None,
                            worst_win=min(rates) if len(values)==3 else None))
    meta["actual"] = len(raw)
    return dict(meta=meta, seeds=seeds, summary=summary, raw=raw, curves=curves)


def page(data):
    meta = data["meta"]
    title = html.escape(f'{meta["experiment"]} · {meta["state"]}')
    table = "".join("<tr>" + "".join("<td>" + html.escape(str(r.get(k) if r.get(k)
                    is not None else "NA")) + "</td>" for k in ("job", "steps", "n", *CORE))
                    + "</tr>" for r in data["seeds"])
    payload = monitor.encode(data).replace("<", "\\u003c")
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title>
<style>{monitor.STYLE}</style><h1>{title}</h1>
<p>位置通道对安全成功率的影响 · 纯 RL · PPO / M3E · 开发评估
{meta['actual']} / {meta['expected']} 回合。仅汇总已有证据，缺测记 NA。未作独测或收敛判定。</p>
<select id="group" aria-label="作业"></select><select id="step" aria-label="验证步"></select>
<select id="result" aria-label="结局"><option value="">全部结局</option><option value="fail">失败</option>
<option value="win">成功</option></select><button id="export">导出筛选 JSON</button>
<pre id="stats"></pre><div id="charts"></div>{monitor.PLAYER}
<details><summary>全部作业、缺测与条件汇总</summary><pre id="all"></pre></details>
<h2>逐训练种子 · 开发图</h2><table><tr><th>作业</th><th>步</th><th>图数</th>
<th>安全成功率</th><th>节点采集率</th><th>全采率</th><th>服务进度</th><th>节点/MJ</th>
<th>净接近 m/s</th></tr>{table}</table><pre>{NOTE}</pre>
<script>{monitor.PLAYER_JS}
const data={payload};
""" + r"""
$('all').textContent=fmt([data.meta,data.summary]);
$('group').replaceChildren(...Object.keys(data.meta.jobs).map(k=>new Option(k,k)));
function selectJob(){
 let steps=data.meta.jobs[$('group').value].validation_steps;
 $('step').replaceChildren(...steps.slice().reverse().map(k=>new Option(k+' 步',k)));
 $('step').disabled=!steps.length;
 if(!steps.length)$('step').add(new Option('暂无验证',''));
 show()
}
function show(){
 let id=$('group').value,n=+$('step').value,s=$('result').value;
 let match=r=>r.job===id&&r.steps===n;
 let rows=data.raw.filter(r=>match(r)&&(!s||r.success===(s==='win')));
 let info=data.meta.jobs[id],series=data.curves.filter(r=>r.job===id&&r.attempt===info.attempt);
 $('stats').textContent='筛选轨迹 '+rows.length+' 条 · 本作业整组指标（含失败）'+fmt(data.seeds.find(match))
 +'\n最新尝试 '+fmt(info);
 $('charts').replaceChildren(...['reward','loss','win','full'].map(k=>{
 let c=document.createElement('canvas');c.height=130;plot(c,series,k);return c}));
 replay(rows);
 $('export').onclick=()=>{let a=document.createElement('a');a.download='dev.json';
 a.href=URL.createObjectURL(new Blob([fmt(rows)],{type:'application/json'}));a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
}
$('group').onchange=selectJob;
for(let id of ['step','result'])$(id).onchange=show;
let latest=data.seeds.reduce((a,b)=>!a||b.steps>a.steps?b:a,null);
if(latest)$('group').value=latest.job;
selectJob();
</script></html>"""


def generate(root):
    root = Path(root)
    data = evidence(root)
    meta, rows = data["meta"], data["raw"]
    name = meta["experiment"] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = root / "reports" / name
    out.mkdir(parents=True, exist_ok=False)
    files = {
        "report.html": page(data).encode(), "README.txt": NOTE.encode(),
        "status.json": monitor.encode(meta).encode(),
        "Y_raw.csv": csv_bytes(rows, KEY + RAW + ("episode_steps","horizon","coordinates",
                                                  "demands","combined")),
        "seed.csv": csv_bytes(data["seeds"], KEY + CORE + ("n","wins","full_count","best",
                              "failures","reasons","shuffle_pp","zero_pp")),
        "conditions.csv": csv_bytes(data["summary"], ("mode","steps","seeds","mean_win",
                                                       "sd_win","worst_seed","worst_win")),
        "curves.csv": csv_bytes(data["curves"], ("job","attempt","steps","loss","reward","win","full")),
        "paths.json": monitor.encode([{k: r[k] for k in ("job","steps","map_seed","path_m",
                                                         "radius_m","horizon","reason")}
                                      for r in rows if r["path_m"]]).encode(),
    }
    if data["seeds"]:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(9, 5), layout="constrained")
        ax = fig.subplots()
        for key in meta["jobs"]:
            points = [r for r in data["seeds"] if r["job"] == key]
            if points:
                ax.plot([r["steps"] for r in points], [r["win"] for r in points], "o-", label=key)
        ax.set(title=f"{meta['experiment']} / dev / 50 maps per point", xlabel="Training steps",
               ylabel="Safe success rate", ylim=(-.02, 1.02))
        ax.legend()
        for ext in ("png", "svg"):
            buf = io.BytesIO()
            fig.savefig(buf, format=ext, dpi=300)
            files["success." + ext] = buf.getvalue()
    bundle = out / (name + ".zip")
    with ZipFile(bundle, "x", ZIP_DEFLATED) as archive:
        for key, content in files.items():
            (out / key).write_bytes(content)
            archive.writestr(key, content)
    with ZipFile(bundle) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(files):
            raise IOError("报告包校验失败")
    return out / "report.html", bundle
