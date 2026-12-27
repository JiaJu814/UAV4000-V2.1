"""Build a local combined review package. Never include checkpoints."""
import base64
import json
import zipfile
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .clip_audit import OUT, ARMS, BASE, csv, np, read

DEST=BASE.parent/"V2.3_E37-E41"
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False


def build():
    DEST.mkdir(exist_ok=True)
    allrows=list(csv.DictReader((OUT/"pairs.csv").open(encoding="utf-8-sig")))
    assert len(allrows)==100
    traces=[]
    fig,axes=plt.subplots(2,2,figsize=(11,6),layout="constrained")
    training=[]
    for b,arm in enumerate(ARMS):
        logs=BASE/arm/"logs"/f"D04-{arm}-42"
        metrics=[json.loads(s) for s in (logs/"metrics.jsonl").read_text().splitlines()]
        dev=read(logs/"dev.json")[0]
        m=dev["metrics"]
        assert m["n"]==50 and m["wins"]==m["full_count"]==0
        assert round(m["collection"],4)==[.385,.39][b]
        assert round(m["service"]*100,2)==[38.44,38.89][b]
        assert round(np.mean([r["total_energy_j"] for r in dev["rows"]])/1000,2)==[164.38,168.26][b]
        rr=[r for r in allrows if r["arm"]==arm]
        assert sum(int(r["still"]) for r in rr)==[5582,16780][b]
        assert round(sum(float(r["meters"]) for r in rr)/sum(float(r["seconds"]) for r in rr),5)==[1.33447,1.33453][b]
        label=["独立","持续"][b]
        col=["#146ba4","#c34210"][b]
        for ax,key in zip(axes.flat,["loss","reward","win"]):
            xy=[(r["steps"],r[key]) for r in metrics if r.get(key)!=None]
            assert len(xy)=={"loss":6,"reward":1,"win":1}[key]
            training.extend((arm,key,x,y) for x,y in xy)
            ax.plot(*zip(*xy),marker=["o","x"][b],ms=10 if b else 7,color=col,label=label)
            ax.set_xlabel("训练步")
        axes[1,1].plot([r["corner"] for r in rr],color=col,label=label)
        buf=[]
        with np.load(BASE/arm/"replay40.npz") as d:
            for i,left in enumerate(d["left"]):
                events=[[int(t+1),int(k),left[t+1,k]] for t,k in zip(*np.where(np.diff(left,axis=0)!=0))]
                assert len(left)==601
                buf.append(dict(nodes=d["nodes"][i].round(3).tolist(),need=left[0].tolist(),
                                pos=d["pos"][i].round(3).tolist(),events=events))
        traces.append(buf)
        shutil.copyfile(BASE/arm/"replay40.npz",DEST/(arm+".npz"))
    for ax,title in zip(axes.flat,["训练损失","训练回合奖励汇总","开发成功率 · 唯一评估点","严格东北角静止步数"]):
        ax.set_title(title)
        ax.grid(alpha=.18)
        ax.legend()
    axes[1,1].set_xlabel("地图编号减 23000")
    for ext in ["png","svg"]:
        fig.savefig(DEST/("summary."+ext),dpi=210)
    with (DEST/"training.csv").open("w",encoding="utf-8-sig",newline="") as f:
        csv.writer(f).writerows([("arm","metric","steps","value"),*training])
    page=Path(__file__).with_name("review41.html").read_text(encoding="utf8")
    page=page.replace("IMAGE_DATA",base64.b64encode((DEST/"summary.png").read_bytes()).decode())
    page=page.replace("TRACE_DATA",json.dumps(traces,allow_nan=False,separators=(",",":")))
    (DEST/"report.html").write_text(page,encoding="utf8")
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        browser=Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
        check=Path(tmp)/"check.html"
        check.write_text(page.replace("</script>", """
sel.value=49;$('arm').selectedIndex=1;$('zoom').checked=true;tick.value=0;draw();
if(!$('info').textContent.includes('第 0 /'))throw Error('start');
$('play').click();$('play').click();$('end').click();
if(timer||!$('info').textContent.includes('第 600 /')||!cv.toDataURL().startsWith('data:image/png'))throw Error('end');
document.body.dataset.checked='yes'
</script>"""),encoding="utf8")
        result=subprocess.check_output([str(browser),"--headless","--disable-gpu","--no-first-run","--disable-background-networking","--disable-extensions","--user-data-dir="+tmp+"/profile","--dump-dom",check.as_uri()],stderr=subprocess.DEVNULL,timeout=45)
        assert b'data-checked="yes"' in result
    (DEST/"README.md").write_text("""# E37–41 · 本机审查包

训练入口 16d12ea，动作重放 979f0b5，E41 单步离线核查。打开 report.html。每组 NPZ 数组按地图 23000 至 23049 排序，nodes 为节点真值米，pos 为含原点的 601 帧米，left 为每个节点剩余秒数，actions 为 600 次无量纲命令。界面坐标显示到毫米，数值分析用原精度。导出组 0 独立，1 持续。各轮逐图表与报告按实验编号分列，训练序列 training.csv 依次为探索组、指标、累计步、值。严格角点静止为步内所有物理样点相同。原始日志与权重只在本机。用项目环境执行 python -B -m v23_fog.review41 重建，需本机 E37 记录与 E40 的 NPZ。Edge 离线脚本检查切换、缩放、首末步、播放暂停与 PNG 编码，未手动点击下载。
""",encoding="utf8")
    for i in range(37,42):
        d,=OUT.parent.glob(f"E{i}_*")
        for name in ("pairs.csv","plan.md","report.md","config.yaml","tests.txt","evidence.json"):
            p=d/name
            if p.exists():
                (DEST/f"E{i}_{name}").write_text(p.read_text(encoding="utf-8-sig"),encoding="utf-8-sig")
    archive=DEST.parent/(DEST.name+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in DEST.iterdir():
            if p.suffix in {".npz",".csv",".html",".svg",".png",".md",".yaml",".txt",".json"}:
                z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        print(len(z.namelist()),archive.stat().st_size)


if __name__=="__main__":
    build()

