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
from .clip_audit import approach
from .audit_e83 import DOC as OUT, ARMS, BASE, csv, np, read

DEST=BASE.parent/"V2.3_E83_norm_pilot"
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
        rr=[r for r in allrows if r["arm"]==arm]
        assert len(rr)==50
        label=["独立","持续"][b]
        col=["#146ba4","#c34210"][b]
        for ax,key in zip(axes.flat,["loss","reward","win"]):
            xy=[(r["steps"],r[key]) for r in metrics if r.get(key)!=None]
            assert len(xy)=={"loss":6,"reward":1,"win":1}[key]
            training.extend((arm,key,x,y) for x,y in xy)
            ax.plot(*zip(*xy),marker=["o","x"][b],ms=10 if b else 7,color=col,label=label)
            ax.set_xlabel("训练步")
        axes[1,1].plot([float(r["edge"]) for r in rr],color=col,label=label)
        buf=[]
        with np.load(BASE/arm/"replay83.npz") as d:
            meters,seconds=np.sum([approach(p,n,l) for p,n,l in zip(d["pos"],d["nodes"],d["left"])],axis=0)
            print(arm,meters/seconds)
            for i,left in enumerate(d["left"]):
                events=[[int(t+1),int(k),left[t+1,k]] for t,k in zip(*np.where(np.diff(left,axis=0)!=0))]
                assert len(left)==601
                buf.append(dict(nodes=d["nodes"][i].round(3).tolist(),need=left[0].tolist(),
                                pos=d["pos"][i].round(3).tolist(),events=events))
        traces.append(buf)
        shutil.copyfile(BASE/arm/"replay83.npz",DEST/(arm+".npz"))
    for ax,title in zip(axes.flat,["训练损失","训练回合奖励汇总","开发成功率 · 唯一评估点","近边占比 (%)"]):
        ax.set_title(title)
        ax.grid(alpha=.18)
        ax.legend()
    axes[1,1].set_xlabel("地图编号减 23000")
    for ext in ["png","svg"]:
        fig.savefig(DEST/("training."+ext),dpi=210)
    with (DEST/"training.csv").open("w",encoding="utf-8-sig",newline="") as f:
        csv.writer(f).writerows([("arm","metric","steps","value"),*training])
    page=Path(__file__).with_name("review41.html").read_text(encoding="utf8")
    page=page.replace("E37–41","E83").replace("E41-","E83-")
    page=page[:page.index("<h1>")]+"""<h1>共享层归一化先导</h1>
<p>独立组从 2016 步恢复。与 E73 零均值双头同图对照见 <a href="report.html">数据表</a>。</p>
"""+page[page.index("<section>DJI"):]
    for arm,old in zip(ARMS,[("38.5%","38.44%","164.38"),("39.0%","38.89%","168.26")]):
        rr=[r for r in allrows if r["arm"]==arm]
        nodes,service,kj=[np.mean([float(r[k]) for r in rr]) for k in ("nodes","service","kJ")]
        for a,b in zip(old,(f"{5*nodes:.1f}%",f"{service:.2f}%",f"{kj:.2f}")):
            page=page.replace(a,b)
    page=page.replace("严格角点静止步数分布","近边占比分布").replace("E40 加载末轮权重推理，E41 仅离线改变单步动作。","末轮逐步重放已核对。")
    for arm,old in zip(ARMS,["1.33447","1.33453"]):
        with np.load(BASE/arm/"replay83.npz") as d:
            m,t=np.sum([approach(p,n,l) for p,n,l in zip(d["pos"],d["nodes"],d["left"])],axis=0)
            page=page.replace(old,f"{m/t:.5f}")
    page=page.replace("IMAGE_DATA",base64.b64encode((DEST/"training.png").read_bytes()).decode())
    page=page.replace("TRACE_DATA",json.dumps(traces,allow_nan=False,separators=(",",":")))
    (DEST/"flight.html").write_text(page,encoding="utf8")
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


if __name__=="__main__":
    build()
