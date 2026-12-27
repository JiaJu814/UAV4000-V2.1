"""Local, interactive flight comparison for E70."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from .closed70 import ROOT, OUT, np

DEST=ROOT.parent.parent/("V2.3_"+OUT.name)


def build():
    DEST.mkdir(exist_ok=True)
    traces=[]
    for file in ("replay65.npz","closed70.npz"):
        buf=[]
        with np.load(ROOT/file) as d:
            if "steps" in d:
                assert (d["steps"]==600).all()
            for i,left in enumerate(d["left"]):
                events=[[int(t+1),int(k),left[t+1,k]] for t,k in zip(*np.where(np.diff(left,axis=0)!=0))]
                assert len(left)==601
                buf.append(dict(nodes=d["nodes"][i].round(3).tolist(),need=left[0].tolist(),
                                pos=d["pos"][i].round(3).tolist(),events=events))
        assert len(buf)==50
        traces.append(buf)
    src=Path(__file__).with_name("review41.html").read_text(encoding="utf8")
    page=src[:src.index("<small>")].replace("北界之后 · V2.3 E37–41","双轴残差 · V2.3 E70")
    page+="""<small>V2.3 E70 · 持续探索 · 无辅助 · 未审查</small>
<h1>离开北界后，东界仍占一半时间</h1>
<p>50 张同图，种子 42。原动作与双轴残差均超时，采完数均值从 7.66 降至 7.32。
<a href="report.html">逐图对照</a> · <a href="pairs.csv">下载统计</a></p>"""
    panel=src[src.index("<section><h2>同图回放"):src.index("<section><h2>训练与末轮评估")]
    page+=panel.replace("独立","E65 原动作").replace("持续","E70 残差")
    page+=src[src.index("<script>"):].replace("E41-","E70-")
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
