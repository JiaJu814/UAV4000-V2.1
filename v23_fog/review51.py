"""Matched true and constant signal comparisons, all data kept local."""
from .review41 import Path, csv, base64, json, np, zipfile, subprocess, TemporaryDirectory
from .signal_use import BASE, OUT, ARMS, MODES
from shutil import copyfile

DEST=BASE.parent/"V2.3_E51_signal_use"


def build():
    rows=[]
    for d in ("E47_reflection","E51_signal_use"):
        with (OUT.parent/d/"pairs.csv").open(encoding="utf-8-sig") as f:
            rows.append(list(csv.DictReader(f)))
    traces=[]
    table="<table><tr>"+"".join("<th>"+k+"</th>" for k in
        "探索 控制 信号 成功 全采 采集% 服务% 交付/MJ 接近m/s 覆盖% 均耗kJ".split())+"</tr>"
    for k,mode in enumerate(MODES):
        for b,arm in enumerate(ARMS):
            for j,exp in enumerate(("E47","E51")):
                group=[r for r in rows[j] if r["arm"]==arm and r["mode"]==mode]
                def total(key):
                    return sum(float(r[key]) for r in group)
                assert len(group)==50 and total("steps")==30000 and total("win")==total("full")==0
                cells=[["独立","持续"][b],["无辅助","保持辅助"][k],["原值","固定"][j],
                       "0/50","0/50",total("collected")/10,total("service")/50,0,
                       total("meters")/total("seconds"),total("coverage")/50,total("energy")/50]
                table+="<tr>"+"".join(f"<td>{v:.3f}</td>" if isinstance(v,float) else f"<td>{v}</td>" for v in cells)+"</tr>"
                src=BASE.parent/exp/f"{arm}-{mode}.npz"
                copyfile(src,DEST/(exp+"-"+src.name))
                buf=[]
                with np.load(src) as d:
                    for i,left in enumerate(d["left"]):
                        assert group[i]["seed"]==str(i+23000)
                        assert (left[-1]<=1e-8).sum()==int(group[i]["collected"])
                        events=[[int(t+1),int(n),left[t+1,n]] for t,n in zip(*np.where(np.diff(left,axis=0)!=0))]
                        buf.append(dict(nodes=d["nodes"][i].tolist(),need=left[0].tolist(),
                                        pos=d["pos"][i].round(3).tolist(),events=events))
                traces.append(buf)
    page=Path(__file__).with_name("review41.html").read_text(encoding="utf8")
    page=page[:page.index("<small>")]+"""<small>V2.3 E51 · 本机冻结推理 · 未审查</small>
<h1>强度会改变动作，原强度没有稳定提高采集数</h1>
<p>DJI M3E · 600 m · 固定询问 · PPO 种子 42 · E37 末轮。50 对开发图，各组均超时。固定仅指把有效应答强度替换为 −90 dBm。真值仅供诊断。并非重训结果。</p>
<section>"""+table+"""</table><img alt="轨迹偏差与采完数" src="data:image/png;base64,IMAGE_DATA"></section>
<section><h2>同图回放</h2><label>探索<select id="policy"><option>独立</option><option>持续</option></select></label>
<label>控制<select id="variant"><option>无辅助</option><option>保持辅助</option></select></label>"""+page[page.index("<label>开发图"):]
    page=page[:page.index("<section><h2>训练与末轮评估")]+page[page.index("<script>"):]
    page=page.replace("E37–41","E51").replace("蓝线 独立","蓝线 原强度").replace("橙线 持续","橙线 固定强度")
    page=page.replace('<select id="arm"><option>独立</option><option>持续</option>', '<select id="arm"><option>原值</option><option>固定</option>')
    page=page.replace("const data=TRACE_DATA,","let data;const all=TRACE_DATA,").replace("function draw(){","function draw(){const b=4*$('variant').selectedIndex+2*$('policy').selectedIndex;data=all.slice(b,b+2);")
    page=page.replace("['tick','map'","['policy','variant','tick','map'").replace("E41-","E51-")
    page=page.replace("map,arm,step","map,policy,control,constant,step").replace("Number(sel.value),i,t","Number(sel.value),$('policy').selectedIndex,$('variant').selectedIndex,i,t")
    page=page.replace("IMAGE_DATA",base64.b64encode((DEST/"summary.png").read_bytes()).decode()).replace("TRACE_DATA",json.dumps(traces,allow_nan=False,separators=(",",":")))
    (DEST/"report.html").write_text(page,encoding="utf8")
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        test=Path(tmp)/"test.html"
        test.write_text(page.replace("</script>","""
for(let b of [0,1])for(let k of [0,1]){
$('policy').selectedIndex=b;$('variant').selectedIndex=k;sel.value=49;$('arm').selectedIndex=1;
tick.value=0;draw();if(data[1]!==all[4*k+2*b+1])throw Error();
$('play').click();$('play').click();$('end').click();
if(timer||!$('info').textContent.includes('第 600 /')||!cv.toDataURL().startsWith('data:image/png'))throw Error()
}document.body.dataset.ok='yes'</script>"""),encoding="utf8")
        result=subprocess.check_output(["C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe","--headless","--disable-gpu","--disable-background-networking","--disable-extensions","--user-data-dir="+tmp+"/profile","--dump-dom",test.as_uri()],stderr=subprocess.DEVNULL,timeout=60)
        assert b'data-ok="yes"' in result
    copyfile(OUT.parent/"E47_reflection"/"pairs.csv",DEST/"reference.csv")
    (DEST/"README.md").write_text("导出 policy 0 独立 1 持续，control 0 无辅助 1 保持辅助，constant 0 原强度 1 固定。界面毫米，NPZ 原始坐标米，left 余秒，按 23000 至 23049 排列。E47 对照表 reference.csv 含未使用的瞬时组。",encoding="utf8")
    with zipfile.ZipFile(str(DEST)+".zip","w",zipfile.ZIP_DEFLATED) as z:
        for p in DEST.iterdir():
            if p.suffix in {".md",".html",".csv",".yaml",".txt",".npz",".svg",".png"}:
                z.write(p,p.name)
    with zipfile.ZipFile(str(DEST)+".zip") as z:
        assert z.testzip() is None
        print(len(z.namelist()))


if __name__=="__main__":
    build()
