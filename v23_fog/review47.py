"""Local E47 report, reusing the E41 offline replay controls."""
from .review41 import plt, Path, csv, base64, json, np, zipfile, subprocess, TemporaryDirectory
from .reflection import BASE, OUT, ARMS, MODES
from shutil import copyfile

DEST=BASE.parent/"V2.3_E47"
LABELS=["无辅助","瞬时反射（辅助）","保持反射（辅助）"]


def build():
    DEST.mkdir(exist_ok=True)
    with (OUT/"pairs.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==300
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    summary=[]
    traces=[]
    for b,arm in enumerate(ARMS):
        label=["独立","持续"][b]
        paired=[]
        for k,mode in enumerate(MODES):
            rr=[r for r in rows if r["arm"]==arm and r["mode"]==mode]
            def total(key):
                return sum(float(r[key]) for r in rr)
            assert len(rr)==50 and total("steps")==30000 and total("win")==total("full")==0
            src=BASE.parent/"E47"/f"{arm}-{mode}.npz"
            copyfile(src,DEST/src.name)
            buf=[]
            with np.load(src) as d:
                for i,left in enumerate(d["left"]):
                    assert int(rr[i]["seed"])==23000+i
                    assert (left[-1]<=1e-8).sum()==int(rr[i]["collected"])
                    if k:
                        assert buf0[i]["nodes"]==d["nodes"][i].tolist() and buf0[i]["need"]==left[0].tolist()
                    events=[[int(t+1),int(j),left[t+1,j]] for t,j in zip(*np.where(np.diff(left,axis=0)!=0))]
                    buf.append(dict(nodes=d["nodes"][i].tolist(),need=left[0].tolist(),
                                    pos=d["pos"][i].round(3).tolist(),events=events))
            if not k:
                buf0=buf
            paired.append(buf)
            summary.append([label,LABELS[k],50,0,0,total("collected")/10,total("service")/50,0,
                            total("meters")/total("seconds"),total("coverage")/50,total("energy")/50,
                            int(total("stall")),int(total("loop"))])
        traces.append(paired)
        for ax,col in zip(axes,(5,9,12)):
            ax.bar([i-.17+b*.34 for i in range(3)],[r[col] for r in summary[-3:]],.34,label=label,
                   color=("#146ba4","#c34210")[b])
            ax.set_xticks([0,1,2],["无辅助","瞬时反射","保持反射"])
    names="探索 控制 图数 成功 全采 采集率% 服务% 交付节点/MJ 接近m/s 覆盖% 均耗kJ 停滞图 循环候选图".split()
    for ax,col in zip(axes,(5,9,12)):
        ax.set_title(names[col])
        ax.legend()
    for ext in ("png","svg"):
        fig.savefig(DEST/("summary."+ext),dpi=200)
    with (DEST/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
        csv.writer(f).writerows([names,*summary])
    table="<table><tr>"+"".join("<th>"+v+"</th>" for v in names)+"</tr>"
    for row in summary:
        table+="<tr>"+"".join(f"<td>{v:.3f}</td>" if isinstance(v,float) else f"<td>{v}</td>" for v in row)+"</tr>"
    page=Path(__file__).with_name("review41.html").read_text(encoding="utf8")
    page=page[:page.index("<small>")]+"""<small>V2.3 E47 · 本机冻结推理 · 未审查</small>
<h1>保持反射方向能离开边界，仍未完成任务</h1>
<p>DJI M3E · 600 m · 零噪声 · 固定询问 · PPO 种子 42 · 两份 E37 末轮各 12000 步。50 张配对开发图，各条件均超时。单种子无法估计跨种子波动。未更新参数，未启封测试集。</p>
<section>"""+table+"""</table><p>循环候选按末 120 步跨度与弧长判定。接近速度用真值离线计算，不能用于控制。</p><img alt="采集率、覆盖和循环对照" src="data:image/png;base64,IMAGE_DATA"></section>
<section><h2>同图回放</h2><label>探索<select id="policy"><option>独立</option><option>持续</option></select></label>
<label>橙线<select id="variant"><option>瞬时反射</option><option selected>保持反射</option></select></label>"""+page[page.index("<label>开发图"):]
    page=page[:page.index("<section><h2>训练与末轮评估")]+page[page.index("<script>"):]
    page=page.replace("E37–41","E47").replace("蓝线 独立","蓝线 无辅助").replace("橙线 持续","橙线 辅助")
    page=page.replace("<option>独立</option><option>持续</option></select></label><label><input", "<option>无辅助</option><option>辅助</option></select></label><label><input")
    page=page.replace("const data=TRACE_DATA,","let data;const all=TRACE_DATA,").replace("function draw(){","function draw(){const pair=all[$('policy').selectedIndex];data=[pair[0],pair[1+$('variant').selectedIndex]];")
    page=page.replace("['tick','map'","['policy','variant','tick','map'").replace("E41-","E47-")
    page=page.replace("map,arm,step","map,policy,mode,step").replace("Number(sel.value),i,t","Number(sel.value),$('policy').selectedIndex,i?1+$('variant').selectedIndex:0,t")
    page=page.replace("IMAGE_DATA",base64.b64encode((DEST/"summary.png").read_bytes()).decode()).replace("TRACE_DATA",json.dumps(traces,allow_nan=False,separators=(",",":")))
    (DEST/"report.html").write_text(page,encoding="utf8")
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        test=Path(tmp)/"test.html"
        test.write_text(page.replace("</script>","""
for(let b of [0,1])for(let k of [0,1]){
$('policy').selectedIndex=b;$('variant').selectedIndex=k;sel.value=49;$('arm').selectedIndex=1;
tick.value=0;draw();if(data[1]!==all[b][k+1])throw Error();
$('play').click();$('play').click();$('end').click();
if(timer||!$('info').textContent.includes('第 600 /')||!cv.toDataURL().startsWith('data:image/png'))throw Error()
}document.body.dataset.ok='yes'</script>"""),encoding="utf8")
        result=subprocess.check_output([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe","--headless","--disable-gpu","--disable-background-networking","--disable-extensions","--user-data-dir="+tmp+"/profile","--dump-dom",test.as_uri()],stderr=subprocess.DEVNULL,timeout=50)
        assert b'data-ok="yes"' in result
    for name in ("plan.md","report.md","pairs.csv","config.yaml","tests.txt"):
        copyfile(OUT/name,DEST/name)
    (DEST/"README.md").write_text("打开 report.html。导出 policy 0 独立、1 持续，mode 0 无辅助、1 瞬时、2 保持。NPZ 依地图 23000 到 23049，pos 和 nodes 单位米，left 剩余秒数，actions 为实际指令，steps 为步数。界面位置保留毫米。来源 E37 16d12ea，方案 a385234。复算见 report.md。",encoding="utf8")
    archive=DEST.parent/(DEST.name+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in DEST.iterdir():
            if p.suffix in {".csv",".md",".png",".svg",".npz",".txt",".yaml",".html"}:
                z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        print(len(z.namelist()),archive.stat().st_size)


if __name__=="__main__":
    build()

