"""Package matched E50 trajectories and service data without weights."""
from .review41 import plt, Path, csv, base64, json, np, zipfile, subprocess, TemporaryDirectory
from .closed_noise import CACHE, OUT, ARMS, MODES
from shutil import copyfile

DEST=CACHE.parent/"V2.3_E50"


def build():
    DEST.mkdir(exist_ok=True)
    with (OUT/"summary.csv").open(encoding="utf-8-sig") as f:
        summary=list(csv.DictReader(f))
    assert len(summary)==8
    traces=[]
    table="<table><tr>"+"".join("<th>"+n+"</th>" for n in
        "噪声dB 探索 控制 成功 全采 采集% 服务% 交付/MJ 接近m/s 覆盖% 有效定位 百米内 中位m P95m".split())+"</tr>"
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for b,arm in enumerate(ARMS):
        for k,mode in enumerate(MODES):
            label=("独立","持续")[b]+("无辅助","保持辅助")[k]
            group=[s for s in summary if s["arm"]==arm and s["mode"]==mode]
            assert [s["sigma"] for s in group]==["2","5"]
            for ax,name in zip(axes,("collected","median")):
                ax.plot([2,5],[float(s[name]) for s in group],marker="o",label=label)
    for ax,title in zip(axes,("平均采完节点数","定位误差中位数 m")):
        ax.set_title(title)
        ax.set_xticks([2,5])
        ax.set_xlabel("测量噪声标准差 dB")
        ax.legend(fontsize=8)
    for ext in ("png","svg"):
        fig.savefig(DEST/("summary."+ext),dpi=200)
    for row in summary:
        arm,mode,s=row["arm"],row["mode"],row["sigma"]
        assert int(row["win"])==int(row["full"])==0 and int(row["steps"])==30000
        cells=[s,("独立","持续")[list(ARMS).index(arm)],("无辅助","保持辅助")[MODES.index(mode)],
               "0/50","0/50",5*float(row["collected"]),float(row["service"]),0,
               float(row["approach"]),float(row["coverage"]),row["valid"],row["close"],
               float(row["median"]),float(row["p95"])]
        table+="<tr>"+"".join(f"<td>{v:.3f}</td>" if isinstance(v,float) else f"<td>{v}</td>" for v in cells)+"</tr>"
        stem=f"{arm}-{mode}"
        src=CACHE/s
        for ext in (".json",".npz"):
            copyfile(src/(stem+ext),DEST/(s+"-"+stem+ext))
        scores=json.loads((src/(stem+".json")).read_text())
        assert len(scores["scores"])==int(row["four"])
        buf=[]
        with np.load(src/(stem+".npz")) as d:
            for i,left in enumerate(d["left"]):
                r=scores["rows"][i]
                assert r["seed"]==23000+i and r["reason"]=="timeout"
                assert (left[-1]<=1e-8).sum()==r["collected"]
                events=[[int(t+1),int(j),left[t+1,j]] for t,j in zip(*np.where(np.diff(left,axis=0)!=0))]
                buf.append(dict(nodes=d["nodes"][i].tolist(),need=left[0].tolist(),
                                pos=d["pos"][i].round(3).tolist(),events=events))
        assert len(traces)==4*("2","5").index(s)+2*list(ARMS).index(arm)+MODES.index(mode)
        traces.append(buf)
    page=Path(__file__).with_name("review41.html").read_text(encoding="utf8")
    page=page[:page.index("<small>")]+"""<small>V2.3 E50 · 冻结推理 · 未审查</small>
<h1>测量噪声下的搜索和定位</h1>
<p>DJI M3E · 600 m · 固定询问 · PPO 种子 42 · E37 末轮各 12000 步。每条件 50 张配对开发图，全部超时。单种子无法估计跨种子波动。定位为首次四条记录的离线诊断，真值不进入控制。交付按节点/MJ，接近速度按全部合资格步计算。</p>
<section>"""+table+"""</table><img alt="采集与定位" src="data:image/png;base64,IMAGE_DATA"></section>
<section><h2>同图回放</h2><label>探索<select id="policy"><option>独立</option><option>持续</option></select></label>
<label>噪声<select id="variant"><option>2 dB</option><option>5 dB</option></select></label>"""+page[page.index("<label>开发图"):]
    page=page[:page.index("<section><h2>训练与末轮评估")]+page[page.index("<script>"):]
    page=page.replace("E37–41","E50").replace("蓝线 独立","蓝线 无辅助").replace("橙线 持续","橙线 保持辅助")
    page=page.replace('<select id="arm"><option>独立</option><option>持续</option>', '<select id="arm"><option>无辅助</option><option>保持辅助</option>')
    page=page.replace("const data=TRACE_DATA,","let data;const all=TRACE_DATA,").replace("function draw(){","function draw(){const b=4*$('variant').selectedIndex+2*$('policy').selectedIndex;data=all.slice(b,b+2);")
    page=page.replace("['tick','map'","['policy','variant','tick','map'").replace("E41-","E50-")
    page=page.replace("map,arm,step","map,policy,sigma,mode,step").replace("Number(sel.value),i,t","Number(sel.value),$('policy').selectedIndex,[2,5][$('variant').selectedIndex],i,t")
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
    for name in ("plan.md","report.md","pairs.csv","summary.csv","config.yaml","tests.txt"):
        copyfile(OUT/name,DEST/name)
    (DEST/"README.md").write_text("打开 report.html。导出 policy 0 独立、1 持续，mode 0 无辅助、1 保持反射。NPZ 按地图 23000 到 23049，pos 和 nodes 单位米，left 剩余秒数，actions 为实际指令，steps 为步数。界面坐标显示毫米。JSON scores 为首次四条时的节点定位误差米、步号及是否仍需服务。来源 E37 16d12ea，方案 f2d249d。",encoding="utf8")
    archive=DEST.parent/(DEST.name+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in DEST.iterdir():
            if p.suffix in {".csv",".md",".png",".svg",".npz",".txt",".yaml",".json",".html"}:
                z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        print(len(z.namelist()),archive.stat().st_size)


if __name__=="__main__":
    build()
