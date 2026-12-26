from figures import *
import zipfile,base64,subprocess,hashlib
raw={};table='';folder=Path(__file__).resolve().parents[3]/'outputs/V22'
for k,d in ds.items():
 r=np.load(k+'_return.npy')
 raw[k]=dict(original=np.round(d[:,:,[4,5,6,7,8,9,14,21,22]],5).tolist(),probe=np.round(r[:,:,:2],2).tolist())
 flags=hit(d)
 table+=f'<tr><th>{k}</th><td>{(d[:,:120,4:6]>0).all(2).mean():.1%}</td><td>{d[:,-1,21].mean():.2f}</td><td>{d[:,-1,22].mean():.2f}</td><td>{d[:,:,8].sum(1).mean():.1f}</td><td>{d[:,-120:,8].sum(1).mean():.1f}</td><td>{(flags>0).sum()}/50</td><td>{edge(r[:,-1,:2]).sum()}/50</td></tr>'
raw['scan']=[np.round(row['path'],2).tolist() for row in base]
alert=[]
for p in sorted(folder.glob('E0[345]/logs/*/alerts.jsonl')):
 a=[i for i in map(json.loads,p.read_bytes().splitlines()) if i['kind']=='circling']
 for row in a:
  alert.append(dict(arm=p.parent.name[0],**{x:row[x] for x in ['steps','map_seed','lane','path_m','distance_m','span_m','pause']}))
Path('windows.json').write_text(json.dumps(alert),encoding='utf8')
html=r"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>UAV4000 · 贴边与绕圈诊断</title>
<style>
body{background:#f1f5f7;color:#173548;font:16px/1.8 system-ui,"Microsoft YaHei";margin:3vw auto;padding:0 3%;max-width:1070px}h1{font-size:clamp(25px,4vw,40px);line-height:1.35;margin:12px 0}h2{font-size:23px;margin:5px 0}section{padding:clamp(14px,3vw,30px);margin-top:24px;background:white;border:1px solid #dbe5eb;border-radius:16px}strong,small{color:#06685b}img{width:100%}select,input,button{font:inherit;accent-color:#06685b}select,button{border:1px solid #bccfd8;border-radius:6px;background:white;padding:4px 10px;color:inherit}table{border-collapse:collapse;white-space:nowrap;width:100%;font-size:14px}td,th{text-align:right;padding:8px;border-bottom:1px solid #dce6ee}th{color:#155769}small{font-size:14px}canvas{max-width:100%;height:auto}article{display:flex;gap:20px;align-items:center;flex-wrap:wrap}aside{flex:1;min-width:240px}label{display:inline-block;margin:5px 10px 5px 0}#facts,#af{white-space:pre-line;background:#f1f6f8;padding:15px}input[type=range]{width:88%}p{margin:12px 0}
</style>
<small>UAV4000　 /　V2.2　 /　E03 · E04 · E05　 /　只读诊断</small>
<h1>起飞后方向相似，触边后仍向外飞</h1>
<p>种子 42 · PPO · M3E · R600 · 每回合 600 步。A 为原奖励，B 修改采集阶段距离，C 将覆盖奖上限减半。六次开发验证重复使用地图 23000–23049。冻结模型逐步回放，180,000 步坐标及 300 个回合训练总奖励与存档完全一致。未使用独立测试图。</p>
<section><h2>01　从基地到边界</h2><img src="data:image/png;base64,FIG" alt="六个检查点的轨迹叠加。前三组向右上方聚集，B 末轮向上边界聚集。">
<div style="overflow:auto"><table><tr><th>千步</th><th>早期右上指令</th><th>发现/图</th><th>采完/图</th><th>触边步/图</th><th>末120步触边</th><th>规则命中</th><th>干预后靠边</th></tr>TABLE</table></div>
<p>早期方向按前 120 步两维动作均大于零计算。发现和采完分别按节点数统计，每图 20 个。触边指物理子步有越界截断。“规则命中”和“干预后靠边”为下文的事后诊断。B160 虽离开右上角，仍有 49 张图的最后 120 个位置全部在上边界 250 米内。所有验证回合均因未找全节点而超时。</p></section>
<section><h2>02　把指令与实际运动分开看</h2>
<label>模型 <select id="model"></select></label><label>地图 <select id="map"></select></label>
<article><canvas width=450 height=450 id="world" aria-label="开发地图实际路线及可选干预对照"></canvas><aside>
<label><input id="push" type=checkbox checked>橙色虚线 · 短暂向中心飞</label><br>
<label><input id="scan" type=checkbox>绿色点线 · 完整扫描策略</label>
<p>蓝线为原开发轨迹，蓝点为当前步终点。虚线、点线均为另做的仿真，显示完整路线。</p><label>查看第 <b id="idx"></b> 步</label>
<input aria-label="回合时间步" id="at" type=range min=1 max=600 value=520><br>
<button id="back">上一步</button> <button id="next">下一步</button>
<div id="facts"></div></aside></article>
<p>指令为模型两维输出乘 20 m/s，本次验证指令模长均未达到限速。实际平均速度按本步净位移除以 2.5 秒计算，同时受加速度和地图边界约束。A40 最后 6,000 个验证步全部停在 (4000,4000)，没有一次询问或数据接收。</p>
<p><strong>短时干预。</strong>重放同图前 400 步，第 401–420 步持续指向地图中心，随后放回原策略。300 条轨迹在第 420 步都离开了 250 米边界带。A40、B40、C40 的 150 条轨迹到最后全部重新靠边。B80、B160 结果不同，说明部分模型对路径历史敏感。没有修改权重，未声称这是一种可部署方案。</p>
<p><strong>可行性对照。</strong>用已有 ScanPolicy 从起点按条带扫描，只使用位置、速度与已发现节点。相同的 50 张图全部采完并安全返航，耗时 443–491 步，平均 472.6 步，无触边。它有人工规划，单列作任务可行性参考。</p></section>
<section><h2>03　训练时的 150 个绕圈告警窗口</h2><select style="max-width:100%" id="window"></select>
<article><canvas width=400 height=400 id="local" aria-label="训练窗口局部轨迹"></canvas><aside><div id="af"></div><p>绿色为起点，橙色为终点。每个窗口单独等比例放大，灰色为地图外。窗口内连续 120 步未接收数据，跨度为包围盒对角线。累计路程按相邻步末位置累加。</p></aside></article>
<p>A、B、C 分别记录 38、56、56 个窗口，其中 38、38、56 个完整落在右上角 250 m × 250 m 内。窗口数受训练时长影响。告警要求跨度不超过 250 m 且路程至少为 300 m 和跨度三倍中的较大值，所以贴墙折返也可能被归入绕圈。静止贴墙有单独分类。</p>
<p>A 暂停时第 10 路保留了末 44 步的采样动作和输入。复算均值始终指向右上方，实际采样只有 17 步同时指向右上。该路整个 120 步走了 755.7 m，首尾仅相隔 34.7 m。断点只保留部分动作，不能把均值推断为每一步的真实采样。</p></section>
<section><h2>04　怎样打破循环</h2>
<p><strong>先识别。</strong>最近 40 步始终处于探索，至少 32 步触边，无新发现、无接收且新增覆盖小于 160 个细格（全图 0.1%），先记录告警。该规则在已有 300 条失败轨迹中命中 282 条，在 50 条扫描轨迹中为零。阈值由本批数据提出，不代表独立检验。另保留内圈无进展检测，排除正常服务、返航和有新覆盖的沿边扫描。</p>
<p><strong>优先修改探索输入。</strong>先比较显式四边余量和世界系八方向新增可询问面积。按速度、加速度和下一次询问距离预测短轨迹，用已覆盖图估计新增面积，未知节点和真实需求不得输入。让策略自行选方向，分别对比有无边界特征和覆盖特征。若做规则接管，另列辅助组。</p>
<p><strong>再验证奖励。</strong>在相同观察下，单独测试按未执行的向外法向速度或越界距离分级扣分。保留实际接收、首次发现、已有覆盖上限、成功与返航规则。不能把沿边飞行一概惩罚。辅助控制可用持续扫描和去重记忆，单次推离不足以解决。</p>
<p>主要指标仍是安全成功率、全采率及采集率。额外记录末段外推占比、无进展时长、脱困后再次贴边、脱困后新增发现和实际接收。至少三个配对训练种子再判断能否推广。所有建议尚未训练。</p></section>
<script>
const D=PAYLOAD,W=WINDOWS,$=id=>document.getElementById(id),sel=$('model'),m=$('map'),at=$('at'),win=$('window');
for(let k of Object.keys(D))if(k!='scan')sel.add(new Option(k,k));for(let i=0;i<50;i++)m.add(new Option(i+23000,i));
function plane(id,x,y,w){let c=$(id).getContext('2d'),side=c.canvas.width,U=side-64,X=a=>44+U*(a-x)/w,Y=b=>side-40-U*(b-y)/w;c.fillStyle='#e6eef1';c.fillRect(0,0,side,side);c.fillStyle='white';c.fillRect(X(0),Y(4000),4000*U/w,4000*U/w);c.fillStyle='#425d68';c.font='12px system-ui';c.lineWidth=1;c.strokeStyle='#dce5ec';for(let i=0;i<=4;i++){let a=x+w*i/4,b=y+w*i/4;c.beginPath();c.moveTo(X(a),24);c.lineTo(X(a),side-40);c.moveTo(44,Y(b));c.lineTo(side-20,Y(b));c.stroke();c.fillText(Math.round(a),X(a)-12,side-17);c.fillText(Math.round(b),6,Y(b)+4)}
return {line:(p,color,dash=[])=>{c.setLineDash(dash);c.strokeStyle=color;c.lineWidth=2;c.beginPath();p.forEach(([a,b])=>c.lineTo(X(a),Y(b)));c.stroke();c.setLineDash([])},dot:([a,b],color)=>{c.fillStyle=color;c.beginPath();c.arc(X(a),Y(b),5,0,Math.PI*2);c.fill()}}}
function draw(){let v=D[sel.value],i=+m.value,t=+at.value,r=v.original[i],p=[[0,0],...r.map(a=>a.slice(2,4))],g=plane('world',0,0,4000);g.line(p,'#165e93');if($('scan').checked)g.line(D.scan[i],'#07705d',[3,4]);if($('push').checked)g.line(v.probe[i],'#b74907',[7,5]);g.dot(p[t],'#165e93');$('idx').textContent=t;let a=r[t-1],pair=q=>q.map(z=>z.toFixed(2)).join('，');$('facts').textContent='位置（米）  '+pair(p[t])+'\n指令（米/秒）  '+pair(a.slice(0,2).map(z=>z*20))+'\n实际（米/秒）  '+pair(p[t].map((z,j)=>(z-p[t-1][j])/2.5))+'\n'+['探索','采集','返航'][a[5]]+'　'+(a[4]?'触边':'未触边')+'　'+(a[6]?'完成询问':'无完成询问')+'\n发现 '+a[7]+'　采完 '+a[8]+'　总数 20'}
for(let el of [at,sel,m,$('scan'),$('push')])el.oninput=draw;$('back').onclick=()=>{at.stepDown();draw()};$('next').onclick=()=>{at.stepUp();draw()};draw();
W.forEach((a,i)=>win.add(new Option(a.arm+' · '+a.steps+' 步 · 第 '+a.lane+' 路 · 地图 '+a.map_seed+(a.pause?' · 暂停':''),i)));
win.value=W.findIndex(a=>a.pause);win.onchange=()=>{let r=W[+win.value],p=r.path_m,x=p.map(q=>q[0]),y=p.map(q=>q[1]),w=1.2*Math.max(Math.max(...x)-Math.min(...x),Math.max(...y)-Math.min(...y)),g=plane('local',Math.min(...x)-w/12,Math.min(...y)-w/12,w);g.line(p,'#165e93');g.dot(p[0],'#07705d');g.dot(p[120],'#b74907');$('af').textContent='窗口累计路程 '+r.distance_m.toFixed(1)+' m\n活动跨度 '+r.span_m.toFixed(1)+' m\n首尾净位移 '+Math.hypot(x[120]-x[0],y[120]-y[0]).toFixed(1)+' m'};win.onchange()
</script></html>""".replace('TABLE',table).replace('FIG',base64.b64encode(Path('routes.png').read_bytes()).decode()).replace('PAYLOAD',json.dumps(raw,separators=(',',':'))).replace('WINDOWS',json.dumps(alert,separators=(',',':')))
subprocess.run(['node','--check','-'],input=html.split('<script>')[1].split('</script>')[0].encode(),check=True)
Path('diagnosis.html').write_text(html,encoding='utf8')
print(len(html),len(alert),sum(sum(hit(d)>0) for d in ds.values()))

