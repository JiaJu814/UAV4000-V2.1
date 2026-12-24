"""Loopback, read-only projections of the scheduler's on-disk snapshot."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from numbers import Real
import os
from pathlib import Path
import shutil
import subprocess
from threading import Thread
import time
from urllib.parse import parse_qs, urlsplit
import uuid

from .alerts import stale, PERIOD


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, default=lambda v: v.item())


def _retry_permission(operation, *args):
    # Windows can briefly deny either side of an atomic replacement.
    for attempt in range(5):
        try:
            return operation(*args)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.025)


def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    with temp.open("x", encoding="utf8") as f:
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())
    _retry_permission(os.replace, temp, path)


def read(path, default=None):
    try:
        return json.loads(_retry_permission(path.read_bytes))
    except FileNotFoundError:
        return default


def append(path, item):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a", encoding="utf8") as f:
        f.write(encode(item) + "\n")


def tail(path, count=40):
    if count <= 0 or not path.is_file():
        return []
    with path.open("rb") as f:
        # Locate the line boundary even when the requested rows exceed 256 KiB.
        end = pos = f.seek(0, 2)
        remaining = count + 1
        while pos and remaining > 0:
            size = min(pos, 64 * 1024)
            pos -= size
            f.seek(pos)
            remaining -= f.read(size).count(b"\n")
        f.seek(pos)
        lines = f.read(end - pos).splitlines()[-count:]
    result = []
    for line in lines:
        try:
            result.append(json.loads(line))
        except (ValueError, UnicodeError):
            continue  # partial first or in-flight last line
    return result


def resources(root):
    import psutil
    result = dict(cpu_pct=psutil.cpu_percent(), ram_pct=psutil.virtual_memory().percent,
                  disk_gib=round(shutil.disk_usage(root).free / 2**30, 2))
    try:
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=1,
            stderr=subprocess.DEVNULL).splitlines()
        for line in lines:
            index, util, used, total = map(int, line.split(","))
            result.update({f"gpu{index}_pct": util, f"gpu{index}_used_mib": used,
                           f"gpu{index}_total_mib": total})
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result["gpu"] = "NA · nvidia-smi " + type(exc).__name__
    return result


def tensorboard(root):
    try:
        from tensorboard import program
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError("缺少 TensorBoard，停止派发。请核对 requirements.txt") from exc
    logdir = root / "tensorboard"
    logdir.mkdir(parents=True, exist_ok=True)
    tb = program.TensorBoard()
    tb.configure(argv=["tensorboard", "--host", "127.0.0.1", "--port", "0", "--logdir", str(logdir)])
    url = tb.launch()
    if not url:
        raise RuntimeError("TensorBoard 启动失败")
    return url, SummaryWriter


def scalars(writer, row):
    for key, value in row.items():
        if isinstance(value, Real) and key not in ("steps", "heartbeat", "attempt"):
            writer.add_scalar(key, float(value), row["steps"], walltime=row["heartbeat"])
    writer.flush()


def snapshot(root, selected=None, now=None):
    status = read(root / "logs/status.json")
    if status is None:
        return dict(state="未启动", jobs={}, stale=False)
    status["stale"] = stale(status, time.time() if now is None else now)
    if status["stale"]:
        status["warning"] = "心跳过期，可能异常退出。请核对 PID、队列锁与断点"
    jobs = status["jobs"]
    if selected not in jobs:
        selected = status.get("current")
    if (isinstance(selected, str) and selected in jobs and Path(selected).name == selected
            and selected not in ("", ".", "..")):
        logs = root / "logs" / selected
        status["selected"] = selected
        # Merge same-step events without connecting attempts across rollbacks.
        series = {}
        for item in tail(logs / "metrics.jsonl", 5000):
            if item["attempt"] == jobs[selected].get("attempt"):
                series.setdefault(item["steps"], {}).update(item)
        status["history"] = list(series.values())
        status["console"] = tail(logs / "console.jsonl", 3)
        status["events"] = tail(logs / "events.jsonl")
        status["alerts"] = tail(logs / "alerts.jsonl")
        latest = read(logs / "latest.json", {})
        if latest.get("steps") == jobs[selected].get("validation_step"):
            status["paths"] = latest.get("paths", [])
    return status


STYLE = """
body{font:15px system-ui;color:#173344;background:#f1f5f7;margin:3vw}
h1,h2{color:#075b56}select,button,input{padding:.45em;margin:.25em;max-width:100%}
pre,section,table{background:white;border-radius:8px;padding:1em;white-space:pre-wrap;
overflow-wrap:anywhere} th,td{text-align:left;padding:.5em;border-bottom:1px solid #ddd}
canvas{background:white;max-width:100%} strong{color:#ac3811}
"""
PLAYER = """
<h2>开发图轨迹 · 4000 m × 4000 m</h2>
<select id="maps" aria-label="地图及结果"></select><button id="play">播放 / 暂停</button>
<input type="range" min="0" value="0" id="slider" aria-label="轨迹步">
<button id="end">终点</button><span id="at"></span><br>
<canvas id="flight" width="400" height="400" aria-label="基地在左下角，蓝线为实际航迹"></canvas>
"""
PLAYER_JS = """
const $=id=>document.getElementById(id),fmt=v=>v==null?'NA':JSON.stringify(v,null,2);
let paths=[],timer=null;
function stop(){clearInterval(timer);timer=null}
function draw(){
 let r=paths[$('maps').selectedIndex], c=$('flight').getContext('2d'), t=+$('slider').value;
 c.clearRect(0,0,400,400);$('at').textContent='NA · 无轨迹';
 if(!r)return;
 let p=r.path_m.slice(0,t+1),[x,y]=p[p.length-1];
 c.strokeStyle='#126295';c.beginPath();p.forEach(([a,b])=>c.lineTo(a/10,400-b/10));c.stroke();
 c.fillStyle='#bf4c21';c.fillRect(x/10-3,397-y/10,6,6);
 if(Number.isFinite(r.radius_m)&&r.radius_m>0){
  c.beginPath();c.arc(x/10,400-y/10,r.radius_m/10,0,Math.PI*2);c.strokeStyle='#98b6a3';c.stroke()
 }
 let left=Number.isFinite(r.horizon)?r.horizon-t:'NA';
 $('at').textContent=t+' 步 · '+t*2.5+' s · 剩余 '+left+' 步 · 通信半径 '+(r.radius_m??'NA')+' m'
}
function choose(){stop();let r=paths[$('maps').selectedIndex];$('slider').max=r?r.path_m.length-1:0;
 $('slider').value=$('slider').max;draw()}
function replay(rows){paths=rows.filter(r=>r.path_m?.length);$('maps').replaceChildren(
 ...paths.map(r=>new Option(r.map_seed+' · '+r.reason)));choose()}
$('maps').onchange=choose;$('end').onclick=choose;$('slider').oninput=draw;
$('play').onclick=()=>{if(timer)return stop();let s=$('slider');if(s.value==s.max)s.value=0;
 timer=setInterval(()=>{s.value=+s.value+1;draw();if(s.value==s.max)stop()},70)};
function plot(canvas,rows,key){
 let c=canvas.getContext('2d'),vals=rows.filter(r=>Number.isFinite(r[key]));
 c.clearRect(0,0,canvas.width,canvas.height);c.fillStyle='#163942';
 c.fillText(key+' · '+(vals.length?vals.at(-1)[key]:'NA'),6,13);if(!vals.length)return;
 let a=vals.map(r=>r[key]),lo=Math.min(...a),hi=Math.max(...a),last=vals.at(-1).steps||1;
 c.strokeStyle='#097e72';c.beginPath();vals.forEach(r=>{let x=8+284*r.steps/last,
 y=105-82*(r[key]-lo)/(hi-lo||1);c.lineTo(x,y);c.fillRect(x-1,y-1,3,3)});c.stroke();
 c.fillText('0 – '+last+' 步   范围 '+lo.toFixed(3)+' – '+hi.toFixed(3),5,124)
}
"""
PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>V22 只读监控</title>
<style>""" + STYLE + """</style><h1>V22 · 只读训练监控</h1><strong id="notice"></strong>
<pre id="summary"></pre><div id="filters"></div><select id="job" aria-label="作业"></select>
<pre id="detail"></pre><div id="charts"></div>
<p>横轴为累计交互步。reward 为最近一批结束回合的平均训练回报，loss 为更新损失。
full / win 为开发集全采 / 安全成功比例。NA 表示尚未采集或不可估计。</p>""" + PLAYER + """
<h2>队列与事件</h2><pre id="events"></pre><script>""" + PLAYER_JS + """
let last='',seq=0,keys=['algo','drone','radius_m','seed','mode','assistance','device','status'];
async function refresh(){
 const token=++seq;
 try{
 let res=await fetch('/status?job='+encodeURIComponent($('job').value),{cache:'no-store'});
 let d=await res.json();if(token!==seq)return;
 $('notice').textContent=d.stale?'数据过期 · 检查进程与最后心跳':'';
 let {jobs,history,paths:tracks,events,alerts,console:lines,selected,...rest}=d;
 $('summary').textContent=fmt(rest);
 let ids=Object.keys(jobs);
 for(let k of keys){
 let s=$(k);if(!s){s=document.createElement('select');s.id=k;s.onchange=refresh;
 s.setAttribute('aria-label',k);$('filters').append(s)}
 let old=s.value;s.replaceChildren(new Option(k+' · 全部',''),...
 [...new Set(Object.values(jobs).map(j=>String(j[k])))].map(v=>new Option(v,v)));
 s.value=old;ids=ids.filter(id=>!s.value||String(jobs[id][k])===s.value)
 }
 $('job').replaceChildren(...ids.map(id=>new Option(id,id)));
 if(ids.includes(selected))$('job').value=selected;
 if(ids.length&&$('job').value!==selected)return refresh();
 let id=$('job').value,j=jobs[id];
 $('detail').textContent=fmt(j);$('events').textContent=fmt({jobs,events:j?events:[],alerts:j?alerts:[],console:j?lines:[]});
 let series=(history||[]).filter(r=>r.attempt===j?.attempt);
 $('charts').replaceChildren(...['reward','loss','full','win','cpu_pct','ram_pct','gpu0_pct','gpu0_used_mib','disk_gib']
 .map(k=>{let c=document.createElement('canvas');c.height=130;plot(c,series,k);return c}));
 let stamp=[id,j?.attempt,j?.validation_step].join('/');if(last!==stamp){replay(j?tracks||[]:[]);last=stamp}
 }catch(e){$('notice').textContent='连接中断 · 数据过期'}
}
$('job').onchange=refresh;refresh();setInterval(refresh,""" + str(PERIOD * 1000) + """);
</script></html>"""


def server(root, port=8765):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                mime, data = "text/html", PAGE
            elif url.path == "/status":
                job = parse_qs(url.query).get("job", [None])[0]
                mime, data = "application/json", encode(snapshot(root, job))
            else:
                self.send_error(404)
                return
            body = data.encode()
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        if not port:
            raise
        print("监控端口不可用，改用系统分配端口", flush=True)
        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


@contextmanager
def live(root, port=8765):
    with server(root, port) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}/"
        finally:
            http.shutdown()
            thread.join()
