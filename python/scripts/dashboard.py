"""Read-only local dashboard. The trainer owns neither charts nor evaluation."""
import json
import math
import os
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Lock, Thread
from time import monotonic, time
from urllib.parse import quote
from urllib.request import Request, urlopen

from pydantic import PositiveInt
from pydantic.dataclasses import dataclass

from zoorkhaneh.config import CONFIG, PositiveFinite, Seed, parse_config


@dataclass(frozen=True, kw_only=True, config=CONFIG)
class DashboardConfig:
    uri: str = "http://127.0.0.1:3000"
    database: str = "zoorkhaneh"
    policy_url: str = "http://127.0.0.1:8080/policy"
    port: PositiveInt = 8090
    poll_seconds: PositiveFinite = 1.0
    eval_seconds: PositiveFinite = 15.0
    eval_episodes: PositiveInt = 10
    eval_seed: Seed = 12345
    evaluate: bool = True


FIELDS = ("target_updates", "submitted_updates", "completed_updates",
          "replay_size", "loss", "reported_at")


def decode_status(result):
    rows = result[0]["rows"]
    if not rows:
        return None
    row = rows[0]
    status = row if isinstance(row, dict) else dict(zip(FIELDS, row, strict=True))
    data = {field: int(status[field]) for field in FIELDS[:4]}
    loss = status["loss"]
    if isinstance(loss, dict):
        loss = loss.get("some")
    elif isinstance(loss, list):
        # SATS sums can also be encoded as [tag, value].
        loss = loss[1] if len(loss) == 2 and loss[0] == 0 else None
    data["loss"] = float(loss) if loss is not None else None
    if data["loss"] is not None and not math.isfinite(data["loss"]):
        data["loss"] = None
    data["reported_at"] = status["reported_at"]
    return data


def fetch_status(args):
    url = args.uri.rstrip("/") + "/v1/database/" + quote(args.database, safe="") + "/sql"
    headers = {"Content-Type": "text/plain"}
    token = os.environ.get("ZOORKHANEH_STDB_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    request = Request(url, ("SELECT " + ", ".join(FIELDS) + " FROM trainer_status").encode(),
                      headers, method="POST")
    with urlopen(request, timeout=5) as response:
        return decode_status(json.load(response))


class History:
    def __init__(self):
        self.lock = Lock()
        self.status = deque(maxlen=3600)
        self.evals = deque(maxlen=500)
        self.errors = {}
        self.environment = None
        self.last_report = None
        self.last_report_time = None
        self.generation = 0

    def add_status(self, row, now=None):
        now = time() if now is None else now
        with self.lock:
            self.errors.pop("trainer", None)
            if row["reported_at"] == self.last_report:
                return
            previous = self.status[-1] if self.status else None
            if previous and row["completed_updates"] < previous["completed_updates"]:
                self.status.clear()
                self.evals.clear()
                self.generation += 1
                previous = None
            point = dict(row, time=now, updates_per_s=None)
            if previous and now > previous["time"]:
                point["updates_per_s"] = (
                    (point["completed_updates"] - previous["completed_updates"])
                    / (now - previous["time"]))
            self.last_report = row["reported_at"]
            self.last_report_time = now
            self.status.append(point)

    def error(self, source, error):
        with self.lock:
            self.errors[source] = str(error)

    def read(self):
        with self.lock:
            return dict(status=list(self.status), evaluations=list(self.evals),
                        errors=self.errors.copy(), environment=self.environment,
                        last_report_time=self.last_report_time,
                        generation=self.generation)


def poll(args, history, stop):
    while not stop.is_set():
        try:
            row = fetch_status(args)
            if row is not None:
                history.add_status(row)
            else:
                history.error("trainer", "No trainer status reported yet")
        except Exception as error:
            history.error("trainer", error)
        stop.wait(args.poll_seconds)


def evaluate_loop(args, history, stop):
    # No GPU allocations or writes to replay. Every result is for one snapshot.
    import gymnasium as gym
    import jax
    import numpy as np
    from zoorkhaneh.actor_io import download
    from zoorkhaneh.collectors.gymnasium import ActionSpace, evaluate

    cpu = jax.devices("cpu")[0]
    last = None
    with jax.default_device(cpu):
        while not stop.is_set():
            started = monotonic()
            try:
                with history.lock:
                    generation = history.generation
                actor = download(args.policy_url, cpu)
                identity = (generation, actor.env, actor.model, actor.snapshot.version)
                if identity != last:
                    env = gym.make(actor.env)
                    try:
                        actions = ActionSpace(env.action_space)
                    finally:
                        env.close()
                    result = evaluate(actor.env, actor.model.build(), actions,
                                      actor.snapshot.actor, cpu, args.eval_episodes, args.eval_seed)
                    record = dict(time=time(), version=actor.snapshot.version,
                                  episodes=args.eval_episodes)
                    for key, mode in (("sample", "sample"), ("actor", "greedy")):
                        values = np.asarray(result[f"eval/{key}_returns"], dtype=float)
                        record[mode] = float(values.mean())
                        record[mode + "_std"] = float(values.std())
                        record[mode + "_returns"] = values.tolist()
                    with history.lock:
                        if generation == history.generation:
                            if history.environment not in (None, actor.env):
                                history.evals.clear()
                            history.environment = actor.env
                            history.evals.append(record)
                            last = identity
                with history.lock:
                    history.errors.pop("evaluation", None)
            except Exception as error:
                history.error("evaluation", error)
            stop.wait(max(0, args.eval_seconds - (monotonic() - started)))


def handler(history):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                payload, kind = PAGE.encode(), "text/html; charset=utf-8"
            elif self.path == "/api/state":
                payload = json.dumps(history.read(), allow_nan=False).encode()
                kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass
    return Handler


def main():
    os.environ["JAX_PLATFORMS"] = "cpu"
    args = parse_config(DashboardConfig)
    history, stop = History(), Event()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(history)) as server:
        Thread(target=poll, args=(args, history, stop), daemon=True).start()
        if args.evaluate:
            Thread(target=evaluate_loop, args=(args, history, stop), daemon=True).start()
        print(f"Cerberus dashboard: http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cerberus · Training monitor</title>
<style>
:root{color-scheme:dark;--bg:#11151b;--panel:#1b222c;--line:#34404f;--muted:#a3afbf;--ink:#edf2f7;--cyan:#59d5c6;--orange:#f6b56c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:28px}header{display:flex;justify-content:space-between;align-items:center;margin-bottom:24px;gap:12px}
h1{font-size:26px;margin:0 0 5px}h2{font-size:15px;margin:0 0 12px}p{color:var(--muted);margin:5px 0}
#health{font-size:13px;color:var(--muted);text-align:right}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:17px}
.label{color:var(--muted);font-size:12px}.value{font-size:27px;font-weight:650;font-variant-numeric:tabular-nums;margin:5px 0}.sub{color:var(--muted);font-size:12px}
.track{height:5px;background:var(--line);border-radius:4px;margin-top:12px;overflow:hidden}.track div{height:100%;background:var(--cyan);width:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px}.wide{grid-column:1/-1}
svg{display:block;width:100%;height:auto;overflow:visible}.legend{display:flex;gap:16px;color:var(--muted);font-size:12px;margin:8px 0}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
#errors{white-space:pre-wrap;color:var(--orange);margin-top:12px}a{color:var(--cyan)}
@media(max-width:800px){main{padding:15px}.cards{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}.wide{grid-column:auto}.value{font-size:22px}}
</style></head>
<body><main><header><div><h1>Cerberus</h1><p id="env">Independent training monitor</p></div><div id="health">Connecting…</div></header>
<section class="cards">
<div class="card"><div class="label">Completed updates</div><div class="value" id="updates">—</div><div class="sub" id="target">Target —</div><div class="track"><div id="progress"></div></div></div>
<div class="card"><div class="label">Optimizer throughput</div><div class="value" id="speed">—</div><div class="sub">updates / second</div></div>
<div class="card"><div class="label">Replay</div><div class="value" id="replay">—</div><div class="sub">valid edges</div></div>
<div class="card"><div class="label">Bellman residual loss</div><div class="value" id="loss">—</div><div class="sub">latest reported chunk</div></div>
</section>
<section class="grid">
<div class="panel wide"><h2>Frozen-policy evaluation</h2><p id="eval-summary">Waiting for the first evaluation…</p><div class="legend"><span><i class="dot" style="background:#59d5c6"></i>Sampled mean ± SD</span><span><i class="dot" style="background:#f6b56c"></i>Greedy mean ± SD</span></div><div id="returns"></div><p>Fixed evaluation seeds, no experience sent to replay. X-axis: policy update version.</p></div>
<div class="panel"><h2>Training loss</h2><div id="loss-chart"></div></div>
<div class="panel"><h2>Optimizer throughput</h2><div id="speed-chart"></div></div>
<div class="panel"><h2>Replay occupancy</h2><div id="replay-chart"></div></div>
<div class="panel"><h2>Latest sampled episode returns</h2><div id="distribution"></div><p>Individual returns from the most recent frozen snapshot.</p></div>
</section><div id="errors"></div><p>History starts when this dashboard launches. <a href="/api/state" target="_blank">Raw telemetry JSON</a></p></main>
<script>
const $=id=>document.getElementById(id), fmt=n=>n==null?'—':Number(n).toLocaleString('en-US',{maximumFractionDigits:0});
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const small=n=>Math.abs(n)>=1000000?(n/1000000).toFixed(2)+'M':Math.abs(n)>=1000?(n/1000).toFixed(1)+'k':Number(n.toPrecision(3)).toString();
function chart(id,series){
 const data=series.flatMap(s=>s.points).filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y)),W=640,H=230,L=60,R=16,T=12,B=32;
 if(!data.length){$(id).innerHTML='<p style="height:180px;display:grid;place-items:center">Waiting for data</p>';return;}
 let xmin=Math.min(...data.map(p=>p.x)),xmax=Math.max(...data.map(p=>p.x)),ymin=Math.min(...data.map(p=>p.y-(p.sd||0))),ymax=Math.max(...data.map(p=>p.y+(p.sd||0)));
 if(xmin===xmax){xmin-=1;xmax+=1}if(ymin===ymax){ymin-=1;ymax+=1}const pad=(ymax-ymin)*.07;ymin-=pad;ymax+=pad;
 const X=x=>L+(x-xmin)/(xmax-xmin)*(W-L-R),Y=y=>T+(ymax-y)/(ymax-ymin)*(H-T-B);
 let svg='<svg viewBox="0 0 '+W+' '+H+'" role="img">';
 for(let i=0;i<=4;i++){const y=ymin+(ymax-ymin)*i/4,x=xmin+(xmax-xmin)*i/4;svg+='<path d="M'+L+' '+Y(y)+'H'+(W-R)+'" stroke="#34404f" stroke-width=".7"/><text x="'+(L-8)+'" y="'+(Y(y)+4)+'" text-anchor="end" fill="#a3afbf" font-size="10">'+esc(small(y))+'</text><text x="'+X(x)+'" y="'+(H-9)+'" text-anchor="middle" fill="#a3afbf" font-size="10">'+esc(small(x))+'</text>'}
 for(const s of series){const ps=s.points.filter(p=>Number.isFinite(p.x)&&Number.isFinite(p.y));if(!ps.length)continue;
 if(ps.some(p=>p.sd!=null)){const band=[...ps.map(p=>[X(p.x),Y(p.y+(p.sd||0))]),...ps.slice().reverse().map(p=>[X(p.x),Y(p.y-(p.sd||0))])];svg+='<polygon points="'+band.map(p=>p.join(',')).join(' ')+'" fill="'+s.color+'" opacity=".10"/>'}
 if(!s.scatter)svg+='<polyline points="'+ps.map(p=>X(p.x)+','+Y(p.y)).join(' ')+'" fill="none" stroke="'+s.color+'" stroke-width="1.8" stroke-linejoin="round"/>';
 if(ps.length<=500||s.scatter)for(const p of ps)svg+='<circle cx="'+X(p.x)+'" cy="'+Y(p.y)+'" r="'+(s.scatter?3:2)+'" fill="'+s.color+'"><title>'+esc('x='+p.x+' · '+p.y.toFixed(3))+'</title></circle>';
 }$(id).innerHTML=svg+'</svg>';
}
async function refresh(){try{
 const response=await fetch('/api/state',{cache:'no-store'});if(!response.ok)throw Error(response.status);const d=await response.json(),s=d.status.at(-1),e=d.evaluations.at(-1);
 $('env').textContent=d.environment||'Independent training monitor';
 const age=d.last_report_time==null?null:Date.now()/1000-d.last_report_time;
 $('health').textContent=age==null?'Waiting for trainer':age>5?'Trainer telemetry stale · '+Math.round(age)+'s':s.completed_updates>=s.target_updates?'Trainer idle · live':'Trainer active · live';
 if(s){$('updates').textContent=fmt(s.completed_updates);$('target').textContent='Target '+fmt(s.target_updates)+' · '+fmt(s.submitted_updates-s.completed_updates)+' pending';$('speed').textContent=fmt(s.updates_per_s);$('replay').textContent=fmt(s.replay_size);$('loss').textContent=s.loss==null?'—':s.loss.toPrecision(4);$('progress').style.width=(s.target_updates?Math.min(100,s.completed_updates/s.target_updates*100):0)+'%'}
 const cyan='#59d5c6',orange='#f6b56c',points=(field)=>d.status.map(p=>({x:p.completed_updates,y:p[field]}));
 chart('loss-chart',[{color:cyan,points:points('loss')}]);chart('speed-chart',[{color:cyan,points:d.status.map(p=>({x:Math.round(p.time-d.status[0].time),y:p.updates_per_s}))}]);chart('replay-chart',[{color:cyan,points:d.status.map(p=>({x:Math.round(p.time-d.status[0].time),y:p.replay_size}))}]);
 chart('returns',[{color:cyan,points:d.evaluations.map(p=>({x:p.version,y:p.sample,sd:p.sample_std}))},{color:orange,points:d.evaluations.map(p=>({x:p.version,y:p.greedy,sd:p.greedy_std}))}]);
 $('eval-summary').textContent=e?'Policy '+fmt(e.version)+' · '+e.episodes+' episodes per mode · sampled '+e.sample.toFixed(1)+' · greedy '+e.greedy.toFixed(1):'Waiting for first evaluation…';
 chart('distribution',[{color:cyan,scatter:true,points:e?e.sample_returns.map((y,i)=>({x:i+1,y})):[]}]);
 $('errors').textContent=Object.entries(d.errors).map(([k,v])=>k+': '+v).join('\n');
 }catch(e){$('health').textContent='Dashboard connection lost';$('errors').textContent=String(e)}finally{setTimeout(refresh,1000)}}
refresh();
</script></body></html>"""

if __name__ == "__main__":
    main()
