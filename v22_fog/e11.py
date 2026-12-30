"""CPU-only, fixed E11 matrix. Run from the project root."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import numpy as np
from uav_cont.energy import return_cost
from uav_cont.geometry import serve
from v221_fog.opportunity import Opportunity
from .config import FogConfig
from .maps import map_hashes, MapRegistry
from .fog_env import FogEnv
from .e11_metrics import Audit, flags
from .e11_policy import ask, p0, Fixed, FrontierPolicy

OUT = Path('experiments/V2.2/E11_search_audit')
C = json.loads((OUT/'config.yaml').read_text())
BASE = FogConfig.from_json(json.dumps(C['base']))
DEV = range(23000, 23050)
CLUSTER = range(211000, 211050)


def save(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def layout(seed):
    if seed not in CLUSTER:
        raise ValueError('not an E11 cluster seed')
    rng = np.random.Generator(np.random.PCG64(seed))
    edge = 'SNSNWSNSNE'[seed % 10]
    k = int(rng.integers(14, 21))
    pitch, along, inset = rng.uniform(1, 5), rng.uniform(320, 3680), rng.uniform(15, 65)
    j = np.arange(k)
    a, b = along+(j % 5-2)*pitch, inset+(j//5-1.5)*pitch
    if edge in 'NE':
        b = 4000-b
    xy = np.vstack((np.column_stack((a,b) if edge in 'NS' else (b,a)),
                    rng.uniform(700,3300,(20-k,2))))
    seconds = np.r_[rng.uniform(4.5,5,k), rng.uniform(2,5,20-k)]
    return xy, seconds, dict(edge=edge,k=k,pitch=pitch,along=along,inset=inset)


def register():
    rows = []
    for seed in CLUSTER:
        xy, sec, params = layout(seed)
        rows.append(dict(seed=seed, **params, **map_hashes(xy,sec)._asdict(),
                         xy=json.dumps(xy.tolist()), service_s=json.dumps(sec.tolist())))
    for key in ('combined','coordinates','demands'):
        assert len({r[key] for r in rows}) == 50
    save('maps_cluster50.csv', rows)


class AuditEnv(FogEnv):
    """Detection is unchanged. Only the separate split arm uses 300 m for serve."""
    def __init__(self, scene, *, exact=False):
        self.exact = exact
        rd, self.rc = C['scenes'][scene]
        self.scene = scene
        super().__init__(replace(BASE, radius_m=rd), split='dev', audit=True)

    def _load_map(self, seed):
        if self.scene == 'cluster':
            return layout(seed)[:2]
        if self.exact:
            from .e11_identity import archived
            return archived(seed)[:2]
        return super()._load_map(seed)

    def _answer(self, window):
        self.at = self.steps*2.5+window.end_s
        return super()._answer(window)

    def _receive(self, times, path):
        if self.scene != 'split':
            return super()._receive(times, path)
        self.stats.receive(times, path, self._targets, self.rc)
        ids = np.flatnonzero(self.discovered & (self.left_s > 0))
        if not len(ids):
            return 0.
        left = self.left_s[ids]
        used = serve(times, path, self._targets[ids], self.rc, left)
        self.left_s[ids] = left
        return used

    def reset(self, *, seed):
        frame, info = super().reset(seed=seed)
        if self.scene == 'split':
            pause = self.stats.pause
            self.stats.pause = lambda t,p,xy,r,left: pause(t,p,xy,self.rc,left)
        self.at = None
        return frame, info


def episode(scene, seed, arm, tape=None, *, exact=False):
    env = AuditEnv(scene, exact=exact)
    frame, _ = env.reset(seed=seed)
    rd, rc = C['scenes'][scene]
    policy = (FrontierPolicy() if arm == 'Frontier' else
              Fixed(rd,rc,arm == 'Stage') if arm in ('Stage','Fixed') else p0(rd,rc))
    forced = arm.startswith('T')
    if forced != (tape is not None):
        raise ValueError('tape mismatch')
    optional = forced or arm.startswith('Q')
    if optional:
        env.poll = Opportunity()
    audit = Audit()
    points, actions, events, slack = [env.pos.tolist()], [], [], {}
    prev_area = prev_dist = 0.
    while not env.done and (not forced or env.steps < len(tape)):
        pos, vel, nodes = env.pos.copy(), env.vel.copy(), env.visible()
        if forced:
            action = tape[env.steps]
        elif arm == 'Frontier':
            action = policy.act(pos,vel,nodes,frame.cov40,rd,rc)
        else:
            action = policy.act(pos, vel, nodes)
        if optional:
            env.poll.choose(bool(ask(int(arm[1]),pos,frame.cov40,nodes,rc)))
        before = frame.cov40
        frame, _, _, _, i = env.step(action)
        points.append(env.pos.tolist())
        actions.append(action)
        area, dist = env.stats.query_cells, i['distance_m']
        audit.record(pos,env.pos,before,dist-prev_dist,area-prev_area,i['new_cells'],
                     i['new_found'],env.at,i)
        prev_area, prev_dist = area, dist
        if i['query_completed'] or i['dt_rx_s'] or i['k_done'] or (optional and env.poll.used is False):
            events.append([env.steps,i['found_nodes'],i['collected_nodes'],i['rx_s'],
                           i['covered_cells'],i['query_s']])
        if i['found_nodes'] == 20 and not slack:
            tleft = 1500-i['elapsed_s']
            slack = dict(service_left_s=env.visible().left_s.sum(), time_left_s=tleft,
                         energy_left_J=env.remaining,
                         direct_slack_s=tleft-max(0.,np.linalg.norm(env.pos)-20)/20,
                         direct_slack_J=env.remaining-return_cost(env.spec,env.pos))
    row = env.stats.finish(i)
    marks, windows = audit.summary(points)
    reason = i['reason'] or 'tape_end'
    row.update(flags(i['found_nodes'],i['collected_nodes'],reason))
    row.update(marks, **slack, reason=reason, skipped=env.poll.skipped if optional else 0,
               speed=i['distance_m']/i['elapsed_s'], collection=i['collected_nodes']/20)
    key = dict(scene=scene,arm=arm,seed=seed)
    hashes = map_hashes(env._targets,env._required_s)._asdict()
    assert abs(sum(audit.parts['all'].values())-row['r_train']) < 1e-7
    assert abs(env.spec.task_available_energy_j-env.remaining-i['total_energy_j']) < 1e-6
    assert audit.found == i['found_nodes'] and audit.covered == i['covered_cells']
    trace = dict(**key, xy=env._targets.tolist(), seconds=env._required_s.tolist(),
                 path=points, actions=np.array(actions).tolist(), events=events)
    return (dict(**key,**hashes,**row), [dict(**key,**w) for w in windows],
            [dict(**key,mode=k,**v) for k,v in audit.parts.items() if k != 'all'], trace)


def main(smoke):
    start = time.monotonic()
    print(datetime.now().astimezone(),platform.platform(),platform.python_version(),np.__version__,
          'CPU workers=1 updates=0 CU=0 smoke=',smoke,flush=True)
    for line in (OUT/'freeze.txt').read_text().splitlines()[2:]:
        sha, name = line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha
    if not smoke:
        register()
    rows, windows, terms = [], [], []
    with gzip.open(OUT/('smoke.jsonl.gz' if smoke else 'tracks.jsonl.gz'),'wt') as f:
        for scene in C['scenes']:
            seeds = CLUSTER if scene == 'cluster' else DEV
            arms = C['arms']+(C['extra'] if scene in ('dev','cluster') else [])
            for seed in (seeds[:1] if smoke else seeds):
                for arm in arms:
                    r,w,b,t = episode(scene,seed,arm,tape if arm.startswith('T') else None)
                    if arm == 'P0':
                        tape, base = t['actions'], r
                    elif arm == 'T0':
                        assert all(r[k] == v for k,v in base.items() if k != 'arm')
                    assert base['combined'] == r['combined']
                    rows.append(r)
                    windows.extend(w)
                    terms.extend(b)
                    f.write(json.dumps(t,allow_nan=False,separators=(',',':'))+'\n')
                    if smoke:
                        print(scene,seed,arm,r['steps'],r['found_nodes'],r['collected_nodes'],r['reason'])
                if seed%10 == 9:
                    print(scene,seed,len(rows),round(time.monotonic()-start,2),'s',flush=True)
    assert len(rows) == (28 if smoke else C['episodes'])
    if not smoke:
        save('episodes.csv',rows)
        save('windows.csv',windows)
        save('reward_modes.csv',terms)
    print(datetime.now().astimezone(),'PASS',len(rows),'steps',sum(r['steps'] for r in rows),
          'elapsed_s',round(time.monotonic()-start,3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args().smoke)
