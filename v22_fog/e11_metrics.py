"""E11 evaluation only. No metric is used for policy control."""
from collections import Counter
import numpy as np
from .config import REWARDS as R
from .sense import sectors

DIR = np.column_stack((np.cos(np.arange(8)*np.pi/4), np.sin(np.arange(8)*np.pi/4)))


def reward_parts(i):
    scale = R.eval_scale
    parts = dict(step=R.step, rotor=-scale*R.energy*i['step_flight_j'],
                 link=-scale*R.energy*(i['step_energy_j']-i['step_flight_j']),
                 collect=scale*R.collect*i['k_done'], rx=R.rx_per_s*i['dt_rx_s'],
                 wall=scale*R.wall*i['hit_wall'], terminal=scale*i['terminal'],
                 coverage=i['coverage_bonus'], discovery=i['discovery_bonus'])
    for phase in ('collect', 'return'):
        parts['shape_'+phase] = ((R.train_shaping+scale*R.eval_shaping)*i['shaping']
                                 if i['phase_start'] == phase else 0.)
    if abs(sum(parts.values())-i['r_train']) > 1e-8:
        raise AssertionError('reward mismatch')
    return parts


def behavior(points):
    p = np.asarray(points)
    delta = np.diff(p, axis=0)
    d = np.linalg.norm(delta, axis=1)
    turn = (delta[1:]*delta[:-1]).sum(1) <= np.cos(np.pi/4)*d[1:]*d[:-1]
    turn &= (d[1:] >= 1e-6) & (d[:-1] >= 1e-6)
    revisit = np.zeros(len(d), bool)
    for j in range(60, len(p)):
        diff = p[:j-59]-p[j]
        revisit[j-1] = np.min(diff[:, 0]**2+diff[:, 1]**2) <= 10000
    return dict(still=int((d < 1e-6).sum()), revisit=int(revisit.sum()),
                turn=int(turn.sum()), revisit_n=max(len(d)-59, 0))


def hit_h(events):
    t = np.vstack((np.zeros(5), np.cumsum(events, axis=0)))
    wall, explore, cells, new, rx = (t[40:]-t[:-40]).T
    return int(np.any((wall >= 32) & (explore == 40) & (cells < 160)
                      & (new == 0) & (abs(rx) < 1e-8)))


def classify(found, done, reason):
    if reason in ('success', 'energy', 'landing_energy'):
        return reason
    if found < 20:
        return 'not_found_all'
    return 'incomplete_service' if done < 20 else 'no_return'


def flags(found, done, reason):
    return dict(D20=int(found == 20), F=int(done == 20), W=int(reason == 'success'),
                failure=classify(found, done, reason))


class Audit:
    def __init__(self):
        self.rows, self.events, self.marks = [], [], {}
        self.parts = {k: Counter() for k in ('all', 'fast', 'slow', 'receiving')}
        self.discount = 0.

    def record(self, pos, end, cov, dist, area, cells, fresh, at, info=None):
        t = len(self.rows)+1
        for m in (5, 10, 15, 20):
            if fresh and self.found < m <= self.found+fresh:
                self.marks[f't{m}'] = t
                self.marks[f's{m}'] = at
        self.found += fresh
        self.covered += cells
        delta = end-pos
        norm = np.linalg.norm(delta)
        cosine = np.nan
        if norm >= 1e-6 and self.found-fresh < 20:
            scores = sectors(pos, cov)
            if scores.max() > 0:
                cosine = float((DIR[scores == scores.max()] @ delta).max()/norm)
        flight = wall = np.nan
        if info is not None:
            flight, wall = info['step_flight_j'], info['hit_wall']
            self.events.append([wall, info['phase_start'] == 'explore', cells,
                                fresh, info['dt_rx_s']])
            parts = reward_parts(info)
            self.parts['all'].update(parts)
            mode = 'receiving' if info['dt_rx_s'] else 'fast' if dist >= 25 else 'slow'
            self.parts[mode].update(parts)
            self.parts[mode]['n'] += 1
            self.discount += .99**(t-1)*info['r_train']
        self.rows.append((dist, area, cells, fresh, cosine, flight, wall))
        if t <= 450:
            self.marks.update(cov450=self.covered/160000, found450=self.found,
                              D20_450=int(self.found == 20))

    found = covered = 0

    def summary(self, points):
        a = np.array(self.rows)
        windows = []
        for i in range(0, len(a), 120):
            block = a[i:i+120]
            dist, area, cells, fresh, _, flight, wall = block.sum(axis=0)
            n = len(block)
            windows.append(dict(start=i+1, n=n, distance_m=dist, speed=dist/(2.5*n),
                                new_cells=cells, new_points=fresh, repeat_cells=area-cells,
                                repeat=1-cells/area if area else None,
                                cells_km=cells*1000/dist if dist else None,
                                power_W=flight/(2.5*n) if self.events else None,
                                wall_rate=wall/n if self.events else None))
        cos = a[:, 4]
        count = int(np.isfinite(cos).sum())
        marks = dict(self.marks, **behavior(points), cos_n=count,
                     cosine=np.nanmean(cos) if count else None)
        if self.events:
            marks.update(H=hit_h(self.events), return99=self.discount,
                         tail_wall=a[-120:, 6].mean(),
                         **{'r_'+k:v for k,v in self.parts['all'].items()})
        return marks, windows
