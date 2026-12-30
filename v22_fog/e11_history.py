"""Read only archived development records. No actor, environment step or action recovery."""
import csv
import json
import numpy as np
from uav_cont.config import get_spec
from .e11 import OUT, DEV, save
from .e11_metrics import Audit, flags
from .e11_identity import archived
from .maps import map_hashes
from .polling import PollingState, in_lens
from .coverage import aggregate, update_coverage

E04 = OUT.parent/'E04_reward_B'
E06 = OUT.parent/'E06_sensing'/'pilot42'


def embedded(file, token):
    return json.JSONDecoder().raw_decode(file.read_text().split(token,1)[1])[0]


def read(file):
    with file.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def chord_metrics(path, xy):
    """Endpoint-only diagnostic. Ground truth enters only post-hoc discovery scoring."""
    points = np.asarray(path)
    assert points.shape == (601,2)
    grid = np.zeros((400,400), bool)
    cov = aggregate(grid)
    audit = Audit()
    poll = PollingState()
    seen = np.zeros(20,bool)
    clock = np.array([0.,2.5])
    for j,dist in enumerate(np.linalg.norm(np.diff(points,axis=0),axis=1)):
        win = poll.advance(clock,points[j:j+2],np.array([dist]))
        fresh = cells = area = 0
        at = None
        if win is not None and win.q_end is not None:
            hit = in_lens(xy,win.q_start,win.q_end,600)
            fresh = int((hit & ~seen).sum())
            seen |= hit
            cells, area = update_coverage(grid,win.q_start,win.q_end,600,with_area=True)
            at = j*2.5+win.end_s
        audit.record(points[j],points[j+1],cov,dist,area,cells,fresh,at)
        if cells:
            cov = aggregate(grid)
    marks, windows = audit.summary(points)
    marks.update(chord_coverage=audit.covered/160000,chord_found=audit.found)
    return marks, windows


def history():
    raw = embedded(E04/'report.html','const data=')['raw']
    paths = {(r['steps'],r['map_seed']):r['path_m'] for r in raw}
    routes = embedded(E06/'routes.html','const all=')
    rows, approx, windows = [], [], []
    for b,file in [(True,E04/'Y_raw.csv'),(False,E06/'none_maps.csv')]:
        for r in read(file):
            step = int(r['steps' if b else 'step'])
            if (b and step != 160000) or (not b and r['arm'] != 'DE0'):
                continue
            seed = int(r['map_seed'])
            assert seed in DEV and r['seed'] == '42' and r['reason'] == 'timeout'
            xy, seconds, _ = archived(seed)
            hashes = map_hashes(xy,seconds)._asdict()
            assert all(r[k] == v for k,v in hashes.items())
            key = dict(scene='dev',arm=('B' if b else 'DE0-')+str(step//1000)+'k',seed=seed)
            path = paths[step,seed] if b else routes['DE0'+str(step)]['maps'][str(seed)][0]
            marks, blocks = chord_metrics(path,xy)
            found = int(r['found_nodes']) if b else round(20*float(r['discovery']))
            done = int(r['collected_nodes']) if b else round(20*float(r['collection']))
            assert done <= found < 20
            coverage = float(r['coverage'])
            rx, walls = float(r['rx_s']), int(r['walls'])
            energy = float(r['total_energy_j' if b else 'energy_J'])
            cost = energy-get_spec('DJI M3E').takeoff_energy_j
            parts = dict(r_step=-120.,r_wall=-.2*walls,r_terminal=-10.,r_rx=1.2*rx,
                         r_collect=2*done,r_discovery=.4*found,r_coverage=8*coverage,
                         r_energy=-.0001*cost)
            row = dict(**key,**hashes,**flags(found,done,r['reason']),**parts,
                       source='archive',steps=600,reason=r['reason'],elapsed_s=1500.,
                       found_nodes=found,collected_nodes=done,collection=done/20,rx_s=rx,
                       service_fraction=float(r['service_fraction' if b else 'service']),
                       coverage=coverage,walls=walls,total_energy_j=energy,D20_450=0)
            if b:
                for k in ('distance_m','query_busy_s','query_overlap_eligible_s','rx_loss_same_path_s',
                          'r_eval','r_train','approach_m','approach_s'):
                    row[k] = float(r[k])
                # Timeout without landing. B replaces the entire training shape.
                shape = row['r_eval']-(20*done-.001*cost-2*walls-100)
                link = -.00005*(rx+row['query_busy_s'])
                row.update(r_shape_gap=row['r_train']-sum(parts.values()),
                           center_if_R5=5*shape,r_link=link,r_rotor=parts['r_energy']-link,
                           query_completed=int(row['query_busy_s']/.5))
            else:
                row.update(H=int(r['H']))
            rows.append(row)
            approx.append(dict(**key,source='chord',**marks,
                               error_found=marks['chord_found']-found,
                               error_cov=marks['chord_coverage']-coverage))
            windows.extend(dict(**key,source='chord',**w) for w in blocks)
    assert len(rows) == len({(r['arm'],r['seed']) for r in rows}) == 200
    save('part_a_archive.csv',rows)
    save('part_a_chord.csv',approx)
    save('part_a_chord_windows.csv',windows)
    save('part_a_DE0_original_windows.csv',[r for r in read(E06/'windows.csv') if r['arm']=='DE0'])
    print('PASS history 200 archived, 200 chord diagnostics, 1000 windows')


if __name__ == '__main__':
    history()
