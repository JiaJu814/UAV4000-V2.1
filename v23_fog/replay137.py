"""Reintegrate saved commands, not a new PublicEnv mission. Audit first discovery."""
import numpy as np
from uav_cont.geometry import trajectory
from v22_fog.polling import PollingState, in_lens
from .audit137 import traces, OUT, read, save


def replay():
    data = {(r['split'],int(r['seed']),r['group']):r for r in read(OUT/'pairs.csv')}
    results = []
    for s,i,g,t in traces():
        row = data[s,i,g]
        x = np.zeros(2)
        v = np.zeros(2)
        xy = np.asarray(t['xy'])
        seen = np.zeros(20,bool)
        poll = PollingState()
        first = None
        positions = [x]
        walls = 0
        for j,u in enumerate(t['actions']):
            times,path,v,wall = trajectory(x,v,u)
            walls += int(wall)
            x = path[-1]
            positions.append(x)
            if first is None:
                window = poll.advance(times,path)
                if window is not None and window.q_end is not None:
                    seen |= in_lens(xy,window.q_start,window.q_end,600)
                    if seen.all():
                        first = j*2.5+window.end_s
        err = float(np.max(np.abs(np.array(positions)-t['pos'])))
        assert err <= .00000501 and walls == int(row['walls']), (s,i,g,err,walls)
        assert first == float(row['first_s']) and np.linalg.norm(v) == float(row['speed']), (s,i,g,first,row['first_s'])
        results.append(dict(split=s,seed=i,group=g,max_axis_error_m=err,first_s=first,walls=walls))
    assert len(results)==len(data)==540
    print("matched recorded positions (5 decimals), first discovery, walls, terminal speed",len(results),
          "max per-axis residual m",max(r["max_axis_error_m"] for r in results))
    save("replay.csv",results)


if __name__ == "__main__":
    replay()
