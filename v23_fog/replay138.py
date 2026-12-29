"""Reconstruct each mission from commands. Shared physical primitives, no plant or policy."""
from time import perf_counter

import numpy as np
from uav_cont.config import get_spec, SUCCESS
from uav_cont.energy import flight_cost, initial_energy
from uav_cont.geometry import trajectory, serve
from v22_fog.polling import PollingState, in_lens, subpath
from v22_fog.reward import settle
from .audit138 import traces, OUT, read, save


def reconstruct(t):
    spec = get_spec("DJI M3E")
    x, v = np.zeros(2), np.zeros(2)
    xy = np.array(t["xy"])
    left = np.array(t["demand"])
    seen = np.zeros(20, bool)
    poll = PollingState()
    first = strict = None
    positions = [x]
    energy = initial_energy(spec)
    walls = 0
    rx = 0.
    events = []

    def receive(times, path):
        ids = np.flatnonzero(seen & (left > 0))
        if not ids.size:
            return 0.
        remaining = left[ids]
        used = serve(times, path, xy[ids], 600., remaining)
        left[ids] = remaining
        return used

    for j, u in enumerate(t["actions"], 1):
        times, path, v, wall = trajectory(x, v, u)
        walls += int(wall)
        x = path[-1]
        positions.append(x)
        durations = np.diff(times)
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        flight = flight_cost(spec, lengths/durations, durations)
        before = left.copy()
        window = poll.advance(times, path, lengths)
        used = query = 0.
        if window is None:
            used = receive(times, path)
        else:
            query = window.duration
            if window.start_s > 0:
                used += receive(*subpath(times, path, 0., window.start_s))
            if window.q_end is not None:
                seen |= in_lens(xy, window.q_start, window.q_end, 600.)
                if seen.all():
                    first = (j-1)*2.5+window.end_s
                    poll.next_trigger_m = np.inf
                if window.end_s < times[-1]:
                    used += receive(*subpath(times, path, window.end_s, times[-1]))
        rx += used
        for k in np.flatnonzero(before != left):
            events.append([j, int(k), float(left[k])])
        done = int((left == 0).sum())
        if done == 20 and strict is None:
            strict = j
        energy, term, trunc, status = settle(energy-(flight+.5*used+.5*query), x, done, j, spec)
        assert bool(term or trunc) == (j == len(t["actions"]))
    assert events == t["events"]
    return dict(max_axis_error_m=float(np.max(np.abs(np.array(positions)-t["pos"]))),
                first_s=first, walls=walls, speed=float(np.linalg.norm(v)), done=done,
                strict_step=strict, win=int(status == SUCCESS), lost_s=left.sum(),
                rx_s=rx, energy_kJ=(spec.task_available_energy_j-energy)/1000)


def replay():
    start = perf_counter()
    rows = {(r["split"], r["seed"], r["group"]): r for r in read(OUT/"pairs.csv")}
    results = []
    for s, i, g, t in traces():
        row = rows.pop((s, i, g))
        a = reconstruct(t)
        assert a["max_axis_error_m"] <= .00000501
        for k in ("first_s", "walls", "speed", "done", "strict_step", "win", "lost_s", "rx_s"):
            assert str(a[k] if a[k] is not None else "") == row[k], (s, i, g, k, a[k], row[k])
        a["energy_diff_J"] = (a["energy_kJ"]-float(row["energy_kJ"]))*1000
        assert abs(a["energy_diff_J"]) < 1e-6
        results.append(dict(split=s, seed=i, group=g, **a))
    assert not rows and len(results) == 665
    save("replay.csv", results)
    print("shared primitives; matched motion, discovery, events, rx, strict settlement", len(results),
          "max axis error m", max(r["max_axis_error_m"] for r in results),
          "max abs energy delta J", max(abs(r["energy_diff_J"]) for r in results),
          "seconds", perf_counter()-start)


if __name__ == "__main__":
    replay()
