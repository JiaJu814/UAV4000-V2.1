"""D04 driver-only snapshots. Never include map truth in policy features."""
from dataclasses import asdict
from math import inf, isfinite

import numpy as np
from uav_cont.energy import initial_energy
from v22_fog import replay_checkpoint as cp
from v22_fog.batch import _FIELDS
from v22_fog.config import WORLD
from v22_fog.coverage import aggregate
from v22_fog.polling import PollingState
from .history import RadioHistory
from .public import PublicEnv, observe


def identity(e):
    return dict(schema="D04/env/1", split=e.split, seed=e.map_seed,
                hashes=tuple(e.registry.manifest[e.map_seed]), sigma=e.sigma,
                signal="log20/-40/2302", config=asdict(e.config))


def snapshot(env):
    e=env._plant
    if e.done:
        raise ValueError("active flights only")
    poll=asdict(e.poll)
    if poll["next_trigger_m"]==inf:
        poll["next_trigger_m"]=None
    fields={k:getattr(e,k) for k in _FIELDS}
    return dict(fields={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in fields.items()},
                poll=poll, radio=e.radio.snapshot(), noise=e.noise.bit_generator.state,
                ack=e.ack.copy(), coverage=np.packbits(e.cov400))


def save(folder,env):
    return cp.save(folder,identity(env._plant),snapshot(env))


def check_array(value,ref):
    if (not isinstance(value,np.ndarray) or value.shape!=ref.shape
            or value.dtype!=ref.dtype or not np.isfinite(value).all()):
        raise ValueError("invalid array")


def restore(folder,*,seed,split="diagnostic",sigma=0):
    env=PublicEnv(split=split,sigma=sigma)
    env.reset(seed=seed)
    e=env._plant
    s,source=cp.restore(folder,identity(e))
    return _hydrate(env,s,source)


def _hydrate(env,s,source):
    e=env._plant
    if set(s)!=set(snapshot(env)) or set(s["fields"])!=set(_FIELDS):
        raise ValueError("incomplete state")
    for k,v in s["fields"].items():
        ref=getattr(e,k)
        if isinstance(ref,np.ndarray):
            check_array(v,ref)
        elif ref is None or isinstance(ref,bool):
            if v is not ref:
                raise ValueError("not an active flight")
        elif type(v) not in (int,float) or not isfinite(v) or v<0:
            raise ValueError("invalid counter")
        setattr(e,k,v)
    now=e.steps*WORLD.dt_s
    if (type(e.steps)!=int or e.steps>=e.config.horizon or e.landing_energy_j
            or np.any((e.pos<0)|(e.pos>WORLD.span_m)) or e.query_s+e.rx_s>now+1e-7
            or abs(initial_energy(e.spec)-e.remaining-e.flight_energy_j
                   -e.query_energy_j-e.rx_energy_j)>1e-6):
        raise ValueError("inconsistent mission")
    poll=s["poll"]
    if set(poll)!=set(vars(e.poll)):
        raise ValueError("missing poll fields")
    if poll["next_trigger_m"] is None:
        poll["next_trigger_m"]=inf
    p=e.poll=PollingState(**poll)
    if p.q_start is not None:
        check_array(p.q_start,e.pos)
    if (not 0<=p.distance_m<=now*WORLD.vmax+1e-7
            or not 0<=p.query_rem_s<=WORLD.window_s
            or (p.q_start is None)!=(p.query_rem_s==0)
            or (e.discovered.all() and (p.next_trigger_m!=inf or p.query_rem_s))
            or (not e.discovered.all() and not 0<p.next_trigger_m-p.distance_m<=WORLD.interval_m+1e-7)):
        raise ValueError("inconsistent polling")
    check_array(s["coverage"],np.packbits(e.cov400))
    e.cov400=np.unpackbits(s["coverage"]).reshape(e.cov400.shape).astype(bool)
    e.cov40=aggregate(e.cov400)
    if int(e.cov40.sum())!=e.covered_cells:
        raise ValueError("inconsistent coverage")
    e.radio=RadioHistory.restore(s["radio"])
    check_array(s["ack"],e.ack)
    e.ack=s["ack"]
    known=np.where(e.discovered,e._required_s,0.)
    if (not np.array_equal([x or 0. for x in e.radio.demand],known)
            or np.any(e.ack<0) or np.any(e.left_s<0)
            or not np.allclose(e.ack+e.left_s,known,rtol=0,atol=1e-8)
            or abs(e.ack.sum()-e.rx_s)>1e-7):
        raise ValueError("inconsistent public service")
    e.noise.bit_generator.state=s["noise"]
    return env,observe(e),source
