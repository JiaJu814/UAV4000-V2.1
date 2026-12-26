"""E06 observation features. Only public geometry and acquired coverage enter here."""
from dataclasses import dataclass, replace
import numpy as np
from .config import FogConfig, WORLD


@dataclass(frozen=True)
class SenseConfig(FogConfig):
    observation: str = "A"
    feature_version: str = "E06.1"

    def __post_init__(self):
        super().__post_init__()
        if (self.observation not in ("A", "DE0", "DE") or self.feature_version != "E06.1"
                or self.mode != 'bilinear' or self.radius_m != 600 or self.horizon != 600):
            raise ValueError('unregistered E06 variant')
        object.__setattr__(self, 'world', replace(WORLD, obs_dim=99,
                           assistance='model_lookahead' if self.observation == 'DE' else 'none'))
        object.__setattr__(self, 'network', replace(self.network, mlp_projection=(99, 128)))


_axis = 50. + 100.*np.arange(40)
_offset = np.arange(-10, 11)
_dirs = np.array([(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)], float)
_dirs /= np.linalg.norm(_dirs, axis=1)[:, None]
_times = np.linspace(0., WORLD.dt_s, 26)


def sectors(pos, coverage):
    ix = int(pos[0]//100) + _offset
    iy = int(pos[1]//100) + _offset
    x = 100*ix[None,:]+50-pos[0]
    y = 100*iy[:,None]+50-pos[1]
    r2 = x*x+y*y
    jj, ii = np.where((r2 >= 360000) & (r2 < 1000000))
    groups = np.floor(np.arctan2(y[jj,0], x[0,ii])*(4/np.pi)+.5).astype(int)%8
    valid = (ix[ii]>=0)&(ix[ii]<40)&(iy[jj]>=0)&(iy[jj]<40)
    residual = 1.-coverage[iy[jj[valid]],ix[ii[valid]]]/100.
    return np.bincount(groups[valid], residual, minlength=8)/np.maximum(
        np.bincount(groups, minlength=8), 1)


def blocked(pos, velocity, action, end):
    a = np.clip(np.asarray(action, float), -1., 1.)
    target = 20*a/max(1., np.linalg.norm(a))
    diff = target-velocity
    ramp = np.linalg.norm(diff)/2.
    u = min(2.5, ramp)
    free = pos + u*(velocity+.5*(diff/ramp if ramp else 0.)*u)+(2.5-u)*target
    return (free-end)/50.


def forecast(pos, vel, cov, poll, horizon):
    """Integrate 8 independent constant commands in parallel. Never call env.step."""
    if horizon <= 0 or not np.isfinite(poll.next_trigger_m):
        return np.zeros(8)
    n = min(8, horizon)
    p = np.broadcast_to(pos, (8,2))
    v = np.broadcast_to(vel, (8,2))
    target = _dirs*20.
    paths = [p[:,None,:]]
    clocks = [np.zeros((8,1))]
    for i in range(n):
        delta = target-v
        ramp = np.linalg.norm(delta, axis=1, keepdims=True)/2.
        acc = delta/np.where(ramp>0,ramp,1.)
        # An extra duplicate endpoint represents the optional ramp knot.
        extra = np.where((ramp < 2.5) & (np.abs(_times-ramp).min(1,keepdims=True)>1e-10),ramp,2.5)
        t = np.sort(np.column_stack((np.broadcast_to(_times[1:],(8,25)),extra)),axis=1)
        time = t[:,:,None]
        u = np.minimum(time,ramp[:,None,:])
        q = np.clip(p[:,None,:]+u*(v[:,None,:]+.5*acc[:,None,:]*u)
                    +(time-u)*target[:,None,:],0.,4000.)
        p = q[:,-1,:]
        v = np.where(ramp>2.5,v+acc*2.5,target)
        v[((p<=0)&(v<0))|((p>=4000)&(v>0))] = 0.
        paths.append(q)
        clocks.append(t+2.5*i)
    path = np.concatenate(paths,axis=1)
    clock = np.concatenate(clocks,axis=1)
    arc = np.cumsum(np.linalg.norm(np.diff(path,axis=1),axis=2),axis=1)
    # Locate the first crossing of each distance and the end of its handshake.
    values = np.zeros(8)
    needed = poll.next_trigger_m-poll.distance_m
    for i in range(8):
        limits = np.arange(needed,arc[i,-1]+1e-9,100.)
        j = np.searchsorted(arc[i],np.minimum(limits,arc[i,-1]))
        before = np.where(j>0,arc[i,j-1],0.)
        frac = np.clip((limits-before)/np.maximum(arc[i,j]-before,1e-14),0,1)
        starts = clock[i,j]+frac*(clock[i,j+1]-clock[i,j])
        starts = starts[starts+.5 <= n*2.5+1e-12]
        ends = starts+.5
        if poll.query_rem_s>0:
            ends = np.r_[poll.query_rem_s,ends]
        if not len(ends):
            continue
        ts = np.concatenate((starts,ends))
        pts = np.column_stack([np.interp(ts,clock[i],path[i,:,axis]) for axis in (0,1)])
        if poll.query_rem_s>0:
            pts = np.vstack((poll.q_start,pts))
        # Union of paired circle intersections, on the public 100 m grid.
        lo,hi = np.searchsorted(_axis, [pts.min(0)-600,pts.max(0)+600+1e-8])
        dx = (_axis[lo[0]:hi[0]]-pts[:,0,None])**2
        dy = (_axis[lo[1]:hi[1]]-pts[:,1,None])**2
        mask = dx[:,None,:]+dy[:,:,None] <= 360000.
        union = (mask[:len(ends)] & mask[len(ends):]).any(0)
        area = cov[lo[1]:hi[1],lo[0]:hi[0]]
        values[i] = (100*int(union.sum())-int(area[union].sum()))/160000.
    return values


def extend(arm, vec, pos, velocity, last, coverage, poll, remaining, all_found):
    out = np.zeros(99, dtype=np.float32)
    out[:85] = vec
    if arm != "A":
        x,y = pos/4000.
        out[85:91] = x,1-x,y,1-y,*last
        if not all_found and remaining>0:
            out[91:] = (sectors(pos,coverage) if arm=='DE0'
                        else forecast(pos,velocity,coverage,poll,remaining))
    return out
