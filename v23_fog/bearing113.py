"""Audit direction from successive fixed handshakes, without feeding it back."""
from .queue112 import OUT as PREV, read
from .first111 import OUT as SOURCE, PREV as EARLY, Progress, PublicEnv, CACHE, queue, csv, np
from .grid103 import trajectory, PollingState

OUT=PREV.parent/"E113_bearing"


def windows(actions):
    poll=PollingState()
    x=np.zeros(2)
    v=np.zeros(2)
    prev=None
    for step,u in enumerate(actions,1):
        times,path,v,_=trajectory(x,v,u)
        x=path[-1]
        w=poll.advance(times,path)
        if w is not None and w.q_end is not None:
            yield step,prev,w
            prev=w


def direction(prev,w):
    if prev is None:
        return None
    d=w.q_end-prev.q_end
    length=np.linalg.norm(d)
    return None if length<1e-7 else d/length


def scores(actions,events,targets):
    by_step={t:(prev,w) for t,prev,w in windows(actions)}
    values=[]
    for t,n,end in events:
        prev,w=by_step[t]
        assert np.linalg.norm(w.q_end-end)<.001
        unit=direction(prev,w)
        if unit is None:
            continue
        offset=targets[n]-w.q_end
        dist=np.linalg.norm(offset)
        assert dist>0 and dist<=600+1e-7
        assert max(np.linalg.norm(targets[n]-q) for q in (prev.q_start,prev.q_end))>600-1e-7
        values.append(unit@offset/dist)
    return dict(pending=len(events),eligible=len(values),positive=sum(x>0 for x in values),
                cosine_sum=sum(values))


def sweep(ref,a):
    env=PublicEnv(split="dev")
    frame=env.reset(seed=int(ref["seed"]))
    p=env._plant
    policy=Progress()
    j=holds=0
    actions=[]
    events=[]
    seen=set()
    for t in range(1,601):
        wait=policy(frame,j,holds)
        u=np.zeros(2) if wait else a[j]
        actions.append(u)
        frame,_,term,trunc=env.step(u)
        j+=int(not wait)
        holds+=int(wait)
        for n in np.flatnonzero(frame.radio[:,0,4]):
            if n in seen:
                continue
            seen.add(n)
            if p.left_s[n]>1e-8 and not p.done:
                events.append((t,n,frame.radio[n,0,1:3].copy()))
        if term or trunc:
            break
    assert p.reason=="success" and len(events)==int(ref["pending1"])
    return dict(seed=ref["seed"],**scores(actions,events,p._targets))


def save(rows,out):
    with (out/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def stats(rows):
    n=sum(r["eligible"] for r in rows)
    print(sum(r["pending"] for r in rows),n,sum(r["positive"] for r in rows),
          sum(r["cosine_sum"] for r in rows)/n,
          sum(r["positive"]*2>r["eligible"] for r in rows),
          sum(r["eligible"]==0 for r in rows))


if __name__=="__main__":
    with queue.exclusive(),np.load(CACHE.parent/"E102/sweep.npz") as f:
        a=f["actions"]
        rows=[sweep(ref,a) for ref in read(EARLY)]
    stats(rows)
    save(rows,OUT)
