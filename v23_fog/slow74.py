"""Compare geometric loop windows with recorded alerts and tail service."""
import json
from .slide59 import ARMS, BASE, DOC, csv, np, load, read

OUT=DOC.parent/"E74_slow"


def geometry(p):
    spans=np.linalg.norm(np.ptp(np.lib.stride_tricks.sliding_window_view(p,121,axis=0),axis=2),axis=1)
    distances=np.linalg.norm(np.diff(p,axis=0),axis=1)
    arcs=np.lib.stride_tricks.sliding_window_view(distances,120).sum(1)
    return spans,arcs,(spans<=250)&(arcs>=np.maximum(300,3*spans))


def measure(p,l):
    span,arc,loop=geometry(p)
    assert len(loop)==481
    tail=p[-121:]
    speed=arc[-1]/300
    rx=(l[-121]-l[-1]).sum()
    return dict(meters=arc[-1],net=np.linalg.norm(tail[-1]-tail[0]),speed=speed,
                rx_s=rx,tail_radius=np.linalg.norm(tail,axis=1).max(),
                radius=np.linalg.norm(p,axis=1).max(),span=span[-1],slow=int(speed<.5 and rx<=1e-8),
                windows=int(loop.sum()),any_loop=int(loop.any()))


def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    rows=[]
    alerts=[]
    maps={}
    for arm in ARMS:
        for exp,folder in (("E65","E65_axis_pilot"),("E73","E73_zero_pilot")):
            root=BASE.parent/exp/arm
            logs=root/"logs"/f"D04-{arm}-42"
            assert read(logs/"dev.json")[0]["actor_sha256"]==read(DOC.parent/folder/"evidence.json")[arm]["actor"]
            records,p,l,n=load(arm,exp,"replay"+exp[1:]+".npz")
            assert l.min()>=-1e-8 and np.diff(l,axis=1).max()<=1e-8
            for i,r in enumerate(records):
                assert maps.setdefault(i,r["map_hashes"])==r["map_hashes"]
                d=measure(p[i],l[i])
                rows.append(dict(seed=23000+i,arm=arm,exp=exp,**d))
            for line in (logs/"alerts.jsonl").read_bytes().splitlines():
                a=json.loads(line)
                if a["kind"]!="circling":
                    continue
                path=np.asarray(a["path_m"])
                assert path.shape==(121,2) and np.isfinite(path).all()
                span,arc,loop=geometry(path)
                assert loop[0] and abs(arc[0]-a["distance_m"])<1e-6 and abs(span[0]-a["span_m"])<1e-6
                alerts.append(dict(arm=arm,exp=exp,**{k:a[k] for k in
                                   ("steps","lane","map_seed","attempt","pause","distance_m","span_m")}))
            print(arm,exp,{k:round(float(np.mean([v[k] for v in rows[-50:]])),5) for k in d},
                  "speed range",min(v["speed"] for v in rows[-50:]),max(v["speed"] for v in rows[-50:]))
    print("circling",len(alerts))
    save("pairs.csv",rows)
    save("alerts.csv",alerts)


if __name__=="__main__":
    main()
