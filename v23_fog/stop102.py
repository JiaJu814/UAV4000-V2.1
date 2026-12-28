"""Check a stationary first reentry using the existing mission termination rule."""
from .scan100 import build, route, evaluate, OUT as SRC, csv, np, trajectory

OUT=SRC.parent/"E102_stop"


def main():
    points=route()
    points[-1]=(5,17)
    actions,pos=build(points)
    radius=np.linalg.norm(pos,axis=1)
    departure=int(np.flatnonzero(radius>20)[0])
    arrival=departure+int(np.flatnonzero(radius[departure:]<=20)[0])
    v=np.zeros(2)
    for i,u in enumerate(actions[:arrival]):
        _,path,v,wall=trajectory(pos[i],v,u)
        assert not wall and np.array_equal(path[-1],pos[i+1])
    assert np.linalg.norm(v)<1e-6 and radius[arrival-1]>20
    print(arrival,radius[arrival-1:arrival+1],v)
    evaluate(OUT,points,stationary_at=arrival)
    with (OUT/"pairs.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    with (SRC/"pairs.csv").open(encoding="utf-8-sig") as f:
        ref=list(csv.DictReader(f))
    assert len(rows)==len(ref)==50
    for a,b in zip(rows,ref,strict=True):
        assert all(a[k]==b[k] for k in ("seed","found","done","first_s","rx_s","query","coverage"))
    print("energy delta kJ",np.mean([float(a["energy_kJ"])-float(b["energy_kJ"]) for a,b in zip(rows,ref)]))


if __name__=="__main__":
    main()
