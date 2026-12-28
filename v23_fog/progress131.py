"""Replay archived controls and compare geometry with actual service."""
from .sample129 import PublicEnv,BASE,geometry,table,save,np,queue,ARMS
from .cross130 import OUT as PREV

OUT=PREV.parent/"E131_progress"


def audit(ref,rho,a,pos):
    seed=int(ref["seed"])
    env=PublicEnv(split="dev")
    p=env._plant
    p.audit=True
    env.reset(seed=seed)
    rx=np.zeros(601)
    for t,u in enumerate(a,1):
        p.step(u)
        assert np.array_equal(p.pos,pos[t])
        rx[t]=p.rx_s
        if t==480:
            found=p.discovered.sum()
            cells=p.covered_cells
    assert p.done and p.steps==600 and abs(rx[-1]-p.ack.sum())<1e-7
    _,arc,loops=geometry(pos)
    suffix="_85" if rho else "_0"
    for k,v in dict(loop=int(loops.any()),walls=p.stats.walls,found=p.discovered.sum(),
                    nodes=p.visible().completed,win=int(p.reason=="success")).items():
        assert v==float(ref[k+suffix])
    empty=rx[120:]-rx[:-120]<=1e-8
    return dict(arm=ref["arm"],rho=rho,seed=seed,loops=int(loops.any()),
                idle_loop=int((loops&empty).any()),tail_idle=int(empty[-1]),
                new_nodes=p.discovered.sum()-found,new_cells=p.covered_cells-cells,
                new_area=int(p.covered_cells>cells),tail_rx=rx[-1]-rx[-121],tail_m=arc[-1],
                no_progress=int(empty[-1] and p.covered_cells==cells and p.discovered.sum()==found))


if __name__=="__main__":
    rows=[]
    with queue.exclusive():
        for arm in ARMS:
            refs=[r for r in table(PREV) if r["arm"]==arm]
            for rho in (0.,.85):
                root=BASE.parent/("E129" if rho==ARMS[arm] else "E130")
                with np.load(root/(arm+".npz")) as f:
                    a,pos=f["actions"],f["pos"]
                group=[audit(r,rho,u,p) for r,u,p in zip(refs,a,pos,strict=True)]
                print(arm,rho,[round(float(sum(r[k] for r in group)),5) for k in list(group[0])[3:]],flush=True)
                rows.extend(group)
    save(rows,OUT)
