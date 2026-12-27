"""Synthetic restore test with no flight data."""
import csv
from .ar_preflight import audit,build,torch,equal,Path
from .norm_head import NormUpdate,ZeroUpdate
from .norm_live import preflight
from .ar_live import queue


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows=[]
    hashes=[]
    with queue.exclusive():
        for rho in (0.,.85):
            ref,old,_,x=build(rho,ZeroUpdate)
            alt,new,_,y=build(rho,NormUpdate)
            m=alt.model
            assert equal(x,y) and torch.equal(ref.order,alt.order)
            assert torch.equal(old.rng.get_state(),new.rng.get_state())
            assert not m.act(y)[0].any() and equal(ref.model(x)[:2],m(y)[:2])
            assert equal(ref.data[8],alt.data[8]) and torch.isfinite(alt.data[8]).all() and alt.data[8].abs().sum()>0
            alt.step()
            for head in (m.mean,m.far):
                assert head.weight.detach().abs().sum()>0
            assert not equal(m.mean.state_dict(),m.far.state_dict())
            grads=torch.autograd.grad(m(y)[0].sum(),list(m.trunk.parameters()))
            assert all(torch.isfinite(g).all() for g in grads) and any(g.any() for g in grads)
            h,results=audit(rho,NormUpdate)
            hashes.append(h)
            rows.extend(results)
            print(rho,h,len(results),results[-1],flush=True)
    assert hashes[0]==hashes[1] and len(rows)==198
    preflight()
    with Path("experiments/V2.3/E82_norm_check/pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
