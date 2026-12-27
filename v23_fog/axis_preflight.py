"""E64 dual-rho deterministic CUDA pilot-size synthetic check."""
from .ar_preflight import audit,build,torch,weight_hash,equal,Path
from .axis_head import AxisUpdate
from .ar_live import queue
import csv


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    rows=[]
    hashes=[]
    with queue.exclusive():
        for rho in (0.,.85):
            ref,old,_,x=build(rho)
            alt,new,_,y=build(rho,AxisUpdate)
            assert equal(x,y) and equal(ref.data,alt.data)
            assert equal(old.snapshot(),new.snapshot()) and equal(ref.model.act(x),alt.model.act(y))
            assert torch.equal(ref.order,alt.order)
            assert equal(alt.model.mean.state_dict(),alt.model.far.state_dict())
            alt.step()
            for head in (alt.model.mean,alt.model.far):
                assert not equal(head.state_dict(),ref.model.mean.state_dict())
            assert not equal(alt.model.mean.state_dict(),alt.model.far.state_dict())
            h,results=audit(rho,AxisUpdate)
            hashes.append(h)
            rows.extend(results)
            print(rho,h,len(results),results[-1],flush=True)
    assert hashes[0]==hashes[1] and len(rows)==198
    with Path("experiments/V2.3/E64_axis_head/pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
