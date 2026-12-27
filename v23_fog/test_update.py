from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from v22_fog import replay_checkpoint as cp
from .encoder import Batch
from .update import Update,gae
from .check_signal import write_table


def equal(a,b):
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def start():
    torch.manual_seed(42)
    u=Update(42)
    x=Batch(torch.rand(8,11),torch.rand(8,20,22),torch.randint(101,(8,40,40),dtype=torch.uint8))
    _,z,p,v=u.model.act(x,generator=u.rng)
    done=torch.zeros(4,2,dtype=torch.bool)
    done[2,0]=True
    a,y=gae(torch.rand(4,2),torch.cat([v,torch.zeros(2)]).view(5,2),done,torch.zeros_like(done))
    u.begin(x,z,p,a.flatten(),y.flatten(),4,2)
    return u


def audit():
    torch.set_num_threads(1)
    u=start()
    u.step()
    job=dict(schema="D04/update/1",seed=42,size=4,epochs=2)
    with TemporaryDirectory() as folder:
        cp.save(folder,job,u.snapshot())
        state,source=cp.restore(folder,job)
        b=Update.restore(state)
    rows=[]
    for i in range(2,5):
        ref=u.step()
        resumed=b.step()
        if ref!=resumed or not equal(u.snapshot(),b.snapshot()):
            raise ValueError(i)
        rows.append(dict(step=i,loss=ref[0],resumed=resumed[0],norm=ref[1],matched=1))
    return rows


class Updates(unittest.TestCase):
    def test_boundary(self):
        r=torch.tensor([[1.,2.],[3.,4.]])
        v=torch.tensor([[2.,1.],[4.,3.],[5.,6.]])
        t=torch.tensor([[True,False],[False,False]])
        h=torch.tensor([[False,False],[False,True]])
        a,y=gae(r,v,t,h)
        expected=torch.tensor([[-1.,2+.99*3-1+.99*.95],[3+.99*5-4,1.]])
        torch.testing.assert_close(a,expected)
        torch.testing.assert_close(y,expected+v[:-1])

    def test_resume(self):
        self.assertEqual(len(audit()),3)

    def test_invalid(self):
        u=start()
        s=u.snapshot()
        with self.assertRaises(ValueError):
            Update.restore(dict(s,cursor=10))
        with self.assertRaises(ValueError):
            Update.restore(dict(s,order=torch.zeros_like(u.order)))
        s["data"][0][0,0]=float("nan")
        with self.assertRaises(ValueError):
            Update.restore(s)


if __name__=="__main__":
    rows=audit()
    write_table(Path("experiments/V2.3/E12_update/maps.csv"),rows)
    print(rows)
