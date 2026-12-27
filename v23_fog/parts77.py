"""Decompose the last trunk affine transformation on frozen inputs."""
from .swap76 import OUT as PREV, torch, run

OUT=PREV.parent/"E77_parts"


def measure(model,x):
    enc,linear,_=model.trunk
    features=enc(x)
    w=linear.weight.double()
    def part(i,j):
        return features[:,i:j].double() @ w[:,i:j].T
    chunks=dict(own=part(0,11),packet=part(11,75),grid=part(75,139),
                bias=linear.bias.double().expand(len(features),-1))
    z=sum(chunks.values())
    torch.testing.assert_close(z,linear(features).double(),atol=1e-4,rtol=1e-5)
    def sat(y):
        return (y.tanh().abs()>=.99).double().mean(1)
    def mean(y):
        h=y.tanh().float()
        return torch.lerp(model.mean(h),model.far(h),x.own[:,:2])
    change=chunks["packet"].roll(1,0)-chunks["packet"]
    clean=z-chunks["grid"]
    d=dict(nodes=(x.nodes-x.nodes.roll(1,0)).flatten(1).double().norm(dim=1),
           saturation=sat(z),no_grid_response=(mean(clean+change)-mean(clean)).double().norm(dim=1))
    for k,v in chunks.items():
        d[k]=v.norm(dim=1)
        d["without_"+k]=sat(z-v)
    return {k:v.cpu().numpy() for k,v in d.items()}


if __name__=="__main__":
    run(measure,OUT)
