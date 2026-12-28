"""E126 shared PyCharm entry, no CLI training in the preflight."""
from tempfile import TemporaryDirectory
import sys
from .ar_live import BASE as OLD, ARMS, main, FogConfig, cp, torch, queue
from .clock_head import ClockJob
from .bundle import digest
from .test_update import equal

BASE=OLD.parent/"E126"


def make_job(arm):
    return ClockJob(FogConfig("bilinear"),quick=True,rho=ARMS[arm],optimize=True)


def preflight():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with queue.exclusive():
        for arm in ARMS:
            job=make_job(arm)
            with TemporaryDirectory() as tmp:
                a,l=job.components()
                a.tick(l,0)
                cp.save(tmp,job.identity(),dict(f=a.snapshot(),l=l.snapshot()))
                a.tick(l,16)
                b,k=job.components()
                s,source=cp.restore(tmp,job.identity())
                b.restore(s["f"])
                k.restore(s["l"],16)
                b.tick(k,16)
                if (source!="resume.pt" or digest(a.snapshot())!=digest(b.snapshot())
                        or not equal(l.snapshot(),k.snapshot()) or l.updates!=0):
                    raise ValueError("sampling replay mismatch")
                print(arm,"CUDA 16->32 sampling replay OK",flush=True)


if __name__=="__main__":
    action=sys.argv[1]
    if action=="preflight":
        preflight()
    else:
        main(action,BASE,make_job)
