"""Paired measurement sensitivity. No policy actions are recomputed."""
from .radio_availability import OUT, csv, run

DEST=OUT.parent/"E43_radio_noise"


def keyed(path):
    with (path/"pairs.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            yield (r["sigma"],r["seed"],r["arm"],r["node"]), (r["step"],r["replies"],r["pending"])


if __name__=="__main__":
    run(DEST,[2,5])
    expected={(s,*k[1:]):v for k,v in keyed(OUT) for s in ("2","5")}
    actual=list(keyed(DEST))
    assert len(actual)==len(expected)==4000 and dict(actual)==expected
    print("4000 paired histories match")
