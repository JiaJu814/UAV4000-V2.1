"""V2.1 training, frozen policy comparison and archive verification."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/experiments/006-v21-final"
ALGOS = ("PPO", "SAC", "TD3", "DDPG", "A2C", "Q8", "Q16")
RADII = (10, 20, 30, 40, 50, 75, 100)
CHECKS = [40000, 80000, 160000]


def verify():
    """Validate archive files and recount the paired results without loading a model."""
    from itertools import product
    from collections import Counter, defaultdict

    if not __debug__:
        raise RuntimeError("Run verification without -O")
    for line in (ARCHIVE / "SHA256.txt").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest() == digest, name
    groups = defaultdict(dict)
    with (ARCHIVE / "flights_paired.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["a"] not in ALGOS or row["exp"] not in {f"L{i}" for i in range(28, 35)}:
                continue
            key = (row["a"], row["d"], int(row["r"]))
            idx = (int(row["s"]), int(row["m"]))
            assert idx not in groups[key]
            groups[key][idx] = tuple(int(row[t + "_" + field])
                                     for t in ("before", "after") for field in ("full", "win"))
    assert set(groups) == set(product(ALGOS, ("M3E", "M4E"), RADII))
    with (ARCHIVE / "rates.csv").open(encoding="utf-8-sig") as f:
        rates = {(x["a"], x["d"], int(x["r"])): x for x in csv.DictReader(f)}
    transitions = Counter()
    for (algo, drone, radius), data in groups.items():
        assert set(data) == set(product((42, 43, 44), range(16000, 16100)))
        transitions.update(x[3] - x[1] for x in data.values())
        for offset, suffix in [(0, ""), (2, "+Plan")]:
            row = rates[(algo + suffix, drone, radius)]
            assert all(0 <= v[offset+1] <= v[offset] <= 1 for v in data.values())
            for j, field in enumerate(("full", "win")):
                assert sum(v[offset+j] for v in data.values()) == int(row[field])
            for seed in (42, 43, 44):
                assert sum(v[offset+1] for (s, _), v in data.items() if s == seed) == float(row[f"seed{seed}"])
    print(f"Verified {len(groups)} conditions, {sum(transitions.values())} pairs, "
          f"{transitions[1]} improvements, {transitions[-1]} regressions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify", help="Check hashes and recount all paired results")
    for action in ("train", "pair"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--algo", required=True, choices=ALGOS)
        cmd.add_argument("--drone", required=True, choices=("M3E", "M4E"))
        cmd.add_argument("--radius", required=True, type=int, choices=RADII)
        cmd.add_argument("--seed", required=True, type=int, choices=(42, 43, 44))
        cmd.add_argument("--out", required=True, type=Path, help="New output directory")
        if action == "pair":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--weights", type=Path, help="A 76-feature checkpoint from train")
            source.add_argument("--lab", type=Path, help="Resolve existing study weights using the archive manifest")
            cmd.add_argument("--first", type=int, default=16000)
            cmd.add_argument("--count", type=int, default=100)
        else:
            cmd.add_argument("--device", choices=("cpu", "cuda"), help="PPO/SAC only, default cuda")
            cmd.add_argument("--envs", type=int, choices=(1, 8, 16), help="PPO 16 or SAC 8 by default")
            cmd.add_argument("--from-run", type=Path, help="Resume a stopped batched job into a new --out")
            cmd.add_argument("--serial", action="store_true", help="Legacy CPU PPO/SAC reproduction")
            cmd.add_argument("--original-lr", action="store_true", help="Original Q16 M3E 100 m sensitivity arm")
    args = parser.parse_args()
    if args.action == "verify":
        return verify()
    if not __debug__:
        parser.error("Run without -O to retain integrity checks")
    from .training import torch, train, build, a2c, off, run, write
    from .checkpoint import retain, sha
    from .planner import Recover
    from .policies import policy
    torch.set_num_threads(1)
    a, d, r, s, out = args.algo, args.drone, args.radius, args.seed, args.out
    if args.action == "train":
        special = (a, d, r) == ("Q16", "M3E", 100)
        if args.original_lr and not special:
            parser.error("--original-lr applies only to Q16 M3E 100 m")
        batch_options = args.device or args.envs or args.from_run
        if a not in ("PPO", "SAC") and (batch_options or args.serial):
            parser.error("--device, --envs, --from-run and --serial apply only to PPO and SAC")
        if args.serial and batch_options:
            parser.error("--serial cannot use batched training options")
        if a in ("PPO", "SAC") and not args.serial:
            from .batched import train_batched
            return train_batched(out, a, d, r, s, CHECKS, device=args.device or "cuda",
                                 lanes=args.envs, from_run=args.from_run)
        device = "cuda" if a in ("Q8", "Q16") and r >= 50 else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            parser.error("This training condition requires CUDA")
        out.mkdir(parents=True, exist_ok=False)
        if a == "PPO":
            train(out, d, r, s, "FrameDense", CHECKS, build("FrameDense"))
        elif a == "A2C":
            train(out, d, r, s, a, CHECKS, a2c, {"rollout_size": 200})
        else:
            opts = {"q_lr": 0.00005} if special and not args.original_lr else {}
            off(out, d, s, a, CHECKS, r, options=opts, device=device)
        if a == "Q16":
            retain(out, out / "selected")
        return
    if args.count < 1 or args.first < 0:
        parser.error("Map count must be positive and first map non-negative")
    path = args.weights
    if args.lab:
        with (ARCHIVE / "weights.csv").open(encoding="utf-8-sig") as f:
            record, = (w for w in csv.DictReader(f)
                       if (w["method"], w["d"], int(w["r"]), int(w["s"])) == (a, d, r, s))
        path = args.lab / record["path"]
        assert sha(path) == record["sha256"]
    metadata = path.parent / ("selection.json" if path.name == "best.pt" else "config.json")
    config = json.loads(metadata.read_text(encoding="utf8"))
    expected = "FrameDense" if a == "PPO" else a
    if (config["method"], config["d"], config["r"], config.get("seed", config.get("s"))) != (expected, d, r, s):
        parser.error("Checkpoint metadata does not match the requested condition")
    if path.name == "best.pt":
        assert sha(path) == config["sha256"]
        k = config["k"]
    elif path.name == "final.pt":
        k = config["checks"][-1]
        if sha(path) != sha(path.with_name(f"{k}.pt")):
            parser.error("final.pt differs from the last validated checkpoint")
    else:
        if not path.stem.isdecimal():
            parser.error("Use a numbered inference checkpoint, best.pt or final.pt")
        k = int(path.stem)
        assert k in config["checks"]
    actor = policy(a, path, r, s)
    out.mkdir(parents=True, exist_ok=False)
    maps = range(args.first, args.first + args.count)
    write(out / "source.json", dict(a=a, d=d, r=r, s=s, step=k, sha256=sha(path),
                                   first=args.first, count=args.count))
    for name, controller in ((a, actor), (a + "+Plan", Recover(actor, route=True))):
        directory = out / name
        directory.mkdir()
        run(directory, d, r, s, name, k, controller, maps=maps)
        if name != a:
            write(directory / "events.json", controller.log)


if __name__ == "__main__":
    main()
