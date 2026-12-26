"""Isolated Windows reward pilots. No E01 dispatch or expansion."""
import argparse
from hashlib import sha256
import json
import sys
import torch
from . import monitor, queue
from .runner import Job
from .config import PilotConfig
from .report import generate

ARMS = {"V2.2-E03":"A", "V2.2-E04":"B", "V2.2-E05":"C"}


def directory(exp):
    return queue.PROJECT / "experiments/V2.2" / (exp[-3:] + "_reward_" + ARMS[exp])


def spec(exp):
    job = Job(PilotConfig("bilinear", arm=ARMS[exp]), diagnostics=True)
    data = job.identity()
    data["config"] = json.loads(data["config"])
    data.update(experiment=exp, validation_steps=list(job.validation_steps),
                motion_window=120, warmup=40000, coverage_cap=job.cfg.rewards.coverage,
                distance="gap_collect_only" if ARMS[exp]=="B" else "center")
    return job, json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2)


def plan(exp):
    job, raw = spec(exp)
    if (directory(exp)/"config.yaml").read_text(encoding="utf8") != raw:
        raise ValueError("pre-registered pilot differs")
    return {ARMS[exp]+"-bilinear-42":job}, sha256(raw.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start","resume","stop","report"))
    parser.add_argument("experiment", choices=(*ARMS, "all"))
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if args.experiment == "all" and args.action not in ("start","stop"):
        parser.error("select one experiment")
    for exp in ARMS if args.experiment == "all" else [args.experiment]:
        root = queue.HOME / exp[-3:]
        status = root/"logs/status.json"
        if args.action == "stop":
            if monitor.read(status, {}).get("state") == "running":
                return queue.request_stop(root)
            continue
        if args.action == "report":
            return print(generate(root))
        if not args.authorized or sys.platform != "win32" or not torch.cuda.is_available() or torch.version.cuda != "12.8":
            raise RuntimeError("Windows CUDA 12.8 and explicit authorization required")
        jobs, digest = plan(exp)
        with queue.exclusive():
            if args.action == "start" and (status.exists() or (root/"checkpoints").exists()):
                raise FileExistsError(root)
            tb, writer = monitor.tensorboard(root)
            with monitor.live(root, 8765) as web:
                try:
                    queue.dispatch(root,jobs,digest,resume=args.action=="resume",expand=False,
                                   quick=False,writer_cls=writer,urls=dict(web=web,tensorboard=tb),experiment=exp)
                finally:
                    if status.exists():
                        print(generate(root), flush=True)
            state = monitor.read(status)
            if monitor.read(root/"stop.json")==state["session"]:
                break
            if state["state"] != "finished":
                alerts = root/"logs"/next(iter(jobs))/"alerts.jsonl"
                pauses = [r for r in map(json.loads, alerts.read_text(encoding="utf8").splitlines()) if r.get("pause")]
                if not pauses or any(r["kind"]!="circling" for r in pauses):
                    break
                print(exp, "绕圈暂停并保留断点，不恢复该组。", flush=True)


if __name__ == "__main__":
    main()
