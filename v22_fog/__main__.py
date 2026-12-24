"""V22 engineering checks and explicit PyCharm queue commands."""
import argparse
import json
from pathlib import Path
import sys

from . import monitor
from .queue import (HOME, ROOT, PROJECT, check_cloud_cuda, e01, exclusive, launch,
                    request_stop, require_cloud_linux)


def check_environment(*, cloud=False):
    import importlib
    import platform
    from tempfile import TemporaryDirectory
    if cloud:
        require_cloud_linux()
    import torch
    import psutil
    if cloud:
        print("profile=cloud", "Python", platform.python_version(), "CUDA", torch.version.cuda,
              "Windows 基线 Python 3.11 / CUDA 12.8", flush=True)
    print(sys.executable, sys.version, platform.platform(), platform.processor(),
          "CPU", psutil.cpu_count(), "RAM", psutil.virtual_memory().total,
          "threads", torch.get_num_threads(), "deterministic",
          torch.are_deterministic_algorithms_enabled(), flush=True)
    bad = []
    for line in (PROJECT / "requirements.txt").read_text().splitlines():
        if "==" in line:
            name, version = line.split("==")
            actual = importlib.import_module(name).__version__
            if cloud:
                print(name, actual, "Windows 基线", version,
                      "一致" if actual == version else "差异", flush=True)
            else:
                print(name, actual)
            if actual != version:
                bad.append(name)
    if cloud:
        check_cloud_cuda(torch)
    from torch.utils.tensorboard import SummaryWriter
    HOME.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=HOME) as tmp:
        with SummaryWriter(tmp) as writer:
            writer.add_scalar("check", 1, 0)
        if cloud and not any(p.stat().st_size for p in Path(tmp).glob("events.out.tfevents.*")):
            raise RuntimeError("--cloud SummaryWriter 未写出 TensorBoard 事件")
    print("资源", monitor.resources(HOME), "CUDA", torch.version.cuda,
          "配置摘要", e01()[1], flush=True)
    if not cloud and (bad or sys.version_info[:2] != (3, 11) or torch.version.cuda != "12.8"
                      or not torch.cuda.is_available()):
        raise RuntimeError(f"依赖或 CUDA 检查未通过 {bad}")
    print(torch.cuda.get_device_properties(0), torch.cuda.mem_get_info(),
          torch.ones(1, device="cuda").item())


def development(folder, actor_name):
    from .config import FogConfig
    from .evaluate import validate
    from .networks import Actor, weight_hash
    from .replay_checkpoint import read_file
    identity = monitor.read(folder / "identity.json")
    cfg = FogConfig.from_json(identity["config"])
    packet = read_file(folder / actor_name, identity, "actor")
    actor = Actor(cfg, identity["algo"])
    actor.load_state_dict(packet["actor"])
    if weight_hash(actor) != packet["actor_sha256"]:
        raise ValueError("actor 哈希不匹配")
    return dict(steps=packet["steps"], split="dev", **validate(actor))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cloud_help = "显式使用 Linux 云端 CUDA 环境，禁止 CPU 降级"
    sub.add_parser("check").add_argument("--cloud", action="store_true", help=cloud_help)
    sub.add_parser("tests")
    for name in ("train", "resume", "quick", "monitor", "stop", "report"):
        p = sub.add_parser(name)
        if name in ("train", "resume", "quick"):
            p.add_argument("--authorized", action="store_true")
            p.add_argument("--cloud", action="store_true", help=cloud_help)
        if name in ("resume", "monitor", "stop", "report"):
            p.add_argument("--quick", action="store_true")
        if name == "resume":
            p.add_argument("--pilot-passed", action="store_true")
        if name == "quick":
            p.add_argument("--stage", choices=("job", "recheck", "p0", "smoke", "dev"),
                           default="job", help="job 在 12000 步验证并保存轨迹，smoke 仅测速恢复")
            p.add_argument("--folder", type=Path, help="dev 读取作业目录中的 best.pt")
        if name in ("train", "resume", "quick", "monitor"):
            p.add_argument("--port", type=int, default=8765)
    dev = sub.add_parser("validate")
    dev.add_argument("folder", type=Path)
    dev.add_argument("--actor", choices=["best.pt", "final.pt"], default="best.pt")
    scan = sub.add_parser("p0", help="R6 zero-training baseline")
    scan.add_argument("--limits", type=int, choices=(600, 800), nargs="+", default=[600, 800])
    scan.add_argument("--maps", choices=("dev", "diagnostic"), default="dev")
    bench = sub.add_parser("smoke", help="short learner runs including stop and resume")
    bench.add_argument("--lanes", type=int, choices=(1, 8, 16), nargs="+", default=[1, 8, 16])
    bench.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    bench.add_argument("--out", type=Path, default=Path("outputs/V22/smoke"))
    old = sub.add_parser("e01", aliases=["e01_recheck"], help="V2.1 CPU recheck")
    old.add_argument("--zip", type=Path)
    old.add_argument("--gae", action="store_true")
    test = sub.add_parser("independent-test", help="06 frozen files and external digests only")
    for key in ("config", "weights", "manifest"):
        test.add_argument("--" + key, required=True, type=Path)
        test.add_argument("--" + key + "-sha256", required=True)
    args = parser.parse_args(argv)
    root = HOME / "quick" if getattr(args, "quick", False) else ROOT
    if args.command == "check":
        return check_environment(cloud=args.cloud)
    if args.command == "tests":
        import unittest
        suite = unittest.defaultTestLoader.discover(str(PROJECT / "v22_fog/tests"))
        if not suite.countTestCases() or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
        return
    if args.command == "quick" and args.stage != "job":
        if not args.authorized:
            parser.error("03 需确认本轮授权")
        if args.stage == "dev":
            if not args.folder:
                parser.error("开发验证需要 --folder 指向已保存作业")
            return main(["validate", str(args.folder), "--actor", "best.pt"])
        return main({
            "recheck": ["e01_recheck", "--gae", "--zip", "outputs/E01/run01/snapshots.zip"],
            "p0": ["p0", "--limits", "600", "800", "--maps", "dev"],
            "smoke": ["smoke", "--lanes", "1", "8", "16", "--device", "cuda",
                      "--out", "outputs/V22/smoke_gate"],
        }[args.stage])
    if args.command in ("train", "resume", "quick"):
        return launch(resume=args.command == "resume", quick=args.command == "quick"
                      or getattr(args, "quick", False), authorized=args.authorized,
                      expand=getattr(args, "pilot_passed", False), port=args.port,
                      cloud=args.cloud)
    if args.command == "stop":
        return request_stop(root)
    if args.command == "monitor":
        with monitor.server(root, args.port) as http:
            print(f"只读 http://127.0.0.1:{http.server_port}/", root, flush=True)
            http.serve_forever()
        return
    if args.command == "report":
        from .report import generate
        print(*generate(root), sep="\n")
        return
    if args.command == "validate":
        print(monitor.encode(development(args.folder, args.actor)))
        return
    if args.command in ("e01", "e01_recheck"):
        from .e01_recheck import main as recheck
        opts = ["--zip", str(args.zip)] if args.zip else []
        return recheck(opts + (["--gae"] if args.gae else []))
    if args.command == "p0":
        from .baseline_scan import p0
        results = p0(args.limits, args.maps)
    elif args.command == "smoke":
        from .runner import smoke
        with exclusive():
            for item in smoke(args.out, args.lanes, args.device):
                print(monitor.encode(item), flush=True)
        return
    else:
        from .evaluate import independent_test
        options = vars(args).copy()
        del options["command"]
        results = [independent_test(**options)]
    for result in results:
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
