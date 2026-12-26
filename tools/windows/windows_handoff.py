"""Read-only handoff check. No training, fetch, LLM calls, key files or peer messages."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


def read(args, cwd=None):
    try:
        p = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=20, check=False,
                           env={**os.environ, "GIT_OPTIONAL_LOCKS": "0",
                                "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"})
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def inspect(root, remote):
    def git(*args):
        return read(["git", *args], cwd=root)

    head = git("rev-parse", "HEAD")
    if not head or not (root / "research/STATE.md").is_file():
        raise SystemExit("Run from the UAV4000 repository root or pass --repo.")
    status = git("status", "--porcelain")
    result = {"branch": git("branch", "--show-current"), "head": head,
              "changed_files": None if status is None else len(status.splitlines()),
              "remote_main_matches": None}
    if remote:
        origin = git("remote", "get-url", "origin")
        if origin not in ("https://github.com/JiaJu814/UAV4000-V2.1.git",
                          "git@github.com:JiaJu814/UAV4000-V2.1.git"):
            raise SystemExit("Check repository identity before remote access.")
        refs = git("ls-remote", "origin", "refs/heads/main")
        result["remote_main_matches"] = (refs.split()[0] == head) if refs else None
    result["dialogue_files"] = len(list((root / "research/dialogues").glob("*.*")))
    result["required_documents"] = {f: (root / f).is_file() for f in (
        "AGENTS.md", "README.md", "HANDOFF.md", "docs/EXPERIMENT_RULES.md",
        "docs/FORMULAS.md", "research/STATE.md", "research/DECISIONS.md",
        "research/INDEX.md", "docs/experiments/README.md")}
    result["cli_on_path"] = {cmd: bool(shutil.which(cmd)) for cmd in
                             ("git", "codex", "agy", "hermes", "tailscale")}
    result["gpu"] = read(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                          "--format=csv,noheader"])
    configs = {}
    for path in sorted((root / ".run").glob("V22 *.run.xml")):
        try:
            cfg = ET.parse(path).find("configuration")
            opt = {o.get("name"): o.get("value") for o in cfg.findall("option")}
            home = opt.get("SDK_HOME", "").replace("$PROJECT_DIR$", str(root))
            if opt.get("SDK_NAME"):
                mode = "named SDK; verify in IDE"
            elif opt.get("IS_MODULE_SDK") == "true":
                mode = "module SDK; verify in IDE"
            else:
                mode = "executable present" if home and Path(home).is_file() else "missing"
            configs[path.name.split()[1]] = mode
        except (ET.ParseError, OSError, AttributeError):
            configs[path.name.split()[1]] = "unreadable"
    result["ide_configs"] = configs
    result["training_processes"] = None
    try:
        import psutil
        matches = []
        for proc in psutil.process_iter(["name", "cmdline"]):
            try:
                if not (proc.info["name"] or "").lower().startswith("python"):
                    continue
                words = proc.info["cmdline"] or []
                if ("v22_fog" in words or "v21_final" in words) and any(
                        x in words for x in ("train", "resume", "quick", "smoke")):
                    matches.append(proc.pid)
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass
        result["training_processes"] = len(matches)
    except ImportError:
        pass
    queue = root / "outputs/V22/E01"
    result["local_queue_folder"] = queue.is_dir()
    result["resume_files"] = len(list(queue.glob("checkpoints/*/resume.pt")))
    result["mac_online"] = None
    raw = read(["tailscale", "status", "--json"])
    if raw:
        try:
            peers = (json.loads(raw).get("Peer") or {}).values()
            macs = [p.get("Online") for p in peers if p.get("OS") == "macOS"]
            if macs:
                result["mac_online"] = any(macs)
        except (ValueError, AttributeError):
            pass
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--remote", action="store_true", help="Compare GitHub main via ls-remote")
    args = parser.parse_args()
    data = inspect(args.repo.resolve(), args.remote)
    print(json.dumps(data, indent=2, ensure_ascii=False))
    sys.exit(2 if args.remote and data["remote_main_matches"] is not True else 0)
