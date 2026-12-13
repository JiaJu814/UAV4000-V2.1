"""Project-local task evidence and reports. Never restores code or starts training."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "work" / "task_reports"
REPORT = ROOT / "任务报告.md"
RESTORE = "RESTORE-001"
NAMES = ("agent.py", "config.py", "run_experiments.py")


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def digest(path):
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def task_id(value):
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9_-]{0,63}", value):
        raise ValueError("任务编号只能使用大写字母、数字、下划线和连字符")
    return value


@contextlib.contextmanager
def lock():
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / ".report.lock"
    end = time.monotonic() + 8
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > end:
                raise RuntimeError("另一个会话正在写报告；稍后重试，不要删除锁文件")
            time.sleep(.1)
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        path.unlink()


def audit_restore():
    spec = read(STORE / RESTORE / "task.json")
    if not spec:
        raise RuntimeError("缺少任务定义，不能自行重建或改写基线")
    archive = ROOT / spec["archive"]
    current = {name: digest(ROOT / name) for name in NAMES}
    archived = {name: digest(archive / name) for name in NAMES}
    archive_intact = archived == spec["archive_hashes"]
    restored = archive_intact and current == archived
    candidates = []
    backup_root = ROOT / "work" / "local_changes_backup"
    if backup_root.exists():
        for directory in sorted(backup_root.iterdir()):
            if directory.is_dir() and {n: digest(directory / n) for n in NAMES} == spec["before_hashes"]:
                candidates.append(str(directory.relative_to(ROOT)))
    protected = {name: digest(ROOT / name) == sha for name, sha in spec["protected_hashes"].items()}
    tests = read(STORE / RESTORE / "tests.json")
    tests_current = bool(tests and tests.get("root_hashes") == current
                         and tests.get("env_hash") == digest(ROOT / "env.py")
                         and all(digest(ROOT / c["stdout"]) == c.get("stdout_sha256")
                                 and digest(ROOT / c["stderr"]) == c.get("stderr_sha256")
                                 for c in tests.get("commands", [])))
    tests_pass = bool(tests_current and len(tests["commands"]) == 2
                      and all(r["exit_code"] == 0 for r in tests["commands"]))
    complete = bool(candidates and restored and all(protected.values()) and tests_pass)
    review = read(STORE / RESTORE / "review.json")
    reviewed = bool(complete and review and review.get("root_hashes") == current
                    and review.get("tests_sha256") == digest(STORE / RESTORE / "tests.json")
                    and review.get("approved") is True)
    stages = []
    for stage, achieved in (("S01", bool(candidates)), ("S02", restored), ("S03", tests_pass)):
        dispatch = read(STORE / RESTORE / (stage + "-dispatch.json"))
        raw = STORE / RESTORE / (stage + "-dsh.jsonl")
        acl_error = bool(raw.exists() and "SetNamedSecurityInfoW" in raw.read_text(encoding="utf-8-sig", errors="replace"))
        stage_status = "证据通过" if achieved else ("权限受阻" if acl_error else ("未通过" if dispatch else "未发布执行"))
        stages.append({"stage": stage, "status": stage_status,
                       "session": (dispatch.get("final") or {}).get("sessionId") if dispatch else None,
                       "error": "SetNamedSecurityInfoW failed (Win32 5)：DSH执行器无法设置工作区ACL" if acl_error else None})
    blocked = any(s["status"] == "权限受阻" for s in stages)
    return {"id": RESTORE, "title": spec["title"], "updated": stamp(),
            "status": "已验收" if reviewed else ("待验收" if complete else ("受阻" if blocked else "未完成")), "backup_valid": bool(candidates),
            "valid_backup_paths": candidates, "archive_intact": archive_intact,
            "restored": restored, "protected_unchanged": protected,
            "current_hashes": current, "archive_hashes": archived,
            "tests_current": tests_current, "tests_pass": tests_pass,
            "tests": tests if tests_current else None,
            "all_checks_pass": complete,
            "stages": stages,
            "review": (str(review.get("reviewer")) + " · " + str(review.get("time"))) if reviewed else "尚未由总控验收"}


def render(state):
    lines = ["# 任务报告", "", "项目：`E:\\DSH\\uav_dqn`", "",
             "本文件由 tools/task_report.py 根据文件哈希和命令日志生成；跨会话先读本报告。",
             "小模型提交为待验收，不能把自述、生成代码或测试启动当成验收通过。", ""]
    for ident, item in sorted(state.get("tasks", {}).items()):
        lines += ["## " + ident + " · " + item["title"], "",
                  "- 状态：**" + item["status"] + "**", "- 更新：" + item["updated"]]
        if ident == RESTORE:
            lines += ["- 恢复前备份验证：" + ("通过" if item["backup_valid"] else "未通过；需新建逐字节一致的备份"),
                      "- 有效备份：" + ("、".join(item["valid_backup_paths"]) or "尚无"),
                      "- 三个根文件与指定归档一致：" + ("是" if item["restored"] else "否"),
                      "- 归档本身保持不变：" + str(item["archive_intact"]),
                      "- env.py 保持不变：" + str(item["protected_unchanged"].get("env.py")),
                      "- 恢复后的两项测试：" + ("通过" if item["tests_pass"] else "尚未通过验收"),
                      "- 总控复核：" + item["review"], "",
                      "| 文件 | 根目录 SHA-256（前12位） | 归档 SHA-256（前12位） |",
                      "|---|---|---|"]
            for name in NAMES:
                lines.append("| " + name + " | " + str(item["current_hashes"][name])[:12]
                             + " | " + str(item["archive_hashes"][name])[:12] + " |")
            for command in (item.get("tests") or {}).get("commands", []):
                lines += ["", "- 命令：`" + " ".join(command["args"]) + "`",
                          "  - 退出码：" + str(command["exit_code"]),
                          "  - 标准输出：`" + command["stdout"] + "`",
                          "  - 标准错误：`" + command["stderr"] + "`"]
            lines += ["", "### 分段执行记录", ""]
            for stage in item.get("stages", []):
                lines.append("- " + stage["stage"] + "：" + stage["status"])
                if stage.get("session"):
                    lines.append("  - 独立会话：`" + stage["session"] + "`")
                if stage.get("error"):
                    lines.append("  - 原始错误：`" + stage["error"] + "`")
                    lines.append("  - 日志：`work/task_reports/RESTORE-001/" + stage["stage"] + "-dsh.jsonl`")
            lines += ["", "下一步：阅读 `分段任务指令.md`；每段只做一个阶段。",
                      "历史核查：旧备份 backup_20261206-123011 的 agent.py 与恢复前根文件不一致；原状态说明不作为验收凭据。",
                      "本任务只恢复三个指定文件，不开发 PPO/DoubleDQN，不改奖励、不启动训练，不删除历史结果。"]
        else:
            lines += ["- 执行者说明：" + item["summary"],
                      "- 文件：" + json.dumps(item["files"], ensure_ascii=False),
                      "- 证据日志：" + json.dumps(item["logs"], ensure_ascii=False),
                      "- 后续动作：等待总控根据实际差异和日志验收。"]
        lines += ["", "完整记录：`work/task_reports/" + ident + "/`", ""]
    temp = REPORT.with_name(REPORT.name + ".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temp, REPORT)


def publish(item):
    with lock():
        state = read(STORE / "state.json", {"tasks": {}})
        state["tasks"][item["id"]] = item
        write(STORE / item["id"] / "events" / (uuid.uuid4().hex + ".json"), item)
        write(STORE / "state.json", state)
        render(state)
    print(json.dumps({k: item.get(k) for k in ("id", "status", "backup_valid", "restored", "tests_pass", "review")}, ensure_ascii=False))


def run_tests():
    before = audit_restore()
    if not (before["backup_valid"] and before["restored"] and all(before["protected_unchanged"].values())):
        publish(before)
        raise RuntimeError("先完成可靠备份及精确恢复；当前不运行测试")
    python = ROOT / ".venv-gpu" / "Scripts" / "python.exe"
    if not python.is_file():
        raise RuntimeError("指定 .venv-gpu 解释器不存在；不自动安装或换解释器")
    evidence = STORE / RESTORE / "test-runs" / uuid.uuid4().hex
    evidence.mkdir(parents=True)
    result = {"started": stamp(), "root_hashes": before["current_hashes"],
              "env_hash": digest(ROOT / "env.py"), "commands": []}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               MPLCONFIGDIR=str(evidence / "matplotlib"))
    for index, args in enumerate(([str(python), "-B", "test.py"],
                                  [str(python), "-B", "run_experiments.py", "--help"]), 1):
        output, error = evidence / (str(index) + ".stdout.log"), evidence / (str(index) + ".stderr.log")
        start = time.monotonic()
        code = 124
        with output.open("w", encoding="utf-8") as out, error.open("w", encoding="utf-8") as err:
            try:
                completed = subprocess.run(args, cwd=str(ROOT), env=env, stdout=out, stderr=err,
                                           timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                code = completed.returncode
            except subprocess.TimeoutExpired:
                err.write("测试超过120秒，已终止；未启动训练命令。\n")
        result["commands"].append({"args": args, "exit_code": code,
            "seconds": round(time.monotonic() - start, 2),
            "stdout": str(output.relative_to(ROOT)), "stderr": str(error.relative_to(ROOT)),
            "stdout_sha256": digest(output), "stderr_sha256": digest(error)})
    result["finished"] = stamp()
    with lock():
        write(STORE / RESTORE / "tests.json", result)
    item = audit_restore()
    publish(item)
    return 0 if item["tests_pass"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("snapshot", "show", "run-tests"):
        s = sub.add_parser(action)
        s.add_argument("task", choices=[RESTORE])
    s = sub.add_parser("record", help="为以后的小任务提交报告，不自动验收")
    s.add_argument("task", type=task_id)
    s.add_argument("--title", required=True)
    s.add_argument("--summary", required=True)
    s.add_argument("--files", nargs="*", default=[])
    s.add_argument("--logs", nargs="*", default=[])
    s.add_argument("--blocked", action="store_true")
    args = p.parse_args()
    if args.action == "run-tests":
        return run_tests()
    if args.action in ("snapshot", "show"):
        item = audit_restore()
        if args.action == "snapshot":
            publish(item)
        else:
            print(json.dumps(item, ensure_ascii=False, indent=2))
        return 0
    if args.task == RESTORE:
        raise ValueError("恢复任务必须使用 snapshot，不能自由声称完成")
    files = {}
    logs = []
    for name in args.files + args.logs:
        path = (ROOT / name).resolve()
        path.relative_to(ROOT.resolve())
        if not path.is_file():
            raise ValueError("报告引用文件不存在：" + name)
        if name in args.files:
            files[name] = digest(path)
        else:
            logs.append(name)
    publish({"id": args.task, "title": args.title, "updated": stamp(),
             "status": "受阻" if args.blocked else "待验收", "summary": args.summary,
             "files": files, "logs": logs})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        raise SystemExit(1)
