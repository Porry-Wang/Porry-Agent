"""冻结评测集最小执行器：真实模型重复执行、确定性判分、趋势账本。

运行方式（继承全局 shell 的厂商密钥，不打印密钥）：
    zsh -ic 'uv run python evals/run_eval.py --repeats 3'
单题运行：
    zsh -ic 'uv run python evals/run_eval.py --case crlf_edit --repeats 1'

治理规则：suite.json 的题面、fixture、判分器改动必须升级 suite_version；
ledger.jsonl 只追加不修改；每次运行记录代码 commit、题集版本与模型。
过程指标（轮数、工具错误、耗时）单独记录做归因，不混入通过率。
token 指标需要请求边界日志，本版不做。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import verifiers

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_MODEL = "openlux:deepseek-v4.1-flash"


def load_suite() -> dict:
    suite = json.loads((HERE / "suite.json").read_text(encoding="utf-8"))
    validate_suite(suite)
    return suite


def validate_suite(suite: dict) -> None:
    """校验题集版本字段与 fixture 哈希，拒绝静默漂移。"""
    if not suite.get("suite_version"):
        raise ValueError("题集缺少 suite_version；改动题集必须升级版本。")
    for case in suite["cases"]:
        for path, entry in case["files"].items():
            digest = hashlib.sha256(entry["content"].encode("utf-8")).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(
                    f"题 {case['name']} fixture {path} 哈希不匹配；"
                    "改动 fixture 必须升级题集版本。"
                )


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def build_workspace(root: Path, case: dict) -> None:
    for relative, entry in case["files"].items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(entry["content"].encode("utf-8"))


def run_agent(root: Path, case: dict, model: str, log_path: Path) -> tuple[int, float]:
    command = [sys.executable, "-m", "porry_agent", "--model", model]
    stdin_text = None
    if "turns" in case:
        stdin_text = "\n".join(case["turns"]) + "\nexit\n"
    else:
        command.append(case["task"])
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            command,
            cwd=root,
            stdout=stream,
            stderr=subprocess.STDOUT,
            input=stdin_text,
            text=True,
            env=os.environ.copy(),
            timeout=case["timeout_seconds"],
        )
    return completed.returncode, round(time.monotonic() - started, 1)


def process_metrics(log: str, duration: float) -> dict:
    completed_matches = list(re.finditer(r"\[done\][^\r\n]*?\bturns=(\d+)", log))
    completed = completed_matches[-1] if completed_matches else None
    process_log = log[: completed.start()] if completed is not None else log
    return {
        "turns": int(completed.group(1)) if completed is not None else None,
        "tool_errors": len(
            re.findall(r"\[result\]\s+\[工具错误 [a-z_]+\]", process_log)
        ),
        "patch_calls": log.count("[tool] apply_patch"),
        "stale_read_seen": "[工具错误 stale_read]" in process_log,
        "duration_seconds": duration,
    }


def run_case(case: dict, repeats: int, model: str, results_dir: Path) -> dict:
    runs = []
    for index in range(1, repeats + 1):
        run_dir = results_dir / case["name"] / f"run{index}"
        root = run_dir / "ws"
        root.mkdir(parents=True)
        build_workspace(root, case)
        log_path = run_dir / "agent.log"
        exit_code, duration = run_agent(root, case, model, log_path)
        log = log_path.read_text(encoding="utf-8")
        verdict = verifiers.evaluate(case, root, log)
        record = {
            "run": index,
            "exit_code": exit_code,
            **verdict,
            "process": process_metrics(log, duration),
        }
        record["passed"] = verdict["passed"] and exit_code == 0
        runs.append(record)
        checks = verdict["checks"]
        checks_text = "ALL_OK" if all(checks.values()) else str(checks)
        print(
            f"[{case['name']}] run{index} passed={record['passed']} "
            f"checks={checks_text} {duration}s",
            flush=True,
        )
    passed = sum(run["passed"] for run in runs)
    return {
        "name": case["name"],
        "capability": case["capability"],
        "runs": runs,
        "passed": passed,
        "pass_rate": round(passed / repeats, 3),
    }


def append_ledger(entry: dict) -> None:
    with (HERE / "ledger.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="冻结评测集执行器")
    parser.add_argument("--case", help="只跑指定题（逗号分隔）")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    if not os.environ.get("OPENLUX_API_KEY"):
        print("缺少 OPENLUX_API_KEY：请通过 zsh -ic 继承全局 shell 环境运行。")
        return 1
    suite = load_suite()
    cases = suite["cases"]
    if args.case:
        wanted = {name.strip() for name in args.case.split(",")}
        cases = [case for case in cases if case["name"] in wanted]
        if not cases:
            print(f"未找到题目：{args.case}")
            return 1
    repeats = args.repeats or suite.get("repeats_default", 3)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    results_dir = HERE / "results" / stamp
    results_dir.mkdir(parents=True)
    records = [run_case(case, repeats, args.model, results_dir) for case in cases]
    total_runs = sum(len(record["runs"]) for record in records)
    total_passed = sum(record["passed"] for record in records)
    suite_score = round(total_passed / total_runs, 3) if total_runs else 0.0
    summary = {
        "suite_version": suite["suite_version"],
        "git_commit": git_commit(),
        "model": args.model,
        "repeats": repeats,
        "suite_score": suite_score,
        "cases": records,
    }
    (results_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    append_ledger(
        {
            "timestamp": stamp,
            "suite_version": suite["suite_version"],
            "git_commit": summary["git_commit"],
            "model": args.model,
            "repeats": repeats,
            "suite_score": suite_score,
            "cases": {
                record["name"]: {
                    "runs": len(record["runs"]),
                    "passed": record["passed"],
                    "pass_rate": record["pass_rate"],
                }
                for record in records
            },
        }
    )
    print(f"[summary] suite_score={suite_score} ({total_passed}/{total_runs})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
