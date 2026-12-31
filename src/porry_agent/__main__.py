"""命令行入口：一次性任务，串联配置、运行时与主循环。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from porry_agent.approval import (
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    BashApprovalRequest,
    WriteApprovalRequest,
    format_cwd,
)
from porry_agent.approval_store import ApprovalStore
from porry_agent.config import ConfigError, Settings, load_settings
from porry_agent.logging_setup import setup_logging
from porry_agent.loop import LoopError, run_loop
from porry_agent.messages import ToolCall
from porry_agent.provider import ProviderError
from porry_agent.redaction import redact_text
from porry_agent.runtime import build_runtime
from porry_agent.tools import make_executor


def make_cli_approval(workspace_root: Path | str) -> ApprovalHandler:
    """生成命令行审批回调：展示工具、目录与原文，读取 y/N 决定。

    cwd 为工作区根时不渲染目录行；越界或无法核对时 format_cwd 自带告警前缀。
    展示文本一律先脱敏，避免把密钥打印到终端或日志。
    """

    def confirm(request: ApprovalRequest) -> ApprovalDecision:
        header = f"工具：{request.tool_name}"
        cwd_text = format_cwd(request, workspace_root)[0]
        if cwd_text:
            header += f"｜工作目录：{cwd_text}"
        print(redact_text(header), file=sys.stderr)
        if isinstance(request, BashApprovalRequest):
            if request.description:
                print(f"目的：{redact_text(request.description)}", file=sys.stderr)
            print(f"命令：{redact_text(request.command)}", file=sys.stderr)
            question = "允许执行该命令？[y/N] "
        elif isinstance(request, WriteApprovalRequest):
            if request.target:
                print(f"文件：{redact_text(request.target)}", file=sys.stderr)
            if request.summary:
                print(f"摘要：{redact_text(request.summary)}", file=sys.stderr)
            if request.diff:
                print(f"差异：\n{redact_text(request.diff)}", file=sys.stderr)
            print("写操作会修改工作区内的文件。", file=sys.stderr)
            question = "允许应用该文件变更？[y/N] "
        else:
            raise TypeError(f"不支持的审批请求类型：{type(request).__name__}")
        try:
            answer = input(question)
        except (EOFError, KeyboardInterrupt):
            return ApprovalDecision(approved=False)
        approved = answer.strip().lower() in {"y", "yes"}
        return ApprovalDecision(approved=approved)

    return confirm


def main(
    argv: list[str] | None = None,
    *,
    approval_store: ApprovalStore | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="porry_agent", description="PorryAgent 任务入口"
    )
    parser.add_argument(
        "task",
        nargs="?",
        default=None,
        help="自然语言任务描述",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="模型选择：「厂商:模型名」或裸模型名（用默认厂商）",
    )
    args = parser.parse_args(argv)
    if args.task is None:
        print("请提供任务描述；交互模式请运行 porryagent。", file=sys.stderr)
        return 2

    settings: Settings | None = None
    try:
        overrides = {"model": args.model} if args.model is not None else {}
        settings = load_settings(**overrides)
        setup_logging(settings.log_level)
        runtime = build_runtime(
            settings,
            confirm_bash=make_cli_approval(settings.resolved_workspace_root),
            approval_store=approval_store if approval_store is not None else ApprovalStore(),
            on_approval_notice=lambda message: print(
                f"[提示] {message}", file=sys.stderr
            ),
        )
    except (ConfigError, ProviderError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        if settings is not None:
            print(
                f"默认厂商：{settings.vendor or '未设置'}｜"
                f"工作目录：{settings.resolved_workspace_root}",
                file=sys.stderr,
            )
        return 1

    kind = "离线 mock" if runtime.is_mock else "OpenAI 兼容"
    print(
        f"模型：{settings.model}｜默认厂商：{settings.vendor or '未设置'}｜"
        f"类型：{kind}｜工作目录：{settings.resolved_workspace_root}"
    )
    if runtime.mock_notice:
        print(runtime.mock_notice, file=sys.stderr)

    executor = make_executor(runtime.tools)

    def traced(call: ToolCall) -> str:
        print(f"[tool] {call.name} {call.arguments}")
        output = executor(call)
        print(f"[result] {output[:200]}")
        return output

    try:
        result = run_loop(
            runtime.provider,
            args.task,
            max_turns=settings.max_turns,
            system_prompt=runtime.system,
            tool_executor=traced,
        )
    except (ProviderError, LoopError) as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1
    finally:
        runtime.close()

    print(f"[done] turns={result.turns} stop={result.stop_reason}")
    print(result.messages[-1].content)
    return 0 if result.stop_reason == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
