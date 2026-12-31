"""命令行入口：一次性任务，串联配置、运行时与主循环。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from porry_agent.approval import (
    BASH_APPROVAL_OPTIONS,
    BASH_APPROVAL_QUESTION,
    WRITE_APPROVAL_OPTIONS,
    WRITE_APPROVAL_QUESTION,
    ApprovalDecision,
    ApprovalHandler,
    ApprovalOptionKind,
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


def _option_kind(
    options: tuple[tuple[str, ApprovalOptionKind], ...], answer: str
) -> ApprovalOptionKind | None:
    """把用户输入的序号映射到选项语义；无法识别时返回 None。"""
    try:
        index = int(answer) - 1
    except ValueError:
        return None
    if not 0 <= index < len(options):
        return None
    return options[index][1]


def make_cli_approval(workspace_root: Path | str) -> ApprovalHandler:
    """生成命令行审批回调：展示工具、目录与原文，按数字选项返回决定。

    选项文案与终端界面共用；cwd 为工作区根时不渲染目录行，越界或无法核对时
    format_cwd 自带告警前缀。无法识别的输入按拒绝处理并给出提示，不静默放行。
    展示文本一律先脱敏，避免把密钥打印到终端或日志。
    """

    def confirm(request: ApprovalRequest) -> ApprovalDecision:
        is_write = isinstance(request, WriteApprovalRequest)
        if not is_write and not isinstance(request, BashApprovalRequest):
            raise TypeError(f"不支持的审批请求类型：{type(request).__name__}")

        def show(text: str) -> None:
            print(redact_text(text), file=sys.stderr)

        show(f"Tool: {request.tool_name}")
        cwd_text, _ = format_cwd(request, workspace_root)
        if cwd_text:
            show(f"Cwd: {cwd_text}")
        if is_write:
            if request.target:
                show(f"File: {request.target}")
            if request.summary:
                show(f"Summary: {request.summary}")
            if request.diff:
                show(f"Diff:\n{request.diff.rstrip()}")
            question = WRITE_APPROVAL_QUESTION
            options = WRITE_APPROVAL_OPTIONS
        else:
            if request.description:
                show(request.description)
            show(f"Command: {request.command}")
            question = BASH_APPROVAL_QUESTION
            options = BASH_APPROVAL_OPTIONS

        show("")
        show(question)
        show("")
        for index, (label, _) in enumerate(options, start=1):
            show(f"  {index}. {label}")

        try:
            answer = input(f"Choose [1-{len(options)}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            return ApprovalDecision(approved=False)

        kind = _option_kind(options, answer)
        if kind is None:
            show(f"无法识别的选项：{answer}，已按拒绝处理。")
            return ApprovalDecision(approved=False)
        if kind == "allow":
            return ApprovalDecision(approved=True)
        if kind == "always":
            return ApprovalDecision(approved=True, persist="user")
        if kind == "feedback":
            try:
                reason = input("Reason: ").strip()
            except (EOFError, KeyboardInterrupt):
                return ApprovalDecision(approved=False)
            return ApprovalDecision(approved=False, feedback=reason)
        return ApprovalDecision(approved=False)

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
