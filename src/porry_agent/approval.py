"""工具审批请求协议：与命令执行器无关的审批对象与回调类型。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class ApprovalRequest:
    """一次待审批工具调用的通用描述；cwd 为执行位置的绝对路径。"""

    tool_name: str
    cwd: str


@dataclass(frozen=True, kw_only=True)
class BashApprovalRequest(ApprovalRequest):
    """一次待审批的 Bash 调用；command 为原始 shell 文本。"""

    command: str
    description: str = ""


@dataclass(frozen=True, kw_only=True)
class WriteApprovalRequest(ApprovalRequest):
    """一次待审批的文件写操作；target 为目标路径，diff 用于展示。"""

    target: str = ""
    summary: str = ""
    diff: str = ""


@dataclass(frozen=True, kw_only=True)
class ApprovalDecision:
    """一次审批结果：是否放行、是否写入长期授权、拒绝时用户给的说明。"""

    approved: bool
    persist: Literal["once", "user"] = "once"
    feedback: str = ""


ApprovalHandler = Callable[[ApprovalRequest], ApprovalDecision]

ApprovalOptionKind = Literal["allow", "always", "feedback", "deny"]

# 选项文案与问句由命令行与终端界面共用，避免两处漂移。
BASH_APPROVAL_OPTIONS: tuple[tuple[str, ApprovalOptionKind], ...] = (
    ("Allow once", "allow"),
    ("Always allow this exact command for future sessions [user]", "always"),
    ("Reject and type something", "feedback"),
    ("No", "deny"),
)
WRITE_APPROVAL_OPTIONS: tuple[tuple[str, ApprovalOptionKind], ...] = (
    ("Allow once", "allow"),
    ("Reject and type something", "feedback"),
    ("No", "deny"),
)
BASH_APPROVAL_QUESTION = "Allow this command to run?"
WRITE_APPROVAL_QUESTION = "Allow this file change?"


def format_cwd(
    request: ApprovalRequest, workspace_root: Path | str
) -> tuple[str, bool]:
    """审批展示用的工作目录文案，返回 (文案, 是否越界)。

    cwd 位于工作区根时文案为空串，调用方据此不渲染这一行；
    相对路径无法核对，按越界告警处理。
    """
    cwd = Path(request.cwd)
    if not cwd.is_absolute():
        return f"⚠ {request.cwd} (unverified)", True
    try:
        relative = cwd.relative_to(Path(workspace_root))
    except ValueError:
        return f"⚠ {cwd} (outside workspace)", True
    if not relative.parts:
        return "", False
    return relative.as_posix(), False
