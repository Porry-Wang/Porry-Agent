"""工具审批请求协议：与命令执行器无关的审批对象与回调类型。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ApprovalRequest:
    """一次待审批工具调用的通用描述。"""

    tool_name: str
    cwd: str = "."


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


ApprovalHandler = Callable[[ApprovalRequest], bool]
