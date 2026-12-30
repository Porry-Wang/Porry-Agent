"""工具审批请求协议：与命令执行器无关的审批对象与回调类型。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ApprovalRequest:
    """一次待审批工具调用的通用描述。"""

    tool_name: str
    cwd: str = "."

    @property
    def argv(self) -> tuple[str, ...]:
        """仅供尚未迁移的审批界面读取；不参与命令执行。"""
        return (self.tool_name,)


@dataclass(frozen=True, kw_only=True)
class BashApprovalRequest(ApprovalRequest):
    """一次待审批的 Bash 调用；command 为原始 shell 文本。"""

    command: str
    description: str = ""

    @property
    def argv(self) -> tuple[str, ...]:
        """仅供尚未迁移的审批界面读取；不参与命令执行。"""
        return (self.tool_name, "-lc", self.command)


@dataclass(frozen=True, kw_only=True, init=False)
class WriteApprovalRequest(ApprovalRequest):
    """一次待审批的文件写操作；target 为目标路径，diff 用于展示。"""

    target: str = ""
    summary: str = ""
    diff: str = ""

    def __init__(
        self,
        *,
        tool_name: str = "write_file",
        target: str = "",
        cwd: str = ".",
        summary: str = "",
        diff: str = "",
        argv: tuple[str, ...] | None = None,
    ) -> None:
        # argv 仅承接尚未迁移的旧审批界面调用，不参与执行。
        if argv is not None:
            tool_name = argv[0] if argv else tool_name
            target = argv[1] if len(argv) > 1 else target
        object.__setattr__(self, "tool_name", tool_name)
        object.__setattr__(self, "cwd", cwd)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "summary", summary)
        object.__setattr__(self, "diff", diff)

    @property
    def argv(self) -> tuple[str, ...]:
        """仅供尚未迁移的审批界面读取；不参与命令执行。"""
        return (self.tool_name, self.target) if self.target else (self.tool_name,)


ApprovalHandler = Callable[[ApprovalRequest], bool]
