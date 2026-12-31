"""运行时装配：命令会话、工具集、Provider 与系统提示的一次性组装。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from porry_agent.approval import (
    ApprovalDecision,
    ApprovalHandler,
    ApprovalRequest,
    BashApprovalRequest,
)
from porry_agent.approval_store import ApprovalStore
from porry_agent.bash import Bash
from porry_agent.cancellation import StopSignal
from porry_agent.config import Settings
from porry_agent.provider import MockProvider, Provider
from porry_agent.provider_factory import build_provider
from porry_agent.tools import ToolSpec, build_default_tools, render_system_prompt

MOCK_NOTICE = (
    "[警告] 未指定模型，当前为离线 mock（只回声，不调用真实模型）。"
    "设置 PORRY_AGENT_MODEL 或 --model 接入真实模型。"
)

ApprovalNotice = Callable[[str], None]


def make_bash_approval(
    settings: Settings,
    confirm_bash: ApprovalHandler | None,
    *,
    store: ApprovalStore | None = None,
    on_notice: ApprovalNotice | None = None,
) -> ApprovalHandler:
    """按配置生成 Bash 审批回调。

    bash_approval 为 allow 时直接放行；命中长期授权时放行并留痕；
    为 confirm 时交给 confirm_bash，回调缺省则一律拒绝，不阻塞。
    决定带 persist="user" 时写入长期授权，未能持久化仍放行本次并给出提示。
    """

    def notify(message: str) -> None:
        if on_notice is not None:
            on_notice(message)

    def approve(request: ApprovalRequest) -> ApprovalDecision:
        if settings.bash_approval == "allow":
            return ApprovalDecision(approved=True)
        is_bash = isinstance(request, BashApprovalRequest)
        if store is not None and is_bash and store.matches(request):
            notify(f"已按长期授权放行：{request.command}")
            return ApprovalDecision(approved=True)
        if confirm_bash is None:
            return ApprovalDecision(approved=False)
        decision = confirm_bash(request)
        if (
            store is not None
            and is_bash
            and decision.approved
            and decision.persist == "user"
        ):
            reason = store.remember(request)
            if reason is not None:
                notify(reason)
        return decision

    return approve


def make_write_approval(
    settings: Settings, confirm_write: ApprovalHandler | None
) -> ApprovalHandler:
    """按配置生成文件写操作审批回调。"""

    def approve(request: ApprovalRequest) -> ApprovalDecision:
        if settings.write_approval == "allow":
            return ApprovalDecision(approved=True)
        if confirm_write is None:
            return ApprovalDecision(approved=False)
        return confirm_write(request)

    return approve


@dataclass
class Runtime:
    settings: Settings
    bash: Bash
    tools: dict[str, ToolSpec]
    provider: Provider
    system: str
    _closed: bool = field(default=False, repr=False)

    @property
    def is_mock(self) -> bool:
        return isinstance(self.provider, MockProvider)

    @property
    def mock_notice(self) -> str | None:
        """未显式指定模型而落到离线 mock 时的提示文本；否则为 None。"""
        if not self.is_mock or "model" in self.settings.model_fields_set:
            return None
        return MOCK_NOTICE

    def close(self) -> None:
        """关闭 Bash 执行环境与 Provider；重复调用只生效一次。

        任一资源关闭失败不影响另一方；首个异常照常抛出。
        """
        if self._closed:
            return
        self._closed = True

        try:
            self.bash.close()
        finally:
            self.provider.close()


def build_runtime(
    settings: Settings,
    *,
    confirm_bash: ApprovalHandler | None = None,
    confirm_write: ApprovalHandler | None = None,
    should_stop: StopSignal | None = None,
    approval_store: ApprovalStore | None = None,
    on_approval_notice: ApprovalNotice | None = None,
) -> Runtime:
    """按配置组装运行时；Provider 组装失败时先关闭 Bash 环境再抛错。

    不配置日志：日志归入口层负责，库不改动调用方的日志器。
    """
    bash = Bash(
        settings.resolved_workspace_root,
        should_stop=should_stop,
    )
    try:
        tools = build_default_tools(
            settings.resolved_workspace_root,
            approve_bash=make_bash_approval(
                settings,
                confirm_bash,
                store=approval_store,
                on_notice=on_approval_notice,
            ),
            approve_write=make_write_approval(
                settings,
                confirm_write if confirm_write is not None else confirm_bash,
            ),
            bash=bash,
            should_stop=should_stop,
        )
        provider = build_provider(settings, tools)
    except Exception:
        bash.close()
        raise
    return Runtime(
        settings=settings,
        bash=bash,
        tools=tools,
        provider=provider,
        system=render_system_prompt(
            tools, workspace_root=settings.resolved_workspace_root
        ),
    )
