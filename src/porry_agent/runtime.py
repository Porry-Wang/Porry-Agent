"""运行时装配：命令会话、工具集、Provider 与系统提示的一次性组装。"""

from __future__ import annotations

from dataclasses import dataclass, field

from porry_agent.bash import Bash
from porry_agent.cancellation import StopSignal
from porry_agent.command_runner import CommandApproval, CommandRequest
from porry_agent.config import Settings
from porry_agent.provider import MockProvider, Provider
from porry_agent.provider_factory import build_provider
from porry_agent.tools import ToolSpec, build_default_tools, render_system_prompt

MOCK_NOTICE = (
    "[警告] 未指定模型，当前为离线 mock（只回声，不调用真实模型）。"
    "设置 PORRY_AGENT_MODEL 或 --model 接入真实模型。"
)


def make_command_approval(
    settings: Settings, confirm_command: CommandApproval | None
) -> CommandApproval:
    """按配置生成命令审批回调。

    command_approval 为 allow 时直接放行；为 confirm 时交给 confirm_command，
    confirm_command 缺省则一律拒绝，不阻塞。
    """

    def approve(request: CommandRequest) -> bool:
        if settings.command_approval == "allow":
            return True
        if confirm_command is None:
            return False
        return confirm_command(request)

    return approve


def make_write_approval(
    settings: Settings, confirm_write: CommandApproval | None
) -> CommandApproval:
    """按配置生成文件写操作审批回调。"""

    def approve(request: CommandRequest) -> bool:
        if settings.write_approval == "allow":
            return True
        if confirm_write is None:
            return False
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
    confirm_command: CommandApproval | None = None,
    confirm_write: CommandApproval | None = None,
    should_stop: StopSignal | None = None,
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
            approve_command=make_command_approval(settings, confirm_command),
            approve_write=make_write_approval(
                settings,
                confirm_write if confirm_write is not None else confirm_command,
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
