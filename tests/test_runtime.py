import pytest

from porry_agent.command_runner import CommandRequest
from porry_agent.config import Settings, load_settings
from porry_agent.openai_provider import ProviderError
from porry_agent.provider import MockProvider
from porry_agent.runtime import build_runtime, make_command_approval

REQUEST = CommandRequest(argv=("git", "status"), cwd=".")


class _FakeSessions:
    def __init__(self, root) -> None:
        self.root = root
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_allow_policy_skips_confirm():
    asked: list[CommandRequest] = []
    approve = make_command_approval(
        Settings(model="mock", command_approval="allow"),
        lambda request: asked.append(request) or True,
    )

    assert approve(REQUEST) is True
    assert asked == []


def test_confirm_policy_asks_confirm_command():
    asked: list[CommandRequest] = []
    approve = make_command_approval(
        Settings(model="mock"), lambda request: asked.append(request) or False
    )

    assert approve(REQUEST) is False
    assert asked == [REQUEST]


def test_confirm_policy_without_confirm_command_denies():
    approve = make_command_approval(Settings(model="mock"), None)

    assert approve(REQUEST) is False


def test_build_runtime_assembles_tools_provider_and_system():
    runtime = build_runtime(load_settings(model="mock"))

    assert "read_file" in runtime.tools
    assert "run_command" in runtime.tools
    assert runtime.system
    assert "启动时工作区顶层快照" in runtime.system
    assert isinstance(runtime.provider, MockProvider)

    runtime.close()


def test_mock_notice_only_when_model_not_specified(monkeypatch):
    monkeypatch.delenv("PORRY_AGENT_MODEL", raising=False)
    implicit = build_runtime(load_settings())
    explicit = build_runtime(load_settings(model="mock"))

    assert implicit.is_mock is True
    assert "未指定模型" in implicit.mock_notice
    assert explicit.mock_notice is None

    implicit.close()
    explicit.close()


def test_close_closes_sessions_and_provider_once(monkeypatch):
    events: list[str] = []

    class RecordingSessions(_FakeSessions):
        def close(self) -> None:
            events.append("sessions")

    class ClosingMock(MockProvider):
        def close(self) -> None:
            events.append("provider")

    monkeypatch.setattr("porry_agent.runtime.CommandSessions", RecordingSessions)
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, tools: ClosingMock()
    )

    runtime = build_runtime(load_settings(model="mock"))
    runtime.close()
    runtime.close()

    assert events == ["sessions", "provider"]


def test_provider_failure_closes_sessions(monkeypatch):
    sessions: list[_FakeSessions] = []

    class RecordingSessions(_FakeSessions):
        def __init__(self, root) -> None:
            super().__init__(root)
            sessions.append(self)

    def boom(settings, tools):
        raise ProviderError("未知厂商 'nope'。")

    monkeypatch.setattr("porry_agent.runtime.CommandSessions", RecordingSessions)
    monkeypatch.setattr("porry_agent.runtime.build_provider", boom)

    with pytest.raises(ProviderError):
        build_runtime(load_settings(model="nope:m"))

    assert [session.closed for session in sessions] == [1]


def test_close_closes_provider_even_when_sessions_close_fails(monkeypatch):
    """命令会话关闭失败时，Provider 仍要被关闭，异常照常抛出。"""
    runtime = build_runtime(load_settings(model="mock"))
    closed: list[str] = []

    def boom() -> None:
        closed.append("sessions")
        raise RuntimeError("模拟命令会话关闭失败")

    monkeypatch.setattr(runtime.sessions, "close", boom)
    monkeypatch.setattr(runtime.provider, "close", lambda: closed.append("provider"))

    with pytest.raises(RuntimeError, match="模拟命令会话关闭失败"):
        runtime.close()

    assert closed == ["sessions", "provider"]
