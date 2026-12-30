import pytest

from porry_agent.approval import BashApprovalRequest
from porry_agent.config import Settings, load_settings
from porry_agent.provider import MockProvider, ProviderError
from porry_agent.runtime import build_runtime, make_bash_approval

REQUEST = BashApprovalRequest(tool_name="Bash", command="git status", cwd=".")


class _FakeBash:
    def __init__(self, root, *, should_stop=None) -> None:
        self.root = root
        self.should_stop = should_stop
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_allow_policy_skips_confirm():
    asked: list[BashApprovalRequest] = []
    approve = make_bash_approval(
        Settings(model="mock", command_approval="allow"),
        lambda request: asked.append(request) or True,
    )

    assert approve(REQUEST) is True
    assert asked == []


def test_confirm_policy_asks_confirm_bash():
    asked: list[BashApprovalRequest] = []
    approve = make_bash_approval(
        Settings(model="mock"), lambda request: asked.append(request) or False
    )

    assert approve(REQUEST) is False
    assert asked == [REQUEST]
    assert asked[0].command == "git status"
    assert asked[0].cwd == "."


def test_confirm_policy_without_confirm_bash_denies():
    approve = make_bash_approval(Settings(model="mock"), None)

    assert approve(REQUEST) is False


def test_build_runtime_wires_confirm_bash(tmp_path):
    asked: list[BashApprovalRequest] = []
    runtime = build_runtime(
        Settings(model="mock", workspace_root=tmp_path),
        confirm_bash=lambda request: asked.append(request) or True,
    )
    try:
        result = runtime.tools["Bash"].handler({"command": "printf ok"})
    finally:
        runtime.close()

    assert result.ok is True
    assert "ok" in result.content
    assert len(asked) == 1
    request = asked[0]
    assert isinstance(request, BashApprovalRequest)
    assert request.command == "printf ok"
    assert request.cwd == "."


def test_build_runtime_assembles_tools_provider_and_system():
    runtime = build_runtime(load_settings(model="mock"))

    assert "read_file" in runtime.tools
    assert "Bash" in runtime.tools
    assert "TaskOutput" in runtime.tools
    assert "TaskStop" in runtime.tools
    assert "run_command" not in runtime.tools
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


def test_close_closes_bash_and_provider_once(monkeypatch):
    events: list[str] = []

    class RecordingBash(_FakeBash):
        def close(self) -> None:
            events.append("bash")

    class ClosingMock(MockProvider):
        def close(self) -> None:
            events.append("provider")

    monkeypatch.setattr("porry_agent.runtime.Bash", RecordingBash)
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, tools: ClosingMock()
    )

    runtime = build_runtime(load_settings(model="mock"))
    runtime.close()
    runtime.close()

    assert events == ["bash", "provider"]


def test_provider_failure_closes_bash(monkeypatch):
    instances: list[_FakeBash] = []

    class RecordingBash(_FakeBash):
        def __init__(self, root, *, should_stop=None) -> None:
            super().__init__(root, should_stop=should_stop)
            instances.append(self)

    def boom(settings, tools):
        raise ProviderError("未知厂商 'nope'。")

    monkeypatch.setattr("porry_agent.runtime.Bash", RecordingBash)
    monkeypatch.setattr("porry_agent.runtime.build_provider", boom)

    with pytest.raises(ProviderError):
        build_runtime(load_settings(model="nope:m"))

    assert [instance.closed for instance in instances] == [1]


def test_close_closes_provider_even_when_bash_close_fails(monkeypatch):
    """Bash 关闭失败时，Provider 仍要被关闭，异常照常抛出。"""
    runtime = build_runtime(load_settings(model="mock"))
    closed: list[str] = []

    def boom() -> None:
        closed.append("bash")
        raise RuntimeError("模拟 Bash 环境关闭失败")

    monkeypatch.setattr(runtime.bash, "close", boom)
    monkeypatch.setattr(runtime.provider, "close", lambda: closed.append("provider"))

    with pytest.raises(RuntimeError, match="模拟 Bash 环境关闭失败"):
        runtime.close()

    assert closed == ["bash", "provider"]
