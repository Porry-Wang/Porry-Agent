import pytest

from porry_agent.approval import (
    ApprovalDecision,
    BashApprovalRequest,
    WriteApprovalRequest,
)
from porry_agent.approval_store import SECRET_REFUSED, ApprovalStore
from porry_agent.config import Settings, load_settings
from porry_agent.provider import MockProvider, ProviderError
from porry_agent.runtime import (
    build_runtime,
    make_bash_approval,
    make_write_approval,
)

REQUEST = BashApprovalRequest(
    tool_name="Bash", command="git status", cwd="/workspace/project"
)
WRITE_REQUEST = WriteApprovalRequest(
    tool_name="write_file", cwd="/workspace/project", target="a.txt"
)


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
        Settings(model="mock", bash_approval="allow"),
        lambda request: asked.append(request) or ApprovalDecision(approved=True),
    )

    assert approve(REQUEST) == ApprovalDecision(approved=True)
    assert asked == []


def test_confirm_policy_asks_confirm_bash():
    asked: list[BashApprovalRequest] = []
    approve = make_bash_approval(
        Settings(model="mock"),
        lambda request: asked.append(request) or ApprovalDecision(approved=False),
    )

    assert approve(REQUEST) == ApprovalDecision(approved=False)
    assert asked == [REQUEST]
    assert asked[0].command == "git status"
    assert asked[0].cwd == "/workspace/project"


def test_confirm_policy_passes_through_decision():
    decision = ApprovalDecision(approved=False, feedback="先跑测试")
    approve = make_bash_approval(Settings(model="mock"), lambda request: decision)

    assert approve(REQUEST) is decision


def test_confirm_policy_without_confirm_bash_denies():
    approve = make_bash_approval(Settings(model="mock"), None)

    assert approve(REQUEST) == ApprovalDecision(approved=False)


def test_write_allow_policy_skips_confirm():
    asked: list[WriteApprovalRequest] = []
    approve = make_write_approval(
        Settings(model="mock", write_approval="allow"),
        lambda request: asked.append(request) or ApprovalDecision(approved=True),
    )

    assert approve(WRITE_REQUEST) == ApprovalDecision(approved=True)
    assert asked == []


def test_write_confirm_policy_without_callback_denies():
    approve = make_write_approval(Settings(model="mock"), None)

    assert approve(WRITE_REQUEST) == ApprovalDecision(approved=False)


def test_write_confirm_policy_passes_through_decision():
    decision = ApprovalDecision(approved=True, persist="user")
    approve = make_write_approval(Settings(model="mock"), lambda request: decision)

    assert approve(WRITE_REQUEST) is decision


def test_build_runtime_wires_confirm_bash(tmp_path):
    asked: list[BashApprovalRequest] = []
    runtime = build_runtime(
        Settings(model="mock", workspace_root=tmp_path),
        confirm_bash=lambda request: asked.append(request)
        or ApprovalDecision(approved=True),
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
    assert request.cwd == str(tmp_path)


def test_build_runtime_wires_confirm_write(tmp_path):
    asked: list[WriteApprovalRequest] = []
    runtime = build_runtime(
        Settings(model="mock", workspace_root=tmp_path),
        confirm_write=lambda request: asked.append(request)
        or ApprovalDecision(approved=True),
    )
    try:
        result = runtime.tools["write_file"].handler(
            {"path": "new.txt", "content": "hello"}
        )
    finally:
        runtime.close()

    assert result.ok is True
    assert len(asked) == 1
    request = asked[0]
    assert isinstance(request, WriteApprovalRequest)
    assert request.target == "new.txt"
    assert request.cwd == str(tmp_path)


def test_store_hit_skips_confirm_and_notifies(tmp_path):
    store = ApprovalStore(tmp_path / "approvals.json")
    store.remember(REQUEST)
    asked: list[BashApprovalRequest] = []
    notices: list[str] = []
    approve = make_bash_approval(
        Settings(model="mock"),
        lambda request: asked.append(request) or ApprovalDecision(approved=False),
        store=store,
        on_notice=notices.append,
    )

    assert approve(REQUEST) == ApprovalDecision(approved=True)
    assert asked == []
    assert notices == [f"已按长期授权放行：{REQUEST.command}"]


def test_persist_user_writes_store_and_next_call_skips_confirm(tmp_path):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)
    asked: list[BashApprovalRequest] = []
    approve = make_bash_approval(
        Settings(model="mock"),
        lambda request: asked.append(request)
        or ApprovalDecision(approved=True, persist="user"),
        store=store,
    )

    first = approve(REQUEST)
    second = approve(REQUEST)

    assert first == ApprovalDecision(approved=True, persist="user")
    assert second == ApprovalDecision(approved=True)
    assert len(asked) == 1
    assert path.exists()


def test_persist_once_does_not_write_store(tmp_path):
    path = tmp_path / "approvals.json"
    approve = make_bash_approval(
        Settings(model="mock"),
        lambda request: ApprovalDecision(approved=True),
        store=ApprovalStore(path),
    )

    approve(REQUEST)

    assert not path.exists()


def test_secret_command_is_allowed_once_but_not_persisted(tmp_path):
    path = tmp_path / "approvals.json"
    notices: list[str] = []
    secret_request = BashApprovalRequest(
        tool_name="Bash",
        command="curl -H 'Authorization: Bearer abc123'",
        cwd="/workspace/project",
    )
    approve = make_bash_approval(
        Settings(model="mock"),
        lambda request: ApprovalDecision(approved=True, persist="user"),
        store=ApprovalStore(path),
        on_notice=notices.append,
    )

    decision = approve(secret_request)

    assert decision.approved is True
    assert notices == [SECRET_REFUSED]
    assert not path.exists()


def test_allow_policy_does_not_touch_store(tmp_path):
    notices: list[str] = []
    approve = make_bash_approval(
        Settings(model="mock", bash_approval="allow"),
        None,
        store=ApprovalStore(tmp_path / "approvals.json"),
        on_notice=notices.append,
    )

    assert approve(REQUEST) == ApprovalDecision(approved=True)
    assert notices == []


def test_build_runtime_auto_approves_stored_command(tmp_path):
    store = ApprovalStore(tmp_path / "approvals.json")
    asked: list[BashApprovalRequest] = []
    runtime = build_runtime(
        Settings(model="mock", workspace_root=tmp_path),
        confirm_bash=lambda request: asked.append(request)
        or ApprovalDecision(approved=False),
        approval_store=store,
    )
    store.remember(
        BashApprovalRequest(
            tool_name="Bash", command="printf ok", cwd=str(tmp_path)
        )
    )
    try:
        result = runtime.tools["Bash"].handler({"command": "printf ok"})
    finally:
        runtime.close()

    assert result.ok is True
    assert asked == []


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
