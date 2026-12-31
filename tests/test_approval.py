import threading

import pytest

from porry_agent.approval import (
    ApprovalDecision,
    ApprovalRequest,
    BashApprovalRequest,
)
from porryagent_app.approval import ApprovalBridge, ApprovalError

REQUEST = BashApprovalRequest(
    tool_name="Bash", command="git status", cwd="/workspace/project"
)
ALLOW = ApprovalDecision(approved=True)
DENY = ApprovalDecision(approved=False)


class _Recorder:
    """记录界面收到的请求，并提供「已收到」信号。"""

    def __init__(self) -> None:
        self.requests: list[ApprovalRequest] = []
        self.notified = threading.Event()

    def __call__(self, request: ApprovalRequest) -> None:
        self.requests.append(request)
        self.notified.set()


class _FlakyNotifier:
    """第一次通知抛异常，之后正常记录。"""

    def __init__(self) -> None:
        self.calls = 0
        self.notified = threading.Event()

    def __call__(self, request: ApprovalRequest) -> None:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("界面已关闭")
        self.notified.set()


def _start(bridge: ApprovalBridge, request: ApprovalRequest = REQUEST):
    """在后台线程发起一次审批请求，返回线程与结果容器。"""
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(bridge.request(request))
        except BaseException as exc:  # 测试要看到桥接实际抛了什么
            outcome.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


def test_resolve_allow_returns_approved_decision():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert recorder.requests == [REQUEST]
    assert bridge.resolve(ALLOW) is True
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [ALLOW]


def test_resolve_deny_returns_denied_decision():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert bridge.resolve(DENY) is True
    thread.join(5)

    assert outcome == [DENY]


def test_decision_feedback_reaches_worker():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    decision = ApprovalDecision(approved=False, feedback="先跑测试")
    assert bridge.resolve(decision) is True
    thread.join(5)

    assert outcome == [decision]


def test_decision_persist_reaches_worker():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    decision = ApprovalDecision(approved=True, persist="user")
    assert bridge.resolve(decision) is True
    thread.join(5)

    assert outcome == [decision]


def test_close_denies_pending_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    bridge.close()
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [DENY]


def test_request_after_close_denies_without_blocking():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    bridge.close()

    assert bridge.request(REQUEST) == DENY
    assert recorder.requests == []


def test_second_concurrent_request_rejected():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    with pytest.raises(ApprovalError, match="已有待审批"):
        bridge.request(REQUEST)
    assert bridge.resolve(DENY) is True
    thread.join(5)

    assert outcome == [DENY]


def test_resolve_without_pending_is_ignored():
    bridge = ApprovalBridge()

    assert bridge.resolve(ALLOW) is False
    assert bridge.resolve(DENY) is False


def test_stale_resolve_does_not_approve_next_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert bridge.resolve(ALLOW) is True
    thread.join(5)
    assert outcome == [ALLOW]

    assert bridge.resolve(ALLOW) is False

    recorder.notified.clear()
    second, second_outcome = _start(bridge)
    assert recorder.notified.wait(5)
    second.join(0.2)
    assert second.is_alive()
    assert bridge.resolve(DENY) is True
    second.join(5)

    assert second_outcome == [DENY]


def test_stale_request_id_cannot_affect_next_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    first, first_outcome = _start(bridge)

    assert recorder.notified.wait(5)
    first_ticket = bridge.pending_ticket
    assert first_ticket is not None
    assert bridge.resolve(DENY, request_id=first_ticket.request_id) is True
    first.join(5)

    assert not first.is_alive()
    assert first_outcome == [DENY]
    assert bridge.pending_ticket is None
    assert bridge.confirm(first_ticket.request_id) is False
    assert bridge.resolve(ALLOW, request_id=first_ticket.request_id) is False

    recorder.notified.clear()
    second, second_outcome = _start(bridge)
    assert recorder.notified.wait(5)
    second_ticket = bridge.pending_ticket
    assert second_ticket is not None
    assert second_ticket.request_id != first_ticket.request_id
    assert bridge.confirm(first_ticket.request_id) is False
    assert bridge.resolve(ALLOW, request_id=first_ticket.request_id) is False
    second.join(0.1)
    assert second.is_alive()
    assert bridge.confirm(second_ticket.request_id) is True
    assert bridge.resolve(ALLOW, request_id=second_ticket.request_id) is True
    second.join(5)

    assert not second.is_alive()
    assert second_outcome == [ALLOW]


def test_allow_requires_mount_confirmation():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    ticket = bridge.pending_ticket
    assert ticket is not None
    assert bridge.resolve(ALLOW, request_id=ticket.request_id) is False
    assert bridge.resolve(DENY, request_id=ticket.request_id) is True
    thread.join(5)

    assert outcome == [DENY]


def test_confirm_rejects_unknown_request_id():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert bridge.confirm("not-a-ticket") is False
    assert bridge.resolve(DENY) is True
    thread.join(5)

    assert outcome == [DENY]


def test_notify_failure_does_not_block_and_frees_slot():
    notifier = _FlakyNotifier()
    bridge = ApprovalBridge(on_request=notifier)

    with pytest.raises(ApprovalError, match="无法把审批请求交给界面"):
        bridge.request(REQUEST)

    thread, outcome = _start(bridge)
    assert notifier.notified.wait(5)
    assert bridge.resolve(ALLOW) is True
    thread.join(5)

    assert outcome == [ALLOW]


def test_close_after_decision_keeps_decision():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert bridge.resolve(ALLOW) is True
    bridge.close()
    thread.join(5)

    assert outcome == [ALLOW]
    assert bridge.request(REQUEST) == DENY
