import threading

import pytest

from porry_agent.approval import ApprovalRequest, BashApprovalRequest
from porryagent_app.approval import ApprovalBridge, ApprovalError

REQUEST = BashApprovalRequest(tool_name="Bash", command="git status", cwd=".")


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


def _start(
    bridge: ApprovalBridge,
    request: ApprovalRequest = REQUEST,
    *,
    timeout_seconds: float | None = None,
):
    """在后台线程发起一次审批请求，返回线程与结果容器。"""
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(bridge.request(request, timeout_seconds=timeout_seconds))
        except BaseException as exc:  # 测试要看到桥接实际抛了什么
            outcome.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


def test_resolve_true_allows_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert recorder.requests == [REQUEST]
    assert bridge.resolve(True) is True
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [True]


def test_resolve_false_denies_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert bridge.resolve(False) is True
    thread.join(5)

    assert outcome == [False]


def test_close_denies_pending_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    bridge.close()
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [False]


def test_request_after_close_denies_without_blocking():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    bridge.close()

    assert bridge.request(REQUEST) is False
    assert recorder.requests == []


def test_second_concurrent_request_rejected():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    with pytest.raises(ApprovalError, match="已有待审批"):
        bridge.request(REQUEST)
    assert bridge.resolve(False) is True
    thread.join(5)

    assert outcome == [False]


def test_resolve_without_pending_is_ignored():
    bridge = ApprovalBridge()

    assert bridge.resolve(True) is False
    assert bridge.resolve(False) is False


def test_stale_resolve_does_not_approve_next_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert bridge.resolve(True) is True
    thread.join(5)
    assert outcome == [True]

    assert bridge.resolve(True) is False

    recorder.notified.clear()
    second, second_outcome = _start(bridge)
    assert recorder.notified.wait(5)
    second.join(0.2)
    assert second.is_alive()
    assert bridge.resolve(False) is True
    second.join(5)

    assert second_outcome == [False]


def test_timed_out_ticket_cannot_affect_next_request():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder, timeout_seconds=1)
    first, first_outcome = _start(bridge, timeout_seconds=0.05)

    assert recorder.notified.wait(5)
    first_ticket = bridge.pending_ticket
    assert first_ticket is not None
    first.join(5)

    assert not first.is_alive()
    assert first_outcome == [False]
    assert bridge.pending_ticket is None
    assert bridge.confirm(first_ticket.request_id) is False
    assert bridge.resolve(True, request_id=first_ticket.request_id) is False

    recorder.notified.clear()
    second, second_outcome = _start(bridge)
    assert recorder.notified.wait(5)
    second_ticket = bridge.pending_ticket
    assert second_ticket is not None
    assert second_ticket.request_id != first_ticket.request_id
    assert bridge.confirm(first_ticket.request_id) is False
    assert bridge.resolve(True, request_id=first_ticket.request_id) is False
    second.join(0.1)
    assert second.is_alive()
    assert bridge.confirm(second_ticket.request_id) is True
    assert bridge.resolve(True, request_id=second_ticket.request_id) is True
    second.join(5)

    assert not second.is_alive()
    assert second_outcome == [True]


def test_notify_failure_does_not_block_and_frees_slot():
    notifier = _FlakyNotifier()
    bridge = ApprovalBridge(on_request=notifier)

    with pytest.raises(ApprovalError, match="无法把审批请求交给界面"):
        bridge.request(REQUEST)

    thread, outcome = _start(bridge)
    assert notifier.notified.wait(5)
    assert bridge.resolve(True) is True
    thread.join(5)

    assert outcome == [True]


def test_close_after_decision_keeps_decision():
    recorder = _Recorder()
    bridge = ApprovalBridge(on_request=recorder)
    thread, outcome = _start(bridge)

    assert recorder.notified.wait(5)
    assert bridge.resolve(True) is True
    bridge.close()
    thread.join(5)

    assert outcome == [True]
    assert bridge.request(REQUEST) is False
