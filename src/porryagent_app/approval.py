"""线程审批桥接：工作线程挂出请求后阻塞，界面线程提交决定。"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from porry_agent.approval import ApprovalDecision, ApprovalRequest


class ApprovalError(Exception):
    """审批桥接被误用：已有待审批请求，或请求无法交给界面。"""


@dataclass(frozen=True)
class ApprovalTicket:
    """一次待审批请求的身份与请求体。"""

    request_id: str
    command: ApprovalRequest


class ApprovalBridge:
    def __init__(
        self, on_request: Callable[[ApprovalRequest], None] | None = None
    ) -> None:
        """on_request 在工作线程里被调用，用来通知界面弹出审批窗口。"""
        self._on_request = on_request
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._ticket: ApprovalTicket | None = None
        self._decision: ApprovalDecision | None = None
        self._mount_confirmed = False
        self._closed = False

    @property
    def pending_ticket(self) -> ApprovalTicket | None:
        """返回当前待审批请求的快照；没有请求时返回 None。"""
        with self._lock:
            return self._ticket

    def request(self, request: ApprovalRequest) -> ApprovalDecision:
        """挂出请求并阻塞到界面给出决定；桥接已关闭时立即拒绝。

        同一时间只允许一个待审批请求，第二个请求抛 ApprovalError。
        界面必须在窗口挂载后确认请求标识，否则允许决定会被拒绝。
        """
        with self._lock:
            if self._closed:
                return ApprovalDecision(approved=False)
            if self._ticket is not None:
                raise ApprovalError("已有待审批的命令请求。")
            ticket = ApprovalTicket(request_id=uuid.uuid4().hex, command=request)
            self._ticket = ticket
            self._decision = None
            self._mount_confirmed = False
            self._event.clear()
        try:
            if self._on_request is not None:
                try:
                    self._on_request(request)
                except Exception as exc:
                    raise ApprovalError(f"无法把审批请求交给界面：{exc}") from exc
            self._event.wait()
            with self._lock:
                decision = self._decision
            if decision is not None:
                return decision
            return ApprovalDecision(approved=False)
        finally:
            with self._lock:
                if (
                    self._ticket is not None
                    and self._ticket.request_id == ticket.request_id
                ):
                    self._ticket = None
                    self._decision = None
                    self._mount_confirmed = False
                    self._event.clear()

    def confirm(self, request_id: str) -> bool:
        """确认审批窗口已挂载；请求已失效或已决定时返回 False。"""
        with self._lock:
            ticket = self._ticket
            if (
                self._closed
                or ticket is None
                or ticket.request_id != request_id
                or self._decision is not None
            ):
                return False
            self._mount_confirmed = True
            return True

    def resolve(
        self, decision: ApprovalDecision, *, request_id: str | None = None
    ) -> bool:
        """提交决定并唤醒工作线程；没有待审批请求或已有决定时返回 False。

        指定 request_id 时拒绝错号决定；允许决定还必须先确认窗口已挂载。
        """
        with self._lock:
            ticket = self._ticket
            if ticket is None or self._decision is not None:
                return False
            if request_id is not None:
                if ticket.request_id != request_id:
                    return False
                if decision.approved and not self._mount_confirmed:
                    return False
            self._decision = decision
            self._event.set()
            return True

    def close(self) -> None:
        """关闭桥接：等待中的请求按拒绝唤醒，之后的请求立即拒绝。"""
        with self._lock:
            self._closed = True
            if self._ticket is not None and self._decision is None:
                self._decision = ApprovalDecision(approved=False)
                self._event.set()
