"""线程审批桥接：工作线程挂出命令请求后阻塞，界面线程提交决定。"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from porry_agent.command_runner import CommandRequest

DEFAULT_APPROVAL_TIMEOUT_SECONDS = 60.0


class ApprovalError(Exception):
    """审批桥接被误用：已有待审批请求，或请求无法交给界面。"""


@dataclass(frozen=True)
class ApprovalTicket:
    """一次待审批请求的身份、命令与截止时间。"""

    request_id: str
    command: CommandRequest
    timeout_seconds: float
    deadline: float


class ApprovalBridge:
    def __init__(
        self,
        on_request: Callable[[CommandRequest], None] | None = None,
        *,
        timeout_seconds: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
    ) -> None:
        """on_request 在工作线程里被调用，用来通知界面弹出审批窗口。"""
        self._validate_timeout(timeout_seconds)
        self._on_request = on_request
        self._timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._ticket: ApprovalTicket | None = None
        self._decision: bool | None = None
        self._mount_confirmed = False
        self._closed = False

    @staticmethod
    def _validate_timeout(timeout_seconds: float) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("审批超时时间必须是大于 0 的有限数值。")

    @property
    def pending_ticket(self) -> ApprovalTicket | None:
        """返回当前待审批请求的快照；没有请求时返回 None。"""
        with self._lock:
            return self._ticket

    def request(
        self, request: CommandRequest, *, timeout_seconds: float | None = None
    ) -> bool:
        """挂出请求并阻塞到界面给出决定或超时；桥接已关闭时立即拒绝。

        同一时间只允许一个待审批请求，第二个请求抛 ApprovalError。
        界面必须在窗口挂载后确认请求标识，超时看门狗会按拒绝唤醒工作线程。
        """
        timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        self._validate_timeout(timeout)
        with self._lock:
            if self._closed:
                return False
            if self._ticket is not None:
                raise ApprovalError("已有待审批的命令请求。")
            ticket = ApprovalTicket(
                request_id=uuid.uuid4().hex,
                command=request,
                timeout_seconds=timeout,
                deadline=time.monotonic() + timeout,
            )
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
            remaining = max(0.0, ticket.deadline - time.monotonic())
            if not self._event.wait(remaining):
                self._expire(ticket.request_id)
            with self._lock:
                return self._decision is True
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
        """确认审批窗口已挂载；过期或已失效的请求返回 False。"""
        with self._lock:
            ticket = self._ticket
            if (
                self._closed
                or ticket is None
                or ticket.request_id != request_id
                or self._decision is not None
            ):
                return False
            if time.monotonic() >= ticket.deadline:
                self._decision = False
                self._event.set()
                return False
            self._mount_confirmed = True
            return True

    def resolve(self, approved: bool, *, request_id: str | None = None) -> bool:
        """提交决定并唤醒工作线程；没有待审批请求或已有决定时返回 False。

        指定 request_id 时拒绝错号与过期决定；允许决定还必须先确认窗口已挂载。
        """
        with self._lock:
            ticket = self._ticket
            if ticket is None or self._decision is not None:
                return False
            if request_id is not None:
                if ticket.request_id != request_id:
                    return False
                if time.monotonic() >= ticket.deadline:
                    self._decision = False
                    self._event.set()
                    return False
                if approved and not self._mount_confirmed:
                    return False
            self._decision = approved
            self._event.set()
            return True

    def _expire(self, request_id: str) -> None:
        """看门狗入口：只拒绝指定请求，并唤醒等待中的工作线程。"""
        with self._lock:
            ticket = self._ticket
            if (
                ticket is not None
                and ticket.request_id == request_id
                and self._decision is None
            ):
                self._decision = False
                self._event.set()

    def close(self) -> None:
        """关闭桥接：等待中的请求按拒绝唤醒，之后的请求立即拒绝。"""
        with self._lock:
            self._closed = True
            if self._ticket is not None and self._decision is None:
                self._decision = False
                self._event.set()
