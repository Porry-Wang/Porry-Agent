"""线程审批桥接：工作线程挂出命令请求后阻塞，界面线程提交决定。"""

from __future__ import annotations

import threading
from collections.abc import Callable

from porry_agent.command_runner import CommandRequest


class ApprovalError(Exception):
    """审批桥接被误用：已有待审批请求，或请求无法交给界面。"""


class ApprovalBridge:
    def __init__(
        self, on_request: Callable[[CommandRequest], None] | None = None
    ) -> None:
        """on_request 在工作线程里被调用，用来通知界面弹出审批窗口。"""
        self._on_request = on_request
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending: CommandRequest | None = None
        self._decision: bool | None = None
        self._closed = False

    def request(self, request: CommandRequest) -> bool:
        """挂出请求并阻塞到界面给出决定；桥接已关闭时立即拒绝。

        同一时间只允许一个待审批请求，第二个请求抛 ApprovalError。
        on_request 抛异常时不再等待，直接抛 ApprovalError。
        """
        with self._lock:
            if self._closed:
                return False
            if self._pending is not None:
                raise ApprovalError("已有待审批的命令请求。")
            self._pending = request
            self._decision = None
            self._event.clear()
        try:
            if self._on_request is not None:
                try:
                    self._on_request(request)
                except Exception as exc:
                    raise ApprovalError(f"无法把审批请求交给界面：{exc}") from exc
            self._event.wait()
        finally:
            with self._lock:
                approved = self._decision is True
                self._pending = None
                self._decision = None
                self._event.clear()
        return approved

    def resolve(self, approved: bool) -> bool:
        """提交决定并唤醒工作线程；没有待审批请求或已有决定时返回 False。"""
        with self._lock:
            if self._pending is None or self._decision is not None:
                return False
            self._decision = approved
            self._event.set()
            return True

    def close(self) -> None:
        """关闭桥接：等待中的请求按拒绝唤醒，之后的请求立即拒绝。"""
        with self._lock:
            self._closed = True
            if self._pending is not None and self._decision is None:
                self._decision = False
                self._event.set()
