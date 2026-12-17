"""Provider 协议、取消信号与离线 mock 实现。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from porry_agent.cancellation import StopSignal
from porry_agent.messages import Message
from porry_agent.stream_events import StreamProgress

TextDeltaCallback = Callable[[str], None]
StreamProgressCallback = Callable[[StreamProgress], None]


class ProviderError(Exception):
    """模型请求或连接配置错误。"""


class ProviderCancelled(Exception):
    """模型流被用户取消；partial_content 是取消前已经收到的正文。"""

    def __init__(self, partial_content: str = "") -> None:
        super().__init__("模型请求已取消。")
        self.partial_content = partial_content


class Provider(Protocol):
    def complete(self, messages: list[Message]) -> Message: ...

    def stream_complete(
        self,
        messages: list[Message],
        *,
        on_text_delta: TextDeltaCallback,
        on_progress: StreamProgressCallback | None = None,
        should_stop: StopSignal | None = None,
    ) -> Message: ...

    def close(self) -> None: ...


class MockProvider:
    """离线确定性回复：回声最近一条用户消息。"""

    def complete(self, messages: list[Message]) -> Message:
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        return Message(role="assistant", content=f"mock: {last_user}")

    def stream_complete(
        self,
        messages: list[Message],
        *,
        on_text_delta: TextDeltaCallback,
        on_progress: StreamProgressCallback | None = None,
        should_stop: StopSignal | None = None,
    ) -> Message:
        """退化流式：整段一次当一个碎片吐出；没有思考与工具信号可发。"""
        if should_stop is not None and should_stop():
            raise ProviderCancelled()
        reply = self.complete(messages)
        if should_stop is not None and should_stop():
            raise ProviderCancelled(reply.content)
        on_text_delta(reply.content)
        return reply

    def close(self) -> None:
        """不持有资源，关闭为空操作。"""
