"""消息结构：上下文的最小载体。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str = ""


class ReasoningDelta(BaseModel):
    """思考增量：只用于显示，不进历史、不回喂模型。"""

    text: str


class ToolCallNamed(BaseModel):
    """工具调用首次拿到名字；此时 arguments 可能还没拼完。"""

    index: int
    name: str


StreamProgress = ReasoningDelta | ToolCallNamed


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
