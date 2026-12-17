"""Provider 流式显示事件：只用于实时展示，不进入对话历史。"""

from __future__ import annotations

from pydantic import BaseModel


class ReasoningDelta(BaseModel):
    """思考增量：只用于显示，不进历史、不回喂模型。"""

    text: str


class ToolCallNamed(BaseModel):
    """工具调用首次拿到名字；此时 arguments 可能还没拼完。"""

    index: int
    name: str


StreamProgress = ReasoningDelta | ToolCallNamed
