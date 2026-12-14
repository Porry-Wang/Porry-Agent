"""主循环：消息进 → 模型回 → 无工具调用即止，max_turns 兜底。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from porry_agent.messages import Message, StreamProgress, ToolCall
from porry_agent.provider import Provider, ProviderCancelled

CANCELLED_TOOL_RESULT = "[未执行 cancelled] 收到停止请求，该工具调用未执行。"


class LoopError(Exception):
    """主循环错误。"""


class LoopResult(BaseModel):
    messages: list[Message]
    turns: int
    stop_reason: Literal["completed", "max_turns", "cancelled"]


def _validate_tool_calls(calls: list[ToolCall]) -> None:
    seen_ids: set[str] = set()
    for index, call in enumerate(calls, start=1):
        if not call.id.strip():
            raise LoopError(f"第 {index} 个工具调用的 id 不能为空。")
        if not call.name.strip():
            raise LoopError(f"第 {index} 个工具调用的名称不能为空。")
        if call.id in seen_ids:
            raise LoopError(f"工具调用 id 重复：{call.id}。")
        seen_ids.add(call.id)


def run_loop(
    provider: Provider,
    user_input: str,
    *,
    max_turns: int,
    system: str | None = None,
    execute_tool: Callable[[ToolCall], str] | None = None,
    history: list[Message] | None = None,
    on_text: Callable[[str], None] | None = None,
    on_progress: Callable[[StreamProgress], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> LoopResult:
    """跑 think→act→observe 循环，模型不再请求工具即完成，max_turns 兜底。

    on_text 非空走流式，文本碎片实时回调；否则走 complete。
    on_progress 原样转给 stream_complete，只承载显示信号，不影响历史与停止判定。
    两条路径产出的历史结构一致。
    should_stop 非空时在每次模型请求前、流式读取过程中和每个工具调用前后询问，
    返回 True 即停止：未执行的工具调用各补一条 CANCELLED_TOOL_RESULT，保持调用与结果成对，
    stop_reason 为 cancelled；模型已给出最终回答时仍算 completed。
    """
    if max_turns < 1:
        raise LoopError("max_turns 必须大于 0。")
    if history:
        messages: list[Message] = list(history)
    else:
        messages = []
        if system:
            messages.append(Message(role="system", content=system))
    messages.append(Message(role="user", content=user_input))
    for turn in range(1, max_turns + 1):
        if should_stop is not None and should_stop():
            return LoopResult(
                messages=messages, turns=turn - 1, stop_reason="cancelled"
            )
        if on_text is not None:
            try:
                if should_stop is None:
                    reply = provider.stream_complete(
                        messages, on_text=on_text, on_progress=on_progress
                    )
                else:
                    reply = provider.stream_complete(
                        messages,
                        on_text=on_text,
                        on_progress=on_progress,
                        should_stop=should_stop,
                    )
            except ProviderCancelled as exc:
                if exc.partial_content:
                    messages.append(
                        Message(role="assistant", content=exc.partial_content)
                    )
                return LoopResult(
                    messages=messages, turns=turn, stop_reason="cancelled"
                )
        else:
            reply = provider.complete(messages)
        _validate_tool_calls(reply.tool_calls)
        messages.append(reply)
        if not reply.tool_calls:
            return LoopResult(messages=messages, turns=turn, stop_reason="completed")
        if execute_tool is None:
            raise LoopError("模型请求了工具调用，但没有接入工具执行器。")
        for index, call in enumerate(reply.tool_calls):
            if should_stop is not None and should_stop():
                messages.extend(
                    Message(
                        role="tool",
                        content=CANCELLED_TOOL_RESULT,
                        tool_call_id=pending.id,
                    )
                    for pending in reply.tool_calls[index:]
                )
                return LoopResult(
                    messages=messages, turns=turn, stop_reason="cancelled"
                )
            messages.append(
                Message(
                    role="tool",
                    content=execute_tool(call),
                    tool_call_id=call.id,
                )
            )
            if should_stop is not None and should_stop():
                messages.extend(
                    Message(
                        role="tool",
                        content=CANCELLED_TOOL_RESULT,
                        tool_call_id=pending.id,
                    )
                    for pending in reply.tool_calls[index + 1 :]
                )
                return LoopResult(
                    messages=messages, turns=turn, stop_reason="cancelled"
                )
    return LoopResult(messages=messages, turns=max_turns, stop_reason="max_turns")
