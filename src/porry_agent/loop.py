"""主循环：消息进 → 模型回 → 无工具调用即止，max_turns 兜底。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from porry_agent.cancellation import StopSignal
from porry_agent.messages import Message, ToolCall
from porry_agent.provider import (
    Provider,
    ProviderCancelled,
    StreamProgressCallback,
    TextDeltaCallback,
)

CANCELLED_TOOL_RESULT = "[未执行 cancelled] 收到停止请求，该工具调用未执行。"
ToolExecutor = Callable[[ToolCall], str]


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


def _append_cancelled_tool_results(
    messages: list[Message],
    calls: list[ToolCall],
) -> None:
    messages.extend(
        Message(
            role="tool",
            content=CANCELLED_TOOL_RESULT,
            tool_call_id=call.id,
        )
        for call in calls
    )


def _cancelled_result(messages: list[Message], turns: int) -> LoopResult:
    return LoopResult(messages=messages, turns=turns, stop_reason="cancelled")


def run_loop(
    provider: Provider,
    user_input: str,
    *,
    max_turns: int,
    system_prompt: str | None = None,
    tool_executor: ToolExecutor | None = None,
    history: list[Message] | None = None,
    on_text_delta: TextDeltaCallback | None = None,
    on_progress: StreamProgressCallback | None = None,
    should_stop: StopSignal | None = None,
) -> LoopResult:
    """跑 think→act→observe 循环，模型不再请求工具即完成，max_turns 兜底。

    on_text_delta 非空走 stream_complete，文本碎片实时回调；否则走 complete。
    on_progress 需要与 on_text_delta 一起使用，原样转给 stream_complete，只承载显示信号，
    不影响历史与停止判定。两条路径产出的历史结构一致。
    history 非空时作为完整前缀原样使用，此时忽略 system_prompt。
    should_stop 在非流式路径只能在模型请求前后和工具调用前后检查，无法中断正在等待的
    complete 请求；流式路径还会在读取过程中检查。返回 True 时未执行的工具调用各补一条
    CANCELLED_TOOL_RESULT，保持调用与结果成对，stop_reason 为 cancelled；模型已给出最终
    回答时仍算 completed。
    """
    if max_turns < 1:
        raise LoopError("max_turns 必须大于 0。")
    if on_progress is not None and on_text_delta is None:
        raise LoopError("on_progress 需要与 on_text_delta 一起使用。")
    if history:
        messages: list[Message] = list(history)
    else:
        messages = []
        if system_prompt:
            messages.append(Message(role="system", content=system_prompt))
    messages.append(Message(role="user", content=user_input))
    for turn in range(1, max_turns + 1):
        if should_stop is not None and should_stop():
            return _cancelled_result(messages, turn - 1)
        if on_text_delta is not None:
            try:
                reply = provider.stream_complete(
                    messages,
                    on_text_delta=on_text_delta,
                    on_progress=on_progress,
                    should_stop=should_stop,
                )
            except ProviderCancelled as exc:
                if exc.partial_content:
                    messages.append(
                        Message(role="assistant", content=exc.partial_content)
                    )
                return _cancelled_result(messages, turn)
        else:
            reply = provider.complete(messages)
        _validate_tool_calls(reply.tool_calls)
        messages.append(reply)
        if not reply.tool_calls:
            return LoopResult(messages=messages, turns=turn, stop_reason="completed")
        if tool_executor is None:
            raise LoopError("模型请求了工具调用，但没有接入工具执行器。")
        for index, call in enumerate(reply.tool_calls):
            if should_stop is not None and should_stop():
                _append_cancelled_tool_results(messages, reply.tool_calls[index:])
                return _cancelled_result(messages, turn)
            messages.append(
                Message(
                    role="tool",
                    content=tool_executor(call),
                    tool_call_id=call.id,
                )
            )
            if should_stop is not None and should_stop():
                _append_cancelled_tool_results(messages, reply.tool_calls[index + 1 :])
                return _cancelled_result(messages, turn)
    return LoopResult(messages=messages, turns=max_turns, stop_reason="max_turns")
