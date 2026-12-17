"""OpenAI 兼容适配器：openai SDK 承担协议与重试，错误翻译为 ProviderError。"""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx2
from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall
from porry_agent.cancellation import StopSignal
from porry_agent.messages import Message, ToolCall
from porry_agent.provider import (
    ProviderCancelled,
    ProviderError,
    StreamProgressCallback,
    TextDeltaCallback,
)
from porry_agent.stream_events import ReasoningDelta, ToolCallNamed
from porry_agent.tools import ToolSpec

REQUEST_TIMEOUT_SECONDS = 60.0
MAX_RETRIES = 2

_TRUNCATED_MESSAGE = (
    "回复被截断（finish_reason=length）：输出达到 max_tokens 上限，"
    "可让模型分步输出或缩小单次任务。"
)
_FILTERED_MESSAGE = (
    "回复被内容过滤拦截（finish_reason=content_filter），未返回可用结果。"
)


def _check_finish_reason(reason: str | None) -> None:
    if reason == "length":
        raise ProviderError(_TRUNCATED_MESSAGE)
    if reason == "content_filter":
        raise ProviderError(_FILTERED_MESSAGE)


def _tool_to_wire(spec: ToolSpec) -> dict:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def _to_wire(m: Message) -> dict:
    if m.role == "tool":
        return {"role": "tool", "content": m.content, "tool_call_id": m.tool_call_id}
    wire: dict = {"role": m.role, "content": m.content}
    if m.tool_calls:
        wire["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.name, "arguments": c.arguments},
            }
            for c in m.tool_calls
        ]
    return wire


def _error_detail(response: httpx2.Response) -> str:
    try:
        message = response.json()["error"]["message"]
        if isinstance(message, str) and message:
            return message[:200]
    except (KeyError, TypeError, ValueError):
        pass
    return response.text[:200]


def _status_message(exc: APIStatusError) -> str:
    status = exc.response.status_code
    detail = _error_detail(exc.response)
    if status == 429 or status >= 500:
        return f"重试 {MAX_RETRIES} 次后仍失败，最后错误：HTTP {status}：{detail}"
    return f"请求失败 HTTP {status}：{detail}"


def _normalized_arguments(arguments: object) -> str:
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False)
    return arguments if isinstance(arguments, str) else ""


@dataclass
class _ToolCallBuffer:
    """按 index 归并一条工具调用的流式片段；约定 function.name 首次到达即完整。"""

    id: str = ""
    name: str = ""
    arguments: str = ""

    def merge(self, tc: ChoiceDeltaToolCall) -> ToolCallNamed | None:
        if tc.id:
            self.id = tc.id
        function = tc.function
        if function is None:
            return None

        named: ToolCallNamed | None = None
        if function.name:
            first_name = not self.name
            self.name = function.name
            if first_name:
                named = ToolCallNamed(index=tc.index, name=function.name)

        chunk_arguments = _normalized_arguments(function.arguments)
        if chunk_arguments:
            self.arguments += chunk_arguments
        return named


def _parse_reply(completion: ChatCompletion) -> Message:
    if not completion.choices:
        raise ProviderError("响应不是预期的 OpenAI 兼容格式：缺少 choices。")
    choice = completion.choices[0]
    _check_finish_reason(choice.finish_reason)
    message = choice.message
    tool_calls = [
        ToolCall(
            id=tc.id,
            name=tc.function.name,
            arguments=_normalized_arguments(tc.function.arguments),
        )
        for tc in message.tool_calls or []
    ]
    return Message(
        role="assistant", content=message.content or "", tool_calls=tool_calls
    )


class OpenAIProvider:
    """对接任意 OpenAI 兼容端点；换厂商只换 base_url 和模型名。"""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        max_output_tokens: int | None = None,
        tool_specs: list[ToolSpec] | None = None,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._tools = [_tool_to_wire(s) for s in tool_specs or []]
        self._http_client = httpx2.Client(
            timeout=REQUEST_TIMEOUT_SECONDS,
            transport=transport,
            follow_redirects=True,
        )
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=MAX_RETRIES,
            timeout=REQUEST_TIMEOUT_SECONDS,
            http_client=self._http_client,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAIProvider:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _request_kwargs(self, messages: list[Message]) -> dict:
        kwargs: dict = {
            "model": self._model,
            "messages": [_to_wire(m) for m in messages],
        }
        if self._max_output_tokens is not None:
            kwargs["max_tokens"] = self._max_output_tokens
        if self._tools:
            kwargs["tools"] = self._tools
        return kwargs

    def complete(self, messages: list[Message]) -> Message:
        """发一轮请求拿下一条回复；瞬时错误由 SDK 退避重试，永久错误与截断抛 ProviderError。"""
        try:
            completion = self._client.chat.completions.create(
                **self._request_kwargs(messages)
            )
        except APIStatusError as exc:
            raise ProviderError(_status_message(exc)) from None
        except APIConnectionError as exc:
            raise ProviderError(
                f"网络错误（已重试 {MAX_RETRIES} 次）：{exc.__cause__ or exc}"
            ) from None
        except APIError as exc:
            raise ProviderError(f"模型服务错误：{exc}") from None
        return _parse_reply(completion)

    def stream_complete(
        self,
        messages: list[Message],
        *,
        on_text_delta: TextDeltaCallback,
        on_progress: StreamProgressCallback | None = None,
        should_stop: StopSignal | None = None,
    ) -> Message:
        """流式拿一条回复：content 碎片实时交给 on_text_delta，拼完返回完整 Message。

        on_progress 只承载显示信号（思考增量、工具名首现），不参与拼装与历史。
        建立期错误由 SDK 重试；迭代期错误一律抛 ProviderError，不重试；用户取消抛 ProviderCancelled。
        """
        if should_stop is not None and should_stop():
            raise ProviderCancelled()
        kwargs = self._request_kwargs(messages)
        kwargs["stream"] = True
        try:
            stream = self._client.chat.completions.create(**kwargs)
        except APIStatusError as exc:
            raise ProviderError(_status_message(exc)) from None
        except APIConnectionError as exc:
            raise ProviderError(
                f"网络错误（已重试 {MAX_RETRIES} 次）：{exc.__cause__ or exc}"
            ) from None
        except APIError as exc:
            raise ProviderError(f"模型服务错误：{exc}") from None

        content_parts: list[str] = []
        calls: dict[int, _ToolCallBuffer] = {}
        finish_reason: str | None = None
        try:
            for chunk in stream:
                if should_stop is not None and should_stop():
                    raise ProviderCancelled("".join(content_parts))
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta
                if delta is None:
                    continue
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning and on_progress is not None:
                    on_progress(ReasoningDelta(text=reasoning))
                if delta.content:
                    content_parts.append(delta.content)
                    on_text_delta(delta.content)
                for tc in delta.tool_calls or []:
                    buffer = calls.setdefault(tc.index, _ToolCallBuffer())
                    named = buffer.merge(tc)
                    if named is not None and on_progress is not None:
                        on_progress(named)
        except APIConnectionError as exc:
            raise ProviderError(
                f"流式回复中断：{exc.__cause__ or exc}。"
                f"已输出内容无法续传，请重发本轮。"
            ) from None
        except APIError as exc:
            raise ProviderError(
                f"流式回复中断：{exc}。已输出内容无法续传，请重发本轮。"
            ) from None
        except json.JSONDecodeError:
            raise ProviderError("流式数据不是合法 JSON，无法解析。") from None
        finally:
            stream.close()

        if should_stop is not None and should_stop():
            raise ProviderCancelled("".join(content_parts))
        _check_finish_reason(finish_reason)
        tool_calls = [
            ToolCall(id=buffer.id, name=buffer.name, arguments=buffer.arguments)
            for _, buffer in sorted(calls.items())
        ]
        return Message(
            role="assistant", content="".join(content_parts), tool_calls=tool_calls
        )
