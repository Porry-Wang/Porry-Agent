import json
import time

import httpx2
import pytest
from openai import APIError
from openai.types.chat import ChatCompletionChunk

from porry_agent import openai_provider
from porry_agent.messages import Message, ToolCall
from porry_agent.openai_provider import OpenAIProvider
from porry_agent.provider import ProviderCancelled, ProviderError
from porry_agent.stream_events import ReasoningDelta, ToolCallNamed
from porry_agent.tools import ToolResult, ToolSpec

TEXT_REPLY = {"choices": [{"message": {"role": "assistant", "content": "你好"}}]}
TOOL_REPLY = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "a.txt"}',
                        },
                    }
                ],
            }
        }
    ]
}


def make_provider(handler, **overrides) -> OpenAIProvider:
    kwargs = dict(
        model="deepseek-flash",
        base_url="https://api.deepseek.com/v1",
        api_key="sk-test",
        max_output_tokens=1024,
    )
    kwargs.update(overrides)
    return OpenAIProvider(transport=httpx2.MockTransport(handler), **kwargs)


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)


def test_text_reply_parsed():
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))
    reply = provider.complete([Message(role="user", content="hi")])
    assert reply.role == "assistant"
    assert reply.content == "你好"
    assert reply.tool_calls == []


def test_tool_calls_parsed():
    provider = make_provider(lambda request: httpx2.Response(200, json=TOOL_REPLY))
    reply = provider.complete([Message(role="user", content="读文件")])
    assert reply.content == ""
    assert len(reply.tool_calls) == 1
    call = reply.tool_calls[0]
    assert (call.id, call.name, call.arguments) == (
        "call_1",
        "read_file",
        '{"path": "a.txt"}',
    )


def test_request_shape():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["payload"] = json.loads(request.content)
        return httpx2.Response(200, json=TEXT_REPLY)

    spec = ToolSpec(
        name="read_file",
        description="读",
        parameters={},
        handler=lambda args: ToolResult(ok=True, content=""),
    )
    provider = make_provider(handler, tool_specs=[spec])
    messages = [
        Message(role="system", content="规则"),
        Message(role="user", content="改文件"),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="c1", name="read_file", arguments='{"path": "a.txt"}')
            ],
        ),
        Message(role="tool", content="hello", tool_call_id="c1"),
    ]
    provider.complete(messages)

    assert seen["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    payload = seen["payload"]
    assert payload["model"] == "deepseek-flash"
    assert payload["max_tokens"] == 1024
    assert payload["tools"] == [
        {
            "type": "function",
            "function": {"name": "read_file", "description": "读", "parameters": {}},
        }
    ]
    wire = payload["messages"]
    assert wire[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert wire[3] == {"role": "tool", "content": "hello", "tool_call_id": "c1"}


def test_retry_on_429_then_success(no_sleep):
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx2.Response(429, text="rate limited")
        return httpx2.Response(200, json=TEXT_REPLY)

    reply = make_provider(handler).complete([Message(role="user", content="hi")])
    assert reply.content == "你好"
    assert calls["n"] == 2


def test_network_error_retries(no_sleep):
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx2.ConnectError("connection refused")
        return httpx2.Response(200, json=TEXT_REPLY)

    reply = make_provider(handler).complete([Message(role="user", content="hi")])
    assert reply.content == "你好"
    assert calls["n"] == 2


def test_network_error_exhausted(no_sleep):
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(ProviderError, match="网络错误"):
        make_provider(handler).complete([Message(role="user", content="hi")])
    assert calls["n"] == openai_provider.MAX_RETRIES + 1


def test_permanent_error_no_retry():
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return httpx2.Response(401, text="invalid key")

    with pytest.raises(ProviderError, match="401"):
        make_provider(handler).complete([Message(role="user", content="hi")])
    assert calls["n"] == 1


def test_complete_api_error_translated(monkeypatch):
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))
    request = httpx2.Request("POST", "https://api.deepseek.com/v1/chat/completions")

    def fail(**kwargs):
        raise APIError("service unavailable", request, body=None)

    monkeypatch.setattr(provider._client.chat.completions, "create", fail)
    with pytest.raises(ProviderError, match="模型服务错误"):
        provider.complete([Message(role="user", content="hi")])


def test_retry_exhausted(no_sleep):
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return httpx2.Response(503, text="unavailable")

    with pytest.raises(ProviderError, match="重试"):
        make_provider(handler).complete([Message(role="user", content="hi")])
    assert calls["n"] == openai_provider.MAX_RETRIES + 1


def test_malformed_response():
    provider = make_provider(
        lambda request: httpx2.Response(200, json={"unexpected": True})
    )
    with pytest.raises(ProviderError, match="格式"):
        provider.complete([Message(role="user", content="hi")])


def test_follows_redirect():
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        if request.url.scheme == "http":
            return httpx2.Response(
                307,
                headers={"Location": "https://api.deepseek.com/v1/chat/completions"},
            )
        return httpx2.Response(200, json=TEXT_REPLY)

    provider = make_provider(handler, base_url="http://api.deepseek.com/v1")
    reply = provider.complete([Message(role="user", content="hi")])
    assert reply.content == "你好"
    assert calls["n"] == 2


def test_context_manager_closes_client():
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))
    with provider as p:
        assert p is provider
        p.complete([Message(role="user", content="hi")])
    assert provider._http_client.is_closed


def test_error_message_extracted_from_json():
    body = {"error": {"message": "Invalid API key provided"}}

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json=body)

    with pytest.raises(ProviderError, match="Invalid API key provided"):
        make_provider(handler).complete([Message(role="user", content="hi")])


def test_dict_arguments_normalized():
    body = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "a.txt"},
                            },
                        }
                    ],
                }
            }
        ]
    }
    provider = make_provider(lambda request: httpx2.Response(200, json=body))
    reply = provider.complete([Message(role="user", content="读文件")])
    assert reply.tool_calls[0].arguments == '{"path": "a.txt"}'


def test_length_finish_reason_raises():
    body = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"role": "assistant", "content": "半句话"},
            }
        ]
    }
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return httpx2.Response(200, json=body)

    with pytest.raises(ProviderError, match="截断"):
        make_provider(handler).complete([Message(role="user", content="hi")])
    assert calls["n"] == 1


def test_content_filter_finish_reason_raises_without_retry():
    body = {
        "choices": [
            {
                "finish_reason": "content_filter",
                "message": {"role": "assistant", "content": ""},
            }
        ]
    }
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return httpx2.Response(200, json=body)

    with pytest.raises(ProviderError, match="内容过滤"):
        make_provider(handler).complete([Message(role="user", content="hi")])
    assert calls["n"] == 1


def test_no_max_tokens_when_unset():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["payload"] = json.loads(request.content)
        return httpx2.Response(200, json=TEXT_REPLY)

    provider = make_provider(handler, max_output_tokens=None)
    provider.complete([Message(role="user", content="hi")])
    assert "max_tokens" not in seen["payload"]


def _sse_chunk(content=None, tool_calls=None, finish=None, reasoning=None):
    delta = {}
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def _sse_response(chunks):
    events = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    events.append("data: [DONE]\n\n")
    body = "".join(events).encode("utf-8")
    return httpx2.Response(200, content=iter([body]))


def test_stream_content_and_callback():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["payload"] = json.loads(request.content)
        return _sse_response(
            [
                _sse_chunk(content="你"),
                _sse_chunk(content="好", finish="stop"),
            ]
        )

    fragments = []
    reply = make_provider(handler).stream_complete(
        [Message(role="user", content="hi")], on_text_delta=fragments.append
    )
    assert seen["payload"]["stream"] is True
    assert fragments == ["你", "好"]
    assert reply.content == "你好"
    assert reply.tool_calls == []


def test_stream_tool_calls_silent():
    chunks = [
        _sse_chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "c1",
                    "function": {"name": "read_file", "arguments": '{"pa'},
                }
            ]
        ),
        _sse_chunk(
            tool_calls=[{"index": 0, "function": {"arguments": 'th": "a.txt"}'}}]
        ),
        _sse_chunk(finish="tool_calls"),
    ]
    fragments = []
    reply = make_provider(lambda request: _sse_response(chunks)).stream_complete(
        [Message(role="user", content="读")], on_text_delta=fragments.append
    )
    assert fragments == []
    assert reply.tool_calls[0].arguments == '{"path": "a.txt"}'


def test_stream_truncation_raises():
    provider = make_provider(
        lambda request: _sse_response([_sse_chunk(content="半句话", finish="length")])
    )
    with pytest.raises(ProviderError, match="截断"):
        provider.stream_complete(
            [Message(role="user", content="hi")], on_text_delta=lambda t: None
        )


def test_stream_content_filter_raises_without_retry():
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return _sse_response([_sse_chunk(content="半句话", finish="content_filter")])

    with pytest.raises(ProviderError, match="内容过滤"):
        make_provider(handler).stream_complete(
            [Message(role="user", content="hi")], on_text_delta=lambda t: None
        )
    assert calls["n"] == 1


def test_stream_break_after_text_no_retry():
    calls = {"n": 0}

    def broken_body():
        yield 'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'.encode("utf-8")
        raise httpx2.ReadError("peer closed connection")

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return httpx2.Response(200, content=broken_body())

    fragments = []
    with pytest.raises(ProviderError, match="中断"):
        make_provider(handler).stream_complete(
            [Message(role="user", content="hi")], on_text_delta=fragments.append
        )
    assert fragments == ["你"]
    assert calls["n"] == 1


def test_stream_create_api_error_translated(monkeypatch):
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))
    request = httpx2.Request("POST", "https://api.deepseek.com/v1/chat/completions")

    def fail(**kwargs):
        raise APIError("service unavailable", request, body=None)

    monkeypatch.setattr(provider._client.chat.completions, "create", fail)
    with pytest.raises(ProviderError, match="模型服务错误"):
        provider.stream_complete(
            [Message(role="user", content="hi")], on_text_delta=lambda text: None
        )


def test_stream_iteration_api_error_translated(monkeypatch):
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))
    request = httpx2.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    calls = {"n": 0}

    def broken_stream():
        yield ChatCompletionChunk(
            id="chunk-1",
            choices=[
                {
                    "index": 0,
                    "delta": {"content": "你"},
                    "finish_reason": None,
                }
            ],
            created=0,
            model="test-model",
            object="chat.completion.chunk",
        )
        raise APIError("service unavailable", request, body=None)

    def create(**kwargs):
        calls["n"] += 1
        return broken_stream()

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    fragments = []
    with pytest.raises(ProviderError, match="流式回复中断"):
        provider.stream_complete(
            [Message(role="user", content="hi")], on_text_delta=fragments.append
        )
    assert fragments == ["你"]
    assert calls["n"] == 1


def test_stream_connect_error_retries(no_sleep):
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx2.ConnectError("connection refused")
        return _sse_response([_sse_chunk(content="你好", finish="stop")])

    reply = make_provider(handler).stream_complete(
        [Message(role="user", content="hi")], on_text_delta=lambda t: None
    )
    assert reply.content == "你好"
    assert calls["n"] == 2


def test_stream_invalid_json_raises():
    provider = make_provider(
        lambda request: httpx2.Response(200, content=iter([b"data: {broken\n\n"]))
    )
    with pytest.raises(ProviderError, match="JSON"):
        provider.stream_complete(
            [Message(role="user", content="hi")], on_text_delta=lambda t: None
        )


def test_stream_without_finish_marker_completes():
    """真实中转形状：finish_reason 全程 null、[DONE] 收尾，应正常完成。"""
    provider = make_provider(
        lambda request: _sse_response([_sse_chunk(content="你好")])
    )
    reply = provider.stream_complete(
        [Message(role="user", content="hi")], on_text_delta=lambda t: None
    )
    assert reply.content == "你好"


def test_stream_empty_choices_skipped():
    usage_chunk = {
        "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    provider = make_provider(
        lambda request: _sse_response(
            [_sse_chunk(content="你好", finish="stop"), usage_chunk]
        )
    )
    reply = provider.stream_complete(
        [Message(role="user", content="hi")], on_text_delta=lambda t: None
    )
    assert reply.content == "你好"


def test_stream_permanent_error_no_retry():
    calls = {"n": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls["n"] += 1
        return httpx2.Response(401, json={"error": {"message": "bad key"}})

    with pytest.raises(ProviderError, match="401"):
        make_provider(handler).stream_complete(
            [Message(role="user", content="hi")], on_text_delta=lambda t: None
        )
    assert calls["n"] == 1


def test_stream_reasoning_forwarded_not_stored():
    """思考增量按序交给 on_progress，但不进正文、不进 on_text_delta。"""
    chunks = [
        _sse_chunk(reasoning="先想"),
        _sse_chunk(reasoning="清楚"),
        _sse_chunk(reasoning=""),
        _sse_chunk(content="结论"),
        _sse_chunk(finish="stop"),
    ]
    fragments, progress = [], []
    reply = make_provider(lambda request: _sse_response(chunks)).stream_complete(
        [Message(role="user", content="想")],
        on_text_delta=fragments.append,
        on_progress=progress.append,
    )
    assert progress == [ReasoningDelta(text="先想"), ReasoningDelta(text="清楚")]
    assert fragments == ["结论"]
    assert reply.content == "结论"


def test_stream_tool_name_emitted_once_before_args_complete():
    """名字首现即发事件；后续纯参数片不再发，参数仍静默拼完整。"""
    chunks = [
        _sse_chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "c1",
                    "function": {"name": "write_file", "arguments": '{"pa'},
                }
            ]
        ),
        _sse_chunk(
            tool_calls=[{"index": 0, "function": {"arguments": 'th": "a.txt"}'}}]
        ),
        _sse_chunk(
            tool_calls=[
                {
                    "index": 1,
                    "id": "c2",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ]
        ),
        _sse_chunk(finish="tool_calls"),
    ]
    fragments, progress = [], []
    reply = make_provider(lambda request: _sse_response(chunks)).stream_complete(
        [Message(role="user", content="写")],
        on_text_delta=fragments.append,
        on_progress=progress.append,
    )
    assert progress == [
        ToolCallNamed(index=0, name="write_file"),
        ToolCallNamed(index=1, name="read_file"),
    ]
    assert fragments == []
    assert reply.tool_calls[0].arguments == '{"path": "a.txt"}'


def test_stream_progress_optional_keeps_old_behavior():
    """不传 on_progress 时，思考被忽略、工具照旧拼装，回复与回调不变。"""
    chunks = [
        _sse_chunk(reasoning="想"),
        _sse_chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "c1",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ]
        ),
        _sse_chunk(content="好"),
        _sse_chunk(finish="tool_calls"),
    ]
    fragments = []
    reply = make_provider(lambda request: _sse_response(chunks)).stream_complete(
        [Message(role="user", content="读")], on_text_delta=fragments.append
    )
    assert fragments == ["好"]
    assert reply.content == "好"
    assert reply.tool_calls == [ToolCall(id="c1", name="read_file", arguments="{}")]


def _completion_chunk(content: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chunk-1",
        choices=[
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }
        ],
        created=0,
        model="test-model",
        object="chat.completion.chunk",
    )


def test_stream_cancelled_before_request_does_not_create_stream(monkeypatch):
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))

    def create(**kwargs):
        raise AssertionError("取消后不应创建流")

    monkeypatch.setattr(provider._client.chat.completions, "create", create)

    with pytest.raises(ProviderCancelled) as exc_info:
        provider.stream_complete(
            [Message(role="user", content="hi")],
            on_text_delta=lambda text: None,
            should_stop=lambda: True,
        )

    assert exc_info.value.partial_content == ""


def test_stream_cancellation_closes_once_and_keeps_partial_content(monkeypatch):
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))
    calls = {"create": 0}
    stopped = {"value": False}

    class CancellableStream:
        def __init__(self):
            self.close_count = 0

        def __iter__(self):
            yield _completion_chunk("你")
            yield _completion_chunk("好")

        def close(self):
            self.close_count += 1

    stream = CancellableStream()

    def create(**kwargs):
        calls["create"] += 1
        return stream

    def on_text(text):
        if text == "你":
            stopped["value"] = True

    def record_text(text):
        fragments.append(text)
        on_text(text)

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    fragments = []

    with pytest.raises(ProviderCancelled) as exc_info:
        provider.stream_complete(
            [Message(role="user", content="hi")],
            on_text_delta=record_text,
            should_stop=lambda: stopped["value"],
        )

    assert fragments == ["你"]
    assert exc_info.value.partial_content == "你"
    assert stream.close_count == 1
    assert calls["create"] == 1


def test_stream_terminal_failure_closes_once_without_retry(monkeypatch):
    provider = make_provider(lambda request: httpx2.Response(200, json=TEXT_REPLY))
    request = httpx2.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    calls = {"create": 0}

    class BrokenStream:
        def __init__(self):
            self.close_count = 0

        def __iter__(self):
            yield _completion_chunk("你")
            raise APIError("service unavailable", request, body=None)

        def close(self):
            self.close_count += 1

    stream = BrokenStream()

    def create(**kwargs):
        calls["create"] += 1
        return stream

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    fragments = []

    with pytest.raises(ProviderError, match="流式回复中断"):
        provider.stream_complete(
            [Message(role="user", content="hi")],
            on_text_delta=fragments.append,
        )

    assert fragments == ["你"]
    assert stream.close_count == 1
    assert calls["create"] == 1
