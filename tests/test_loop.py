import json

import pytest

from porry_agent.messages import Message, ToolCall
from porry_agent.stream_events import ReasoningDelta, ToolCallNamed
from porry_agent.provider import MockProvider, ProviderCancelled
from porry_agent.loop import CANCELLED_TOOL_RESULT, LoopError, run_loop
from porry_agent.tools import build_default_tools, make_executor, render_system_prompt


class LoopingProvider:
    """永远请求工具调用，用来逼循环撞上限。"""

    def complete(self, messages: list[Message]) -> Message:
        return Message(
            role="assistant",
            tool_calls=[ToolCall(id="c1", name="noop")],
        )


class ScriptedProvider:
    """按剧本走三步：读文件 → 改文件 → 汇报完成。"""

    def __init__(self) -> None:
        self.step = 0

    def complete(self, messages: list[Message]) -> Message:
        self.step += 1
        if self.step == 1:
            return Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="read_file",
                        arguments=json.dumps({"path": "a.txt"}),
                    )
                ],
            )
        if self.step == 2:
            return Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="edit_file",
                        arguments=json.dumps(
                            {
                                "path": "a.txt",
                                "old_string": "world",
                                "new_string": "there",
                            }
                        ),
                    )
                ],
            )
        return Message(role="assistant", content="done")


def test_single_turn_completes():
    result = run_loop(MockProvider(), "hello", max_turns=5)
    assert result.stop_reason == "completed"
    assert result.turns == 1
    assert result.messages[-1].content == "mock: hello"


def test_max_turns_stops_and_pairs_results():
    result = run_loop(
        LoopingProvider(),
        "go",
        max_turns=3,
        tool_executor=lambda call: f"done:{call.name}",
    )
    assert result.stop_reason == "max_turns"
    assert result.turns == 3
    assert len(result.messages) == 7  # 1 user + 3 assistant + 3 tool
    tool_msg = result.messages[2]
    assert tool_msg.role == "tool"
    assert tool_msg.tool_call_id == "c1"
    assert tool_msg.content == "done:noop"


def test_tool_calls_without_executor_raises():
    with pytest.raises(LoopError, match="工具执行器"):
        run_loop(LoopingProvider(), "go", max_turns=3)


@pytest.mark.parametrize(
    ("calls", "message"),
    [
        ([ToolCall(id="", name="noop")], "id 不能为空"),
        ([ToolCall(id="c1", name=" ")], "名称不能为空"),
        (
            [ToolCall(id="c1", name="noop"), ToolCall(id="c1", name="noop")],
            "id 重复",
        ),
    ],
)
def test_invalid_tool_call_batch_rejected_before_execution(calls, message):
    class InvalidProvider:
        def complete(self, messages: list[Message]) -> Message:
            return Message(role="assistant", tool_calls=calls)

    executed: list[ToolCall] = []

    with pytest.raises(LoopError, match=message):
        run_loop(
            InvalidProvider(),
            "go",
            max_turns=3,
            tool_executor=lambda call: executed.append(call) or "done",
        )

    assert executed == []


def test_stream_invalid_tool_call_batch_rejected_before_execution():
    class InvalidStreamingProvider:
        def stream_complete(
            self, messages, *, on_text_delta, on_progress=None, should_stop=None
        ):
            return Message(
                role="assistant",
                tool_calls=[ToolCall(id="", name="noop")],
            )

        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

    executed: list[ToolCall] = []

    with pytest.raises(LoopError, match="id 不能为空"):
        run_loop(
            InvalidStreamingProvider(),
            "go",
            max_turns=3,
            tool_executor=lambda call: executed.append(call) or "done",
            on_text_delta=lambda text: None,
        )

    assert executed == []


def test_same_tool_can_be_called_twice_with_distinct_ids():
    class BatchProvider:
        def __init__(self) -> None:
            self.step = 0

        def complete(self, messages: list[Message]) -> Message:
            self.step += 1
            if self.step > 1:
                return Message(role="assistant", content="done")
            return Message(
                role="assistant",
                tool_calls=[
                    ToolCall(id="c1", name="noop"),
                    ToolCall(id="c2", name="noop"),
                ],
            )

    result = run_loop(
        BatchProvider(),
        "go",
        max_turns=3,
        tool_executor=lambda call: f"done:{call.id}",
    )

    tool_messages = [message for message in result.messages if message.role == "tool"]
    assert [message.tool_call_id for message in tool_messages] == ["c1", "c2"]
    assert [message.content for message in tool_messages] == ["done:c1", "done:c2"]


def test_invalid_max_turns_raises():
    with pytest.raises(LoopError):
        run_loop(MockProvider(), "x", max_turns=0)


def test_end_to_end_file_edit(tmp_path):
    (tmp_path / "a.txt").write_text("hello\nworld\n", encoding="utf-8")
    tools = build_default_tools(tmp_path)

    result = run_loop(
        ScriptedProvider(),
        "把 world 改成 there",
        max_turns=5,
        system_prompt=render_system_prompt(tools),
        tool_executor=make_executor(tools),
    )

    assert result.stop_reason == "completed"
    assert result.turns == 3
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hello\nthere\n"
    assert result.messages[0].role == "system"
    tool_msgs = [m for m in result.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
    assert "hello" in tool_msgs[0].content
    assert "已编辑" in tool_msgs[1].content


def test_history_continues_across_calls():
    first = run_loop(MockProvider(), "第一问", max_turns=5, system_prompt="s")
    second = run_loop(
        MockProvider(), "第二问", max_turns=5, system_prompt="s", history=first.messages
    )
    contents = [m.content for m in second.messages]
    assert "第一问" in contents and "mock: 第一问" in contents
    assert second.messages[-1].content == "mock: 第二问"
    assert sum(m.role == "system" for m in second.messages) == 1


def test_history_ignores_system_param():
    first = run_loop(MockProvider(), "一", max_turns=5, system_prompt="原系统")
    second = run_loop(
        MockProvider(),
        "二",
        max_turns=5,
        system_prompt="新系统",
        history=first.messages,
    )
    assert second.messages[0].content == "原系统"
    assert "新系统" not in [m.content for m in second.messages]


def test_history_not_mutated():
    first = run_loop(MockProvider(), "一", max_turns=5)
    snapshot = list(first.messages)
    run_loop(MockProvider(), "二", max_turns=5, history=first.messages)
    assert first.messages == snapshot


class StreamingProvider:
    """流式剧本：把「你好」拆两片回调；complete 置毒，走了就炸。"""

    def stream_complete(
        self, messages, *, on_text_delta, on_progress=None, should_stop=None
    ):
        on_text_delta("你")
        on_text_delta("好")
        return Message(role="assistant", content="你好")

    def complete(self, messages):
        raise AssertionError("不应走非流式路径")


class DualProvider:
    """两条路径都在：complete 正常，stream_complete 置毒。"""

    def complete(self, messages):
        return Message(role="assistant", content="走 complete")

    def stream_complete(
        self, messages, *, on_text_delta, on_progress=None, should_stop=None
    ):
        raise AssertionError("不应走流式路径")


def test_on_text_delta_uses_stream():
    fragments = []
    result = run_loop(
        StreamingProvider(), "hi", max_turns=5, on_text_delta=fragments.append
    )
    assert fragments == ["你", "好"]
    assert result.stop_reason == "completed"
    assert result.messages[-1].content == "你好"


def test_mock_streams_single_fragment():
    fragments = []
    result = run_loop(MockProvider(), "hi", max_turns=5, on_text_delta=fragments.append)
    assert fragments == ["mock: hi"]
    assert result.messages[-1].content == "mock: hi"


def test_no_on_text_delta_uses_complete():
    result = run_loop(DualProvider(), "hi", max_turns=5)
    assert result.messages[-1].content == "走 complete"


class TwoToolProvider:
    """第一轮请求两个工具调用，之后不再被调用。"""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[Message]) -> Message:
        self.calls += 1
        return Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="c1", name="noop"),
                ToolCall(id="c2", name="noop"),
            ],
        )


def test_stop_before_first_request_skips_model_call():
    class ExplodingProvider:
        def complete(self, messages):
            raise AssertionError("不应请求模型")

        def stream_complete(
            self, messages, *, on_text_delta, on_progress=None, should_stop=None
        ):
            raise AssertionError("不应请求模型")

    result = run_loop(ExplodingProvider(), "go", max_turns=3, should_stop=lambda: True)

    assert result.stop_reason == "cancelled"
    assert result.turns == 0
    assert [message.role for message in result.messages] == ["user"]


def test_stop_before_first_tool_call_skips_all_tools():
    stop = {"value": False}

    class FlaggingProvider(TwoToolProvider):
        def complete(self, messages):
            stop["value"] = True
            return super().complete(messages)

    executed: list[str] = []
    result = run_loop(
        FlaggingProvider(),
        "go",
        max_turns=3,
        tool_executor=lambda call: executed.append(call.id) or "done",
        should_stop=lambda: stop["value"],
    )

    assert result.stop_reason == "cancelled"
    assert result.turns == 1
    assert executed == []
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["c1", "c2"]
    assert [m.content for m in tool_messages] == [CANCELLED_TOOL_RESULT] * 2


def test_stop_before_second_tool_call_fills_remaining_results():
    stop = {"value": False}
    executed: list[str] = []

    def execute(call: ToolCall) -> str:
        executed.append(call.id)
        stop["value"] = True
        return f"done:{call.id}"

    provider = TwoToolProvider()
    result = run_loop(
        provider,
        "go",
        max_turns=3,
        tool_executor=execute,
        should_stop=lambda: stop["value"],
    )

    assert result.stop_reason == "cancelled"
    assert result.turns == 1
    assert provider.calls == 1
    assert executed == ["c1"]
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert [m.tool_call_id for m in tool_messages] == ["c1", "c2"]
    assert tool_messages[0].content == "done:c1"
    assert tool_messages[1].content == CANCELLED_TOOL_RESULT


def test_stop_before_next_request_ends_after_finished_turn():
    stop = {"value": False}

    def execute(call: ToolCall) -> str:
        stop["value"] = True
        return "done"

    provider = TwoToolProvider()
    result = run_loop(
        provider,
        "go",
        max_turns=5,
        tool_executor=execute,
        should_stop=lambda: stop["value"],
    )

    assert provider.calls == 1
    assert result.stop_reason == "cancelled"
    assert result.turns == 1
    assert result.messages[-1].role == "tool"


def test_stop_during_final_answer_still_completes():
    stop = {"value": False}

    class FinalProvider:
        def complete(self, messages):
            stop["value"] = True
            return Message(role="assistant", content="done")

    result = run_loop(
        FinalProvider(), "go", max_turns=3, should_stop=lambda: stop["value"]
    )

    assert result.stop_reason == "completed"
    assert result.turns == 1
    assert result.messages[-1].content == "done"


def test_should_stop_false_runs_to_completion():
    result = run_loop(
        ScriptedProvider(),
        "把 world 改成 there",
        max_turns=5,
        tool_executor=lambda call: "done",
        should_stop=lambda: False,
    )

    assert result.stop_reason == "completed"
    assert result.turns == 3


def test_cancelled_history_continues_next_turn():
    stop = {"value": False}

    def execute(call: ToolCall) -> str:
        stop["value"] = True
        return f"done:{call.id}"

    cancelled = run_loop(
        TwoToolProvider(),
        "go",
        max_turns=3,
        tool_executor=execute,
        should_stop=lambda: stop["value"],
    )
    second = run_loop(MockProvider(), "下一问", max_turns=3, history=cancelled.messages)

    assert cancelled.stop_reason == "cancelled"
    assert second.stop_reason == "completed"
    assert second.messages[-1].content == "mock: 下一问"


def test_on_progress_requires_on_text_delta():
    with pytest.raises(LoopError, match="on_text_delta"):
        run_loop(
            MockProvider(),
            "hi",
            max_turns=3,
            on_progress=lambda event: None,
        )


def test_stream_always_receives_should_stop_argument():
    seen = {}

    class RecordingProvider:
        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self,
            messages,
            *,
            on_text_delta,
            on_progress=None,
            should_stop="missing",
        ):
            seen["should_stop"] = should_stop
            on_text_delta("好")
            return Message(role="assistant", content="好")

    run_loop(
        RecordingProvider(),
        "hi",
        max_turns=3,
        on_text_delta=lambda text: None,
    )

    assert seen["should_stop"] is None


def test_on_progress_forwarded_and_kept_out_of_history():
    """显示信号原样转给 provider，不进历史。"""
    seen = []

    class ProgressProvider:
        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self, messages, *, on_text_delta, on_progress=None, should_stop=None
        ):
            on_progress(ReasoningDelta(text="先想"))
            on_progress(ToolCallNamed(index=0, name="read_file"))
            on_text_delta("好")
            return Message(role="assistant", content="好")

    result = run_loop(
        ProgressProvider(),
        "hi",
        max_turns=3,
        on_text_delta=lambda text: None,
        on_progress=seen.append,
    )

    assert seen == [
        ReasoningDelta(text="先想"),
        ToolCallNamed(index=0, name="read_file"),
    ]
    assert [m.content for m in result.messages if m.role == "assistant"] == ["好"]


def test_stream_cancellation_keeps_partial_content():
    class CancellingProvider:
        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self,
            messages,
            *,
            on_text_delta,
            on_progress=None,
            should_stop=None,
        ):
            on_text_delta("已输出部分")
            raise ProviderCancelled("已输出部分")

    result = run_loop(
        CancellingProvider(),
        "go",
        max_turns=3,
        on_text_delta=lambda text: None,
        should_stop=lambda: False,
    )

    assert result.stop_reason == "cancelled"
    assert result.turns == 1
    assert result.messages[-1].role == "assistant"
    assert result.messages[-1].content == "已输出部分"
    assert result.messages[-1].tool_calls == []


def test_stream_cancellation_without_content_adds_no_empty_assistant():
    class CancellingProvider:
        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self,
            messages,
            *,
            on_text_delta,
            on_progress=None,
            should_stop=None,
        ):
            raise ProviderCancelled()

    result = run_loop(
        CancellingProvider(),
        "go",
        max_turns=3,
        on_text_delta=lambda text: None,
        should_stop=lambda: False,
    )

    assert result.stop_reason == "cancelled"
    assert [message.role for message in result.messages] == ["user"]


def test_stream_receives_stop_signal():
    seen = {}

    class StopAwareProvider:
        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self,
            messages,
            *,
            on_text_delta,
            on_progress=None,
            should_stop=None,
        ):
            seen["should_stop"] = should_stop
            on_text_delta("好")
            return Message(role="assistant", content="好")

    def stop() -> bool:
        return False

    run_loop(
        StopAwareProvider(),
        "hi",
        max_turns=3,
        on_text_delta=lambda text: None,
        should_stop=stop,
    )

    assert seen["should_stop"] is stop


def test_stop_during_tool_with_max_turns_one_returns_cancelled():
    stop = {"value": False}

    def execute(call: ToolCall) -> str:
        stop["value"] = True
        return f"done:{call.id}"

    result = run_loop(
        TwoToolProvider(),
        "go",
        max_turns=1,
        tool_executor=execute,
        should_stop=lambda: stop["value"],
    )

    assert result.stop_reason == "cancelled"
    assert result.turns == 1
    tool_messages = [message for message in result.messages if message.role == "tool"]
    assert [message.tool_call_id for message in tool_messages] == ["c1", "c2"]
    assert tool_messages[0].content == "done:c1"
    assert tool_messages[1].content == CANCELLED_TOOL_RESULT


def test_stream_invalid_batch_after_partial_text_executes_no_tools():
    class InvalidStreamingProvider:
        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self, messages, *, on_text_delta, on_progress=None, should_stop=None
        ):
            on_text_delta("已经输出部分")
            return Message(
                role="assistant",
                tool_calls=[ToolCall(id="", name="noop")],
            )

    fragments = []
    executed: list[ToolCall] = []

    with pytest.raises(LoopError, match="id 不能为空"):
        run_loop(
            InvalidStreamingProvider(),
            "go",
            max_turns=3,
            tool_executor=lambda call: executed.append(call) or "done",
            on_text_delta=fragments.append,
        )

    assert fragments == ["已经输出部分"]
    assert executed == []


def test_executor_exception_stops_remaining_tools():
    provider = TwoToolProvider()
    executed: list[str] = []

    def execute(call: ToolCall) -> str:
        executed.append(call.id)
        raise RuntimeError("工具执行失败")

    with pytest.raises(RuntimeError, match="工具执行失败"):
        run_loop(
            provider,
            "go",
            max_turns=3,
            tool_executor=execute,
        )

    assert executed == ["c1"]
    assert provider.calls == 1
