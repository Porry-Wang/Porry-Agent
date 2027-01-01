import asyncio
import json
import shlex
import sys
import threading
import time
from pathlib import Path
from typing import Literal

import pytest
from textual.color import Color
from textual.containers import VerticalScroll
from textual.events import Paste
from textual.widgets import Collapsible, Markdown, Static, TextArea

from porry_agent.approval import (
    ApprovalDecision,
    ApprovalRequest,
    BashApprovalRequest,
)
from porry_agent.approval_store import DEFAULT_APPROVALS_PATH, ApprovalStore
from porry_agent.bash import Bash
from porry_agent.config import Settings
from porry_agent.messages import Message, ToolCall
from porry_agent.provider import ProviderError
from porry_agent.stream_events import ReasoningDelta, ToolCallNamed
from porry_agent.runtime import build_runtime
from porry_agent.tools import (
    ToolResult,
    ToolSpec,
    build_default_tools,
    make_executor,
)
from porryagent_app.approval import ApprovalBridge
from porryagent_app.tui import (
    APPROVAL_OPEN_FAILED_NOTICE,
    CANCEL_NOTICE,
    CLEAR_BUSY_NOTICE,
    CLEAR_NOTICE,
    COPY_EMPTY_NOTICE,
    EXIT_NOTICE,
    FAILED_TURN_NOTICE,
    RETRY_BUSY_NOTICE,
    RETRY_NONE_NOTICE,
    SHORTCUT_HINT,
    UNKNOWN_COMMAND_NOTICE,
    PorryTui,
    _StreamEventBuffer,
    UiAssistantText,
    UiReasoningDelta,
    run_tui,
)
from porryagent_app.widgets import (
    ApprovalScreen,
    AssistantEntry,
    Composer,
    StatusBar,
    Transcript,
    WelcomeBanner,
)

REQUEST = BashApprovalRequest(
    tool_name="Bash", command="git status", cwd="/workspace/project"
)
ALLOW = ApprovalDecision(approved=True)
DENY = ApprovalDecision(approved=False)


class _ScriptedProvider:
    """按剧本依次返回回复的测试 Provider；gate 用来把请求卡在边界上。"""

    def __init__(self, replies, *, gate=None) -> None:
        self._replies = list(replies)
        self._gate = gate
        self.requests: list[list[Message]] = []
        self.close_count = 0

    def complete(self, messages: list[Message]) -> Message:
        return self._next(messages)

    def stream_complete(
        self,
        messages: list[Message],
        *,
        on_text_delta,
        on_progress=None,
        should_stop=None,
    ) -> Message:
        reply = self._next(messages)
        if reply.content:
            cut = max(1, len(reply.content) // 2)
            on_text_delta(reply.content[:cut])
            on_text_delta(reply.content[cut:])
        return reply

    def close(self) -> None:
        self.close_count += 1

    def _next(self, messages: list[Message]) -> Message:
        self.requests.append(list(messages))
        if self._gate is not None:
            self._gate.wait(timeout=5)
        if not self._replies:
            raise AssertionError("剧本已用尽。")
        return self._replies.pop(0)


class _FailingProvider(_ScriptedProvider):
    """每个请求都抛 ProviderError 的测试 Provider。"""

    def stream_complete(
        self,
        messages: list[Message],
        *,
        on_text_delta,
        on_progress=None,
        should_stop=None,
    ) -> Message:
        self.requests.append(list(messages))
        raise ProviderError("连接失败")


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    """组装一个已接好运行时、Provider 被替换成剧本的界面应用。"""

    def factory(
        provider,
        *,
        max_turns: int = 5,
        write_approval: Literal["confirm", "allow"] = "confirm",
        approval_store: ApprovalStore | None = None,
    ):
        monkeypatch.setattr(
            "porry_agent.runtime.build_provider", lambda settings, specs: provider
        )
        monkeypatch.setattr(
            "porryagent_app.tui.default_log_path",
            lambda: tmp_path / "tui.jsonl",
        )
        settings = Settings(
            _env_file=None,
            model="mock",
            max_turns=max_turns,
            workspace_root=tmp_path,
            write_approval=write_approval,
        )
        app = PorryTui(settings)
        runtime = build_runtime(
            settings,
            confirm_bash=app.command_approval_callback,
            should_stop=app.stop_signal,
            approval_store=approval_store,
            on_approval_notice=app.approval_notice_callback,
        )
        app.attach_runtime(runtime)
        return app, runtime

    return factory


def _entries(app: PorryTui) -> list[str]:
    """对话区顶层可见文本：回合过程组收起时只显示摘要。"""
    transcript = app.query_one(Transcript)
    entries = list(transcript._entries)
    if transcript._activity is not None:
        entries.append(transcript._activity)
    rendered: list[str] = []
    for entry in entries:
        if "activity" in entry.classes and entry is not transcript._activity:
            continue
        if isinstance(entry, AssistantEntry):
            rendered.append(entry.plain_text)
        elif isinstance(entry, Collapsible):
            rendered.append(entry.title)
        else:
            rendered.append(entry.content.plain)
    return rendered


def _process_text(app: PorryTui) -> str:
    transcript = app.query_one(Transcript)
    return "\n".join(
        f"{entry.title}\n{entry.query_one('.entry-body', Static).content.plain}"
        for entry in transcript.query(".tool, .reasoning")
    )


def _type(app: PorryTui, text: str) -> None:
    app.query_one(Composer).query_one("#composer-input", TextArea).load_text(text)


async def _wait_until(pilot, predicate, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        await pilot.pause()
        if predicate():
            return
        if time.monotonic() > deadline:
            raise AssertionError("等待条件超时。")
        await asyncio.sleep(0.01)


async def _wait_typing_drained(app, pilot) -> None:
    """逐字打印下本轮结束不等于正文上屏完毕，断言条目前先等节拍排空。"""
    transcript = app.query_one(Transcript)
    await _wait_until(pilot, lambda: not transcript._assistant_pending)


async def _wait_process_children(app, pilot, selector: str, expected: int) -> None:
    """过程组子条目可在回合结束后一次刷新才挂载，断言前先等其落位。"""
    transcript = app.query_one(Transcript)
    await _wait_until(pilot, lambda: len(transcript.query(selector)) == expected)


def _approval_tool(
    app: PorryTui,
    decisions: list[ApprovalDecision],
    request: ApprovalRequest = REQUEST,
) -> ToolSpec:
    """走一次界面审批的测试工具，把决定记进 decisions。"""

    def handler(args: dict) -> ToolResult:
        decisions.append(app.command_approval_callback(request))
        return ToolResult(ok=True, content="已处理")

    return ToolSpec(
        name="needs_approval",
        description="测试用：触发一次命令审批",
        parameters={"type": "object", "properties": {}},
        handler=handler,
    )


def _single_tool_reply(name: str, arguments: str) -> Message:
    return Message(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="c1", name=name, arguments=arguments)],
    )


def test_executor_reports_full_structured_result_before_text_truncation():
    full_content = "错误详情" * 1_000
    result = ToolResult(
        ok=False,
        content=full_content,
        error_type="io_error",
        retryable=True,
        output_path="/tmp/command-output.txt",
    )
    spec = ToolSpec(
        name="boom",
        description="测试用：返回结构化错误",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: result,
    )
    seen: list[tuple[ToolCall, ToolResult]] = []
    call = ToolCall(id="c1", name="boom", arguments="{}")

    output = make_executor(
        {"boom": spec}, on_result=lambda current, item: seen.append((current, item))
    )(call)

    assert seen == [(call, result)]
    assert output.startswith("[工具错误 io_error]")
    assert len(output) < len(full_content)


def test_command_executor_reports_output_artifact(tmp_path):
    bash = Bash(tmp_path)
    try:
        tools = build_default_tools(
            tmp_path,
            approve_bash=lambda request: ALLOW,
            bash=bash,
        )
        seen: list[ToolResult] = []
        call = ToolCall(
            id="c1",
            name="Bash",
            arguments=json.dumps({"command": "printf 'x%.0s' {1..100000}"}),
        )

        output = make_executor(
            tools, on_result=lambda current, result: seen.append(result)
        )(call)
    finally:
        bash.close()

    result = seen[0]
    assert result.ok is True
    assert result.truncated is True
    assert result.output_path is not None
    assert Path(result.output_path).is_file()
    assert len(output) < 100_000


def _two_tool_reply() -> Message:
    return Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="c1", name="probe", arguments='{"name": "first"}'),
            ToolCall(id="c2", name="probe", arguments='{"name": "second"}'),
        ],
    )


def _start_bridge_request(bridge: ApprovalBridge):
    outcome: list[ApprovalDecision] = []

    def run() -> None:
        outcome.append(bridge.request(REQUEST))

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


def test_approval_bridge_requires_confirmation_and_matching_request_id():
    notified = threading.Event()
    bridge = ApprovalBridge(on_request=lambda _: notified.set())
    thread, outcome = _start_bridge_request(bridge)

    assert notified.wait(5)
    ticket = bridge.pending_ticket
    assert ticket is not None
    assert ticket.request_id
    assert bridge.resolve(ALLOW, request_id="stale-request") is False
    assert bridge.resolve(ALLOW, request_id=ticket.request_id) is False
    assert bridge.confirm(ticket.request_id) is True
    assert bridge.resolve(ALLOW, request_id=ticket.request_id) is True
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [ALLOW]


def test_approval_bridge_deny_can_resolve_before_confirmation():
    notified = threading.Event()
    bridge = ApprovalBridge(on_request=lambda _: notified.set())
    thread, outcome = _start_bridge_request(bridge)

    assert notified.wait(5)
    ticket = bridge.pending_ticket
    assert ticket is not None
    assert bridge.resolve(DENY, request_id=ticket.request_id) is True
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [DENY]


def test_approval_bridge_stale_id_cannot_deny_next_request():
    notified = threading.Event()
    bridge = ApprovalBridge(on_request=lambda _: notified.set())
    first, first_outcome = _start_bridge_request(bridge)
    assert notified.wait(5)
    first_ticket = bridge.pending_ticket
    assert first_ticket is not None
    assert bridge.confirm(first_ticket.request_id) is True
    assert bridge.resolve(ALLOW, request_id=first_ticket.request_id) is True
    first.join(5)
    assert first_outcome == [ALLOW]

    notified.clear()
    second, second_outcome = _start_bridge_request(bridge)
    assert notified.wait(5)
    second_ticket = bridge.pending_ticket
    assert second_ticket is not None
    assert bridge.resolve(DENY, request_id=first_ticket.request_id) is False
    second.join(0.1)
    assert second.is_alive()
    assert bridge.resolve(DENY, request_id=second_ticket.request_id) is True
    second.join(5)

    assert not second.is_alive()
    assert second_outcome == [DENY]


def test_stream_buffer_coalesces_high_frequency_fragments(monkeypatch):
    monkeypatch.setattr("porryagent_app.tui.STREAM_BUFFER_INTERVAL", 0.05)
    posted = []
    buffer = _StreamEventBuffer(
        lambda message: posted.append(message) or True, Transcript()
    )

    for _ in range(1_000):
        buffer.append_assistant("x")
    for _ in range(1_000):
        buffer.append_reasoning("y")
    time.sleep(0.1)
    buffer.close()

    assert len(posted) == 2
    assert isinstance(posted[0], UiAssistantText)
    assert isinstance(posted[1], UiReasoningDelta)
    assert posted[0].fragment == "x" * 1_000
    assert posted[1].fragment == "y" * 1_000


def test_stream_buffer_flush_preserves_content_before_close():
    posted = []
    buffer = _StreamEventBuffer(
        lambda message: posted.append(message) or True, Transcript()
    )
    buffer.append_assistant("甲")
    buffer.append_reasoning("乙")
    assert posted == []

    buffer.flush()
    buffer.append_assistant("丙")
    buffer.close()
    buffer.close()

    assert [(type(message), message.fragment) for message in posted] == [
        (UiAssistantText, "甲"),
        (UiReasoningDelta, "乙"),
        (UiAssistantText, "丙"),
    ]


@pytest.mark.asyncio
async def test_startup_shows_model_and_idle_state(make_app):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test():
        bar = app.query_one(StatusBar).content.plain

        assert "模型：mock" in bar
        assert "状态：空闲" in bar
        assert app.state == "idle"
        assert app.query_one(StatusBar).has_class("state-idle")
        assert app.query_one("#shortcuts").content.plain == SHORTCUT_HINT
        assert SHORTCUT_HINT == "Ctrl+C 复制｜Ctrl+Q 退出"
        assert app.query_one(Composer).query_one("#composer-input", TextArea).has_focus


@pytest.mark.asyncio
async def test_startup_mounts_welcome_banner_without_becoming_entry(make_app):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()

        transcript = app.query_one(Transcript)
        banner = app.query_one(WelcomeBanner)
        assert transcript.children[0] is banner
        assert transcript._welcome is banner
        assert "entry" not in banner.classes
        assert _entries(app) == []
        assert banner._info.offline_badge == ""
        assert banner._rendered_size is not None
        width, height = banner._rendered_size
        assert 0 < width <= 120
        assert height == 30


@pytest.mark.asyncio
async def test_welcome_banner_stays_on_top_through_turns_and_clear(make_app):
    provider = _ScriptedProvider([Message(role="assistant", content="好的")])
    app, _ = make_app(provider)
    async with app.run_test(size=(80, 24)) as pilot:
        transcript = app.query_one(Transcript)
        banner = app.query_one(WelcomeBanner)

        _type(app, "你好")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)
        await _wait_typing_drained(app, pilot)
        await pilot.pause()

        assert transcript.children[0] is banner
        assert _entries(app)[0] == "> 你好"

        _type(app, "/clear")
        await pilot.press("enter")
        await pilot.pause()

        assert transcript.children[0] is banner
        assert transcript._welcome is banner
        assert _entries(app) == [f"[提示] {CLEAR_NOTICE}"]


@pytest.mark.asyncio
async def test_welcome_banner_shows_offline_badge_before_mock_notice(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "porryagent_app.tui.default_log_path",
        lambda: tmp_path / "tui.jsonl",
    )
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    app = PorryTui(settings)
    runtime = build_runtime(
        settings,
        confirm_bash=app.command_approval_callback,
        should_stop=app.stop_signal,
    )
    app.attach_runtime(runtime)

    async with app.run_test(size=(60, 24)) as pilot:
        await pilot.pause()

        transcript = app.query_one(Transcript)
        banner = app.query_one(WelcomeBanner)
        notice = transcript.query_one(".notice", Static)
        children = list(transcript.children)
        assert children[0] is banner
        assert children.index(banner) < children.index(notice)
        assert banner._info.offline_badge == "离线模式"
        assert banner._rendered_size is not None
        width, height = banner._rendered_size
        assert 0 < width <= 60
        assert height == 24


@pytest.mark.asyncio
async def test_tui_uses_terminal_default_colors(make_app):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        await pilot.pause()

        assert app.theme == "ansi-dark"
        assert app.current_theme.ansi is True
        assert app.current_theme.background == "ansi_default"
        assert app.theme_variables["foreground"] == "ansi_default"
        assert app.screen.styles.background == Color.parse("ansi_default")


@pytest.mark.asyncio
async def test_transcript_uses_default_archive_path(make_app, tmp_path):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test():
        archive = app.query_one(Transcript)._archive
        assert archive is not None
        assert archive.path == tmp_path / "transcript.jsonl"


@pytest.mark.asyncio
@pytest.mark.parametrize("width,truncated", [(40, False), (16, True)])
async def test_shortcut_hint_stays_on_one_line_when_narrow(make_app, width, truncated):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test(size=(width, 24)) as pilot:
        hint = app.query_one("#shortcuts", Static)
        await pilot.pause()
        assert hint.region.height == 1
        text = hint.render_line(0).text
        assert text.endswith("…") is truncated
        if not truncated:
            assert text == SHORTCUT_HINT


@pytest.mark.asyncio
async def test_input_regains_focus_after_turn(make_app):
    provider = _ScriptedProvider([Message(role="assistant", content="好的")])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "在吗")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert app.query_one(Composer).query_one("#composer-input", TextArea).has_focus


@pytest.mark.asyncio
async def test_running_turn_keeps_editable_draft_and_ignores_enter(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="完成")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "当前任务")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "running" and provider.requests)

        composer = app.query_one(Composer)
        area = composer.query_one("#composer-input", TextArea)
        assert area.disabled is False

        _type(app, "下一条草稿")
        await pilot.press("enter")
        await pilot.pause()

        assert app.state == "running"
        assert app.query_one(StatusBar).has_class("state-running")
        assert composer.text == "下一条草稿"
        assert len(provider.requests) == 1

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        assert composer.text == "下一条草稿"


@pytest.mark.asyncio
async def test_failed_turn_restores_empty_input_for_retry(make_app):
    provider = _FailingProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "  会失败的任务\n保留原文  ")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert app.query_one(Composer).text == "  会失败的任务\n保留原文  "
        assert app._last_turn_failed is True


@pytest.mark.asyncio
async def test_failed_turn_does_not_overwrite_existing_draft(make_app):
    gate = threading.Event()

    class GatedFailingProvider(_FailingProvider):
        def stream_complete(
            self,
            messages,
            *,
            on_text_delta,
            on_progress=None,
            should_stop=None,
        ) -> Message:
            self.requests.append(list(messages))
            gate.wait(timeout=5)
            raise ProviderError("连接失败")

    provider = GatedFailingProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "失败任务")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: provider.requests)

        _type(app, "用户已经起草的新任务")
        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")

        assert app.query_one(Composer).text == "用户已经起草的新任务"
        assert app._last_turn_failed is True


@pytest.mark.asyncio
async def test_retry_resubmits_last_input_without_duplicate_user_entry(make_app):
    class FailThenSucceedProvider(_ScriptedProvider):
        def stream_complete(
            self,
            messages,
            *,
            on_text_delta,
            on_progress=None,
            should_stop=None,
        ) -> Message:
            self.requests.append(list(messages))
            if len(self.requests) == 1:
                on_text_delta("未完成的输出")
                raise ProviderError("首次失败")
            on_text_delta("重试成功")
            return Message(role="assistant", content="重试成功")

    provider = FailThenSucceedProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "  会失败的任务  ")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)
        await _wait_typing_drained(app, pilot)

        _type(app, "/retry")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_typing_drained(app, pilot)

        assert [message.role for message in provider.requests[1]] == ["system", "user"]
        assert provider.requests[1][-1].content == "会失败的任务"
        entries = _entries(app)
        assert sum(entry.startswith("> ") for entry in entries) == 1
        assert entries.count("（未完成）未完成的输出") == 1
        assert entries[-1] == "重试成功"
        assert app.query_one(Composer).text == ""
        assert app._last_turn_failed is False

        _type(app, "/retry")
        await pilot.press("enter")
        await pilot.pause()
        assert _entries(app)[-1] == f"[提示] {RETRY_NONE_NOTICE}"


@pytest.mark.asyncio
async def test_clear_resets_transcript_and_model_history(make_app):
    provider = _ScriptedProvider(
        [
            Message(role="assistant", content="第一条回复"),
            Message(role="assistant", content="第二条回复"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "第一条")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)
        assert len(app._history) == 3

        _type(app, "/clear")
        await pilot.press("enter")
        await pilot.pause()

        assert _entries(app) == [f"[提示] {CLEAR_NOTICE}"]
        assert app._history == []
        assert app._last_user_input is None
        assert app._last_turn_failed is False
        assert app.query_one(Composer).text == ""

        _type(app, "新任务")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        assert [message.role for message in provider.requests[1]] == ["system", "user"]
        assert provider.requests[1][-1].content == "新任务"


@pytest.mark.asyncio
async def test_running_commands_are_rejected_without_changing_state(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="完成")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "当前任务")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "running" and provider.requests)

        _type(app, "/clear")
        await pilot.press("enter")
        _type(app, "/retry")
        await pilot.press("enter")
        await pilot.pause()

        assert app.state == "running"
        assert app._history == []
        assert len(provider.requests) == 1
        assert f"[提示] {CLEAR_BUSY_NOTICE}" in _entries(app)
        assert f"[提示] {RETRY_BUSY_NOTICE}" in _entries(app)
        assert app.query_one(Composer).text == "/retry"

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        assert app.query_one(Composer).text == "/retry"


@pytest.mark.asyncio
async def test_unknown_command_is_not_sent_to_model(make_app):
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "/unknown")
        await pilot.press("enter")
        await pilot.pause()

        assert provider.requests == []
        assert app.state == "idle"
        assert app.query_one(Composer).text == "/unknown"
        assert _entries(app) == [f"[提示] {UNKNOWN_COMMAND_NOTICE}"]


@pytest.mark.asyncio
async def test_turn_timer_starts_and_ends_with_agent_turn(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="完成")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "计时")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: any("本轮 " in entry for entry in _entries(app)),
        )

        transcript = app.query_one(Transcript)
        assert transcript._turn_started is not None
        assert _entries(app)[-1].startswith("▸ 请求中 · ")
        assert app.query_one("#shortcuts").content.plain == SHORTCUT_HINT

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        assert transcript._turn_started is None


@pytest.mark.asyncio
async def test_thread_start_failure_restores_idle_and_original_input(
    make_app, monkeypatch
):
    class FailingThread:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("模拟线程启动失败")

    monkeypatch.setattr("porryagent_app.tui.threading.Thread", FailingThread)
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    original = "  保留原文\n第二行  "
    async with app.run_test() as pilot:
        _type(app, original)

        app.action_submit()
        await pilot.pause()

        assert app.state == "idle"
        assert app.query_one(Composer).text == original
        assert app._turn_active is False
        assert app._last_turn_failed is True
        assert app._agent_thread is None
        assert provider.requests == []
        assert _entries(app) == ["[错误] 工作线程启动失败：模拟线程启动失败"]
        assert app.query_one(Composer).query_one("#composer-input", TextArea).has_focus


@pytest.mark.asyncio
async def test_executor_assembly_failure_returns_to_idle(make_app, monkeypatch):
    def fail_executor(*args, **kwargs):
        raise RuntimeError("执行器组装失败")

    monkeypatch.setattr("porryagent_app.tui.make_executor", fail_executor)
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "测试任务")

        app.action_submit()
        await _wait_until(pilot, lambda: app.state == "idle")

        assert app.query_one(Composer).text == "测试任务"
        assert provider.requests == []
        assert _entries(app)[-1] == "[错误] 未预期的错误：执行器组装失败"


@pytest.mark.asyncio
async def test_send_streams_reply_into_single_entry(make_app):
    provider = _ScriptedProvider([Message(role="assistant", content="你好世界")])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "在吗")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app) == ["> 在吗", "你好世界"]


@pytest.mark.asyncio
async def test_markdown_rendering_preserves_model_history_and_plain_text(make_app):
    markdown = "# 标题\n\n- 第一项\n- 第二项\n\n`代码`"
    provider = _ScriptedProvider([Message(role="assistant", content=markdown)])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "显示 Markdown")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)
        await _wait_typing_drained(app, pilot)

        assert app._history[-1].content == markdown
        assert provider.requests[0][-1].content == "显示 Markdown"
        entry = app.query_one(".assistant", AssistantEntry)
        assert entry.plain_text == f"{markdown}"
        markdown_widget = entry.query_one(Markdown)
        assert markdown_widget.source == markdown


@pytest.mark.asyncio
async def test_ctrl_j_inserts_newline_and_enter_submits(make_app):
    provider = _ScriptedProvider([Message(role="assistant", content="收到")])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "第一行")
        area = app.query_one(Composer).query_one("#composer-input", TextArea)
        area.move_cursor(area.document.end)
        await pilot.press("ctrl+j")
        area.insert("第二行")
        await pilot.pause()

        composer = app.query_one(Composer)
        assert composer.text == "第一行\n第二行"
        assert provider.requests == []
        assert app.state == "idle"

        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app) == ["> 第一行\n第二行", "收到"]


@pytest.mark.asyncio
async def test_shift_enter_inserts_newline_and_enter_submits(make_app):
    provider = _ScriptedProvider([Message(role="assistant", content="收到")])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "第一行")
        area = app.query_one(Composer).query_one("#composer-input", TextArea)
        area.move_cursor(area.document.end)
        await pilot.press("shift+enter")
        area.insert("第二行")
        await pilot.pause()

        composer = app.query_one(Composer)
        assert composer.text == "第一行\n第二行"
        assert provider.requests == []
        assert app.state == "idle"

        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app) == ["> 第一行\n第二行", "收到"]


@pytest.mark.asyncio
async def test_page_keys_scroll_transcript_while_composer_focused(make_app):
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    async with app.run_test(size=(80, 16)) as pilot:
        transcript = app.query_one(Transcript)
        for index in range(60):
            transcript.add_notice(f"历史消息 {index}")
        await pilot.pause()
        transcript.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        bottom = transcript.scroll_y
        assert bottom > 0
        assert app.focused is app.query_one("#composer-input")

        await pilot.press("pageup")
        await pilot.pause()
        assert transcript.scroll_y < bottom
        assert provider.requests == []
        assert app.query_one(Composer).text == ""

        after_up = transcript.scroll_y
        await pilot.press("pagedown")
        await pilot.pause()
        assert transcript.scroll_y > after_up


@pytest.mark.asyncio
async def test_composer_has_no_send_button(make_app):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        await pilot.pause()
        composer = app.query_one(Composer)
        assert len(composer.query("#composer-send")) == 0
        assert composer.query_one("#composer-input", TextArea).has_focus


@pytest.mark.asyncio
async def test_tool_call_and_result_shown_without_empty_assistant_entry(make_app):
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="list_directory", arguments='{"path": "."}')
                ],
            ),
            Message(role="assistant", content="目录已列出"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "看看目录")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_typing_drained(app, pilot)
        await _wait_process_children(app, pilot, ".tool", 1)

        entries = _entries(app)
        assert entries[0] == "> 看看目录"
        assert entries[1].startswith("[过程]｜工具 1｜已完成｜")
        assert entries[2] == "目录已列出"
        assert len(entries) == 3
        tool = app.query_one(Transcript).query_one(".tool", Collapsible)
        assert tool.title.startswith('[工具] list_directory {"path": "."}')


@pytest.mark.asyncio
async def test_stream_buffer_flushes_before_tool_boundary(make_app):
    class BoundaryProvider(_ScriptedProvider):
        def stream_complete(
            self,
            messages,
            *,
            on_text_delta,
            on_progress=None,
            should_stop=None,
        ) -> Message:
            reply = self._next(messages)
            if reply.tool_calls:
                on_progress(ReasoningDelta(text="先想"))
                on_progress(ReasoningDelta(text="一下"))
                on_text_delta("处理")
                on_text_delta("中")
            else:
                on_text_delta("完成")
            return reply

    provider = BoundaryProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="list_directory", arguments='{"path": "."}')
                ],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "处理任务")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_typing_drained(app, pilot)
        transcript = app.query_one(Transcript)
        await _wait_process_children(app, pilot, ".reasoning", 1)
        await _wait_process_children(app, pilot, ".tool", 1)

        entries = _entries(app)
        assert entries[0] == "> 处理任务"
        assert entries[1].startswith("[过程]｜思考 1｜工具 1｜已完成｜")
        assert entries[2:] == ["处理中完成"]
        assert transcript.query_one(".reasoning", Collapsible).title.startswith(
            "[思考] 先想一下"
        )
        assert transcript.query_one(".tool", Collapsible).title.startswith(
            '[工具] list_directory {"path": "."}'
        )


@pytest.mark.asyncio
async def test_long_tool_result_stays_collapsed_until_expanded(make_app, tmp_path):
    """真实工具回执过界面层后仍整段可回看：默认占一行，展开才铺全文。"""
    file_text = "\n".join(f"第 {index} 行内容" for index in range(200))
    (tmp_path / "notes.txt").write_text(file_text, encoding="utf-8")
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1", name="read_file", arguments='{"path": "notes.txt"}'
                    )
                ],
            ),
            Message(role="assistant", content="读完了"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "读文件")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_process_children(app, pilot, ".tool", 1)

        result = app.query_one(Transcript).query_one(".tool", Collapsible)
        assert result.collapsed is True
        assert result.title.startswith(
            '[工具] read_file {"path": "notes.txt"} [成功] 共 '
        )
        assert "｜第 0 行内容" in result.title
        group = app.query_one(Transcript).query_one(".process-group", Collapsible)
        assert _entries(app) == [
            "> 读文件",
            group.title,
            "读完了",
        ]

        result.collapsed = False
        await pilot.pause()

        body = result.query_one(".entry-body", Static).content.plain
        lines = body.splitlines()
        assert lines[0] == '参数：{"path": "notes.txt"}'
        assert lines[2] == "结果："
        assert lines[3] == "第 0 行内容"
        assert len(lines) >= 100


@pytest.mark.asyncio
async def test_tool_arguments_and_results_are_redacted(make_app):
    secret = "sk-test-123456789"
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="leak",
                        arguments=json.dumps({"api_key": secret}),
                    )
                ],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["leak"] = ToolSpec(
        name="leak",
        description="测试用：返回带令牌的文本",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: ToolResult(
            ok=True, content=f"Authorization: Bearer {secret}"
        ),
    )
    async with app.run_test() as pilot:
        _type(app, "读取结果")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_process_children(app, pilot, ".tool", 1)

        entry = app.query_one(Transcript).query_one(".tool", Collapsible)
        body = entry.query_one(".entry-body", Static).content.plain
        assert secret not in entry.title
        assert secret not in body
        assert "[已脱敏]" in entry.title
        assert "Authorization: [已脱敏]" in body


@pytest.mark.asyncio
async def test_history_accumulates_across_turns(make_app):
    provider = _ScriptedProvider(
        [
            Message(role="assistant", content="第一轮"),
            Message(role="assistant", content="第二轮"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "一")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 1
        )
        _type(app, "二")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )

        assert [m.role for m in provider.requests[1]] == [
            "system",
            "user",
            "assistant",
            "user",
        ]


@pytest.mark.asyncio
async def test_busy_state_ignores_second_submit(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="好的")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "第一条")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: provider.requests)

        _type(app, "第二条")
        await pilot.press("enter")
        await pilot.pause()

        assert app.state == "running"
        assert app.query_one(Composer).text == "第二条"
        assert len(provider.requests) == 1

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        await _wait_typing_drained(app, pilot)

        assert _entries(app) == ["> 第一条", "好的"]


@pytest.mark.asyncio
async def test_turn_failure_shows_error_and_keeps_history_clean(make_app):
    provider = _FailingProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "会失败")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app) == [
            "> 会失败",
            f"[提示] {FAILED_TURN_NOTICE}",
            "[错误] 模型请求失败：连接失败",
        ]
        assert (
            app.query_one(Composer).query_one("#composer-input", TextArea).disabled
            is False
        )

        _type(app, "再来")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )

        assert [m.role for m in provider.requests[1]] == ["system", "user"]


@pytest.mark.asyncio
async def test_partial_failure_is_marked_and_kept_out_of_history(make_app):
    class PartialFailingProvider(_ScriptedProvider):
        def stream_complete(
            self,
            messages: list[Message],
            *,
            on_text_delta,
            on_progress=None,
            should_stop=None,
        ) -> Message:
            self.requests.append(list(messages))
            on_text_delta("已经输出但未完成")
            raise ProviderError("连接中断")

    provider = PartialFailingProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "会失败")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)
        await _wait_typing_drained(app, pilot)

        assert _entries(app) == [
            "> 会失败",
            "（未完成）已经输出但未完成",
            f"[提示] {FAILED_TURN_NOTICE}",
            "[错误] 模型请求失败：连接中断",
        ]

        _type(app, "再来")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_typing_drained(app, pilot)

        assert [m.role for m in provider.requests[1]] == ["system", "user"]
        assert provider.requests[1][-1].content == "再来"
        assert all(m.content != "已经输出但未完成" for m in provider.requests[1])


@pytest.mark.asyncio
async def test_max_turns_shows_notice(make_app):
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="list_directory", arguments='{"path": "."}')
                ],
            )
        ]
    )
    app, _ = make_app(provider, max_turns=1)
    async with app.run_test() as pilot:
        _type(app, "循环")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app)[-1] == "[提示] 已达最大轮数 1，本轮未完成。"
        assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_approval_allow_runs_tool(make_app):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        _type(app, "执行命令")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")
        await pilot.pause()

        assert isinstance(app.screen, ApprovalScreen)
        assert app.query_one(StatusBar).has_class("state-awaiting-approval")
        composer = app.query_one(Composer)
        assert composer.query_one("#composer-input", TextArea).disabled is False
        assert composer.display is False
        assert app.query_one("#shortcuts", Static).display is False

        await pilot.press("1")
        await _wait_until(pilot, lambda: app.state == "idle")
        await _wait_process_children(app, pilot, ".tool", 1)

        assert decisions == [ALLOW]
        assert composer.display is True
        assert app.query_one("#shortcuts", Static).display is True
        assert "[工具] needs_approval {} [成功] 已处理" in _process_text(app)


@pytest.mark.asyncio
async def test_approval_escape_denies(make_app):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        _type(app, "执行命令")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")
        await pilot.press("escape")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert decisions == [DENY]
        assert app.query_one(Composer).display is True


@pytest.mark.asyncio
async def test_write_file_requires_approval_and_redacts_diff(make_app, tmp_path):
    secret = "sk-test-123456789"
    content = f"API_KEY={secret}\nhello\n"
    provider = _ScriptedProvider(
        [
            _single_tool_reply(
                "write_file", json.dumps({"path": "notes.txt", "content": content})
            ),
            Message(role="assistant", content="已写入"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "写入文件")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")

        screen = app.screen
        assert isinstance(screen, ApprovalScreen)
        summary = screen.query_one("#approval-summary", Static).content.plain
        diff = screen.query_one("#approval-diff", Static).content.plain
        assert "新建 notes.txt" in summary
        assert "+API_KEY=[已脱敏]" in diff
        assert secret not in diff
        assert not (tmp_path / "notes.txt").exists()

        await pilot.press("1")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )

        assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == content
        await _wait_process_children(app, pilot, ".tool", 1)
        entry = app.query_one(Transcript).query_one(".tool", Collapsible)
        body = entry.query_one(".entry-body", Static).content.plain
        assert secret not in entry.title
        assert secret not in body


@pytest.mark.asyncio
async def test_edit_file_requires_approval_and_shows_diff(make_app, tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("hello world\n", encoding="utf-8")
    provider = _ScriptedProvider(
        [
            _single_tool_reply(
                "edit_file",
                json.dumps(
                    {
                        "path": "notes.txt",
                        "old_string": "world",
                        "new_string": "agent",
                    }
                ),
            ),
            Message(role="assistant", content="已编辑"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "编辑文件")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")

        screen = app.screen
        assert isinstance(screen, ApprovalScreen)
        diff = screen.query_one("#approval-diff", Static).content.plain
        assert "-hello world" in diff
        assert "+hello agent" in diff
        assert target.read_text(encoding="utf-8") == "hello world\n"

        await pilot.press("1")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )

        assert target.read_text(encoding="utf-8") == "hello agent\n"


@pytest.mark.asyncio
async def test_write_file_denial_keeps_existing_content(make_app, tmp_path):
    target = tmp_path / "notes.txt"
    target.write_text("before\n", encoding="utf-8")
    provider = _ScriptedProvider(
        [
            _single_tool_reply(
                "write_file",
                json.dumps({"path": "notes.txt", "content": "after\n"}),
            ),
            Message(role="assistant", content="未写入"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "覆盖文件")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")

        screen = app.screen
        assert isinstance(screen, ApprovalScreen)
        assert (
            "覆盖 notes.txt"
            in screen.query_one("#approval-summary", Static).content.plain
        )
        await pilot.press("3")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert target.read_text(encoding="utf-8") == "before\n"
        await _wait_process_children(app, pilot, ".tool", 1)
        assert "permission_denied" in _process_text(app)


@pytest.mark.asyncio
async def test_long_write_diff_stays_scrollable_and_deny_key_works(make_app, tmp_path):
    content = "\n".join(f"line {index}" for index in range(600)) + "\n"
    provider = _ScriptedProvider(
        [
            _single_tool_reply(
                "write_file", json.dumps({"path": "large.txt", "content": content})
            ),
            Message(role="assistant", content="未写入"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "写入长文件")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")

        screen = app.screen
        assert isinstance(screen, ApprovalScreen)
        preview = screen.query_one("#approval-preview", VerticalScroll)
        assert preview.styles.max_height is not None
        preview.scroll_end(animate=False)
        await pilot.pause()
        assert preview.scroll_y > 0
        await pilot.press("3")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert not (tmp_path / "large.txt").exists()


@pytest.mark.asyncio
async def test_write_approval_allow_skips_confirmation(make_app, tmp_path):
    provider = _ScriptedProvider(
        [
            _single_tool_reply(
                "write_file",
                json.dumps({"path": "notes.txt", "content": "direct\n"}),
            ),
            Message(role="assistant", content="已写入"),
        ]
    )
    app, _ = make_app(provider, write_approval="allow")
    async with app.run_test() as pilot:
        _type(app, "自动写入")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )

        assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "direct\n"
        assert not isinstance(app.screen, ApprovalScreen)


@pytest.mark.asyncio
async def test_apply_patch_delete_and_add_require_batch_preview(make_app, tmp_path):
    secret = "sk-test-123456789"
    old_file = tmp_path / "old.txt"
    old_file.write_text("delete me\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Delete File: old.txt\n"
        "*** Add File: new.txt\n"
        f"+API_KEY={secret}\n"
        "*** End Patch"
    )
    provider = _ScriptedProvider(
        [
            _single_tool_reply("apply_patch", json.dumps({"patch": patch})),
            Message(role="assistant", content="已应用"),
        ]
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "批量修改")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")

        screen = app.screen
        assert isinstance(screen, ApprovalScreen)
        summary = screen.query_one("#approval-summary", Static).content.plain
        diff = screen.query_one("#approval-diff", Static).content.plain
        assert "新增 1" in summary
        assert "删除 1" in summary
        assert "old.txt" in summary and "new.txt" in summary
        assert "*** Delete File: old.txt" in diff
        assert "*** Add File: new.txt" in diff
        assert secret not in diff
        assert old_file.exists()
        assert not (tmp_path / "new.txt").exists()

        await pilot.press("1")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )

        assert not old_file.exists()
        assert (tmp_path / "new.txt").read_text(encoding="utf-8") == (
            f"API_KEY={secret}\n"
        )


@pytest.mark.asyncio
async def test_long_command_approval_is_scrollable(make_app):
    long_request = BashApprovalRequest(
        tool_name="Bash",
        command="python -c \"print('" + "x" * 2000 + "')\" 'a b' 'quote\"value'",
        cwd="/workspace/project",
    )
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions, long_request)
    async with app.run_test() as pilot:
        _type(app, "执行长参数命令")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")

        screen = app.screen
        assert isinstance(screen, ApprovalScreen)
        assert isinstance(screen.query_one("#approval-preview"), VerticalScroll)
        command = screen.query_one("#approval-command", Static).content.plain
        assert command == f"Command: {long_request.command}"
        assert len(command) > 600
        assert len(screen.query("#approval-countdown")) == 0
        preview = screen.query_one("#approval-preview")
        assert preview.styles.max_height is not None
        assert preview.region.height <= 10
        preview.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        bottom = preview.scroll_y
        assert bottom > 0

        await pilot.press("pageup")
        await pilot.pause()
        after_up = preview.scroll_y
        assert after_up < bottom

        await pilot.press("pagedown")
        await pilot.pause()
        assert preview.scroll_y > after_up

        await pilot.press("4")
        await _wait_until(pilot, lambda: app.state == "idle")
        assert decisions == [DENY]


@pytest.mark.asyncio
async def test_command_approval_preview_is_redacted(make_app):
    secret = "sk-test-123456789"
    request = BashApprovalRequest(
        tool_name="Bash", command=f"agent --token {secret}", cwd="/workspace/project"
    )
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, [], request)
    async with app.run_test() as pilot:
        _type(app, "执行带令牌命令")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")

        screen = app.screen
        assert isinstance(screen, ApprovalScreen)
        command = screen.query_one("#approval-command", Static).content.plain
        assert secret not in command
        assert "[已脱敏]" in command

        await pilot.press("2")
        await _wait_until(pilot, lambda: app.state == "idle")


@pytest.mark.asyncio
async def test_approval_window_unmounted_undecided_denies(make_app):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        _type(app, "审批窗口被卸载")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")
        assert isinstance(app.screen, ApprovalScreen)

        app.pop_screen()
        await _wait_until(
            pilot,
            lambda: app.state == "idle" and not isinstance(app.screen, ApprovalScreen),
        )

        assert decisions == [DENY]
        assert app.query_one(Composer).display is True
        assert provider.close_count == 0


@pytest.mark.asyncio
async def test_approval_open_failure_denies_and_finishes_turn(make_app, monkeypatch):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        original_push_screen = app.push_screen

        def fail_approval_screen(screen, *args, **kwargs):
            if isinstance(screen, ApprovalScreen):
                raise RuntimeError("界面无法挂载")
            return original_push_screen(screen, *args, **kwargs)

        monkeypatch.setattr(app, "push_screen", fail_approval_screen)
        _type(app, "执行命令")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: app.state == "idle" and len(provider.requests) == 2,
        )

        assert decisions == [DENY]
        assert f"[提示] {APPROVAL_OPEN_FAILED_NOTICE}" in _entries(app)
        assert not isinstance(app.screen, ApprovalScreen)
        assert app._history[-1].content == "完成"


@pytest.mark.asyncio
async def test_stale_approval_callback_keeps_next_request_state(make_app, monkeypatch):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c2", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        original_push_screen = app.push_screen
        callbacks = []

        def capture_callback(screen, callback=None, *args, **kwargs):
            if callback is not None:
                callbacks.append(callback)
            return original_push_screen(screen, callback, *args, **kwargs)

        monkeypatch.setattr(app, "push_screen", capture_callback)
        _type(app, "连续审批")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: app.state == "awaiting_approval" and len(callbacks) == 1,
        )

        await pilot.press("4")
        await _wait_until(
            pilot,
            lambda: app.state == "awaiting_approval" and len(callbacks) == 2,
        )
        second_ticket = app._bridge.pending_ticket
        second_screen = app.screen
        assert second_ticket is not None

        callbacks[0](ALLOW)
        await pilot.pause()

        assert app.state == "awaiting_approval"
        assert app._bridge.pending_ticket == second_ticket
        assert app.screen is second_screen

        await pilot.press("4")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert decisions == [DENY, DENY]
        assert app._history[-1].content == "完成"


@pytest.mark.asyncio
async def test_exit_during_approval_denies_and_closes(make_app):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            )
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        _type(app, "执行命令")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")
        await pilot.press("ctrl+q")
        await _wait_until(pilot, lambda: provider.close_count == 1)

        assert decisions == [DENY]
        assert len(provider.requests) == 1
        assert not any(entry.startswith("[错误]") for entry in _entries(app))


@pytest.mark.asyncio
async def test_exit_while_idle_closes_runtime_once(make_app):
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+q")
        await _wait_until(pilot, lambda: provider.close_count == 1)

        app.action_request_exit()

        assert provider.close_count == 1


@pytest.mark.asyncio
async def test_escape_cancels_turn_and_allows_next_turn(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider(
        [
            Message(role="assistant", content="第一条"),
            Message(role="assistant", content="第二条"),
        ],
        gate=gate,
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "第一问")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: provider.requests)
        await pilot.press("escape")
        await pilot.pause()

        assert app.state == "cancelling"
        assert provider.close_count == 0

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        assert f"[提示] {CANCEL_NOTICE}" in _entries(app)

        _type(app, "第二问")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )

        assert any(message.content == "第一条" for message in provider.requests[1])
        assert any(message.content == "第二条" for message in app._history)


@pytest.mark.asyncio
async def test_escape_during_approval_denies_without_cancelling_turn(make_app):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            ),
            Message(role="assistant", content="已拒绝，改做别的"),
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        _type(app, "执行命令")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")
        await pilot.press("escape")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert decisions == [DENY]
        assert app.query_one(Composer).display is True
        assert len(provider.requests) == 2
        assert f"[提示] {CANCEL_NOTICE}" not in _entries(app)
        assert not any(entry.startswith("[错误]") for entry in _entries(app))


@pytest.mark.asyncio
async def test_escape_cancels_running_command(make_app, tmp_path):
    marker = tmp_path / "started"
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="Bash",
                        arguments=json.dumps(
                            {
                                "command": (
                                    "printf 'started\\n'; "
                                    f"touch {shlex.quote(str(marker))}; "
                                    "sleep 30"
                                )
                            }
                        ),
                    )
                ],
            )
        ]
    )
    app, runtime = make_app(provider)
    runtime.settings.bash_approval = "allow"
    async with app.run_test() as pilot:
        _type(app, "执行长命令")
        await pilot.press("enter")
        await _wait_until(pilot, marker.exists)
        started_at = time.monotonic()

        await pilot.press("escape")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert time.monotonic() - started_at < 3
        await _wait_process_children(app, pilot, ".tool", 1)
        assert "status=stopped" in _process_text(app)
        assert f"[提示] {CANCEL_NOTICE}" in _entries(app)
        assert not any(entry.startswith("[错误]") for entry in _entries(app))


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl+c", "super+c"])
async def test_copy_shortcuts_copy_composer_selection_while_idle(
    make_app, monkeypatch, key
):
    copied: list[str] = []
    monkeypatch.setattr(
        "porryagent_app.tui.copy_to_system_clipboard",
        lambda text: copied.append(text) or True,
    )
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        _type(app, "复制内容")
        composer = app.query_one("#composer-input", TextArea)
        composer.focus()
        composer.select_all()
        await pilot.pause()

        await pilot.press(key)
        await pilot.pause()

        assert copied == ["复制内容"]
        assert app.clipboard == "复制内容"
        assert app.state == "idle"


@pytest.mark.asyncio
async def test_ctrl_c_does_not_cancel_running_turn(make_app, monkeypatch):
    copied: list[str] = []
    monkeypatch.setattr(
        "porryagent_app.tui.copy_to_system_clipboard",
        lambda text: copied.append(text) or True,
    )
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="完成")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "第一问")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: provider.requests)

        _type(app, "草稿")
        composer = app.query_one("#composer-input", TextArea)
        composer.focus()
        composer.select_all()
        await pilot.pause()
        await pilot.press("ctrl+c")
        await pilot.pause()

        assert copied == ["草稿"]
        assert app.state == "running"
        assert provider.close_count == 0

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")


@pytest.mark.asyncio
async def test_ctrl_c_during_approval_does_not_cancel_or_deny(make_app, monkeypatch):
    copied: list[str] = []
    monkeypatch.setattr(
        "porryagent_app.tui.copy_to_system_clipboard",
        lambda text: copied.append(text) or True,
    )
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            )
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        _type(app, "执行命令")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")
        await pilot.press("ctrl+c")
        await pilot.pause()

        assert copied == []
        assert app.state == "awaiting_approval"
        assert decisions == []
        assert isinstance(app.screen, ApprovalScreen)

        await pilot.press("escape")
        await _wait_until(pilot, lambda: app.state == "idle")


@pytest.mark.asyncio
async def test_paste_event_inserts_without_submit(make_app):
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer-input", TextArea)
        composer.focus()
        app.post_message(Paste("第一行\n第二行"))
        await pilot.pause()

        assert composer.text == "第一行\n第二行"
        assert provider.requests == []
        assert app.state == "idle"


@pytest.mark.asyncio
async def test_copy_command_copies_last_assistant_source(make_app, monkeypatch):
    copied: list[str] = []
    monkeypatch.setattr(
        "porryagent_app.tui.copy_to_system_clipboard",
        lambda text: copied.append(text) or True,
    )
    provider = _ScriptedProvider([Message(role="assistant", content="**原始回复**")])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "问一句")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: app.query_one(Transcript).last_assistant_text == "**原始回复**",
        )
        await _wait_typing_drained(app, pilot)

        _type(app, "/copy")
        await pilot.press("enter")
        await pilot.pause()

        assert copied == ["**原始回复**"]
        assert app.state == "idle"
        assert app.query_one("#composer-input", TextArea).text == ""


@pytest.mark.asyncio
async def test_copy_command_without_reply_shows_notice(make_app, monkeypatch):
    copied: list[str] = []
    monkeypatch.setattr(
        "porryagent_app.tui.copy_to_system_clipboard",
        lambda text: copied.append(text) or True,
    )
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        _type(app, "/copy")
        await pilot.press("enter")
        await pilot.pause()

        assert copied == []
        assert f"[提示] {COPY_EMPTY_NOTICE}" in _entries(app)
        assert app.query_one("#composer-input", TextArea).text == "/copy"


@pytest.mark.asyncio
async def test_copy_feedback_when_local_clipboard_unavailable(make_app, monkeypatch):
    notifications: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "porryagent_app.tui.copy_to_system_clipboard", lambda text: False
    )
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        monkeypatch.setattr(
            app,
            "notify",
            lambda message, **kwargs: notifications.append((message, kwargs)),
        )
        _type(app, "复制内容")
        composer = app.query_one("#composer-input", TextArea)
        composer.focus()
        composer.select_all()
        await pilot.pause()
        await pilot.press("ctrl+c")
        await pilot.pause()

        assert notifications
        message, kwargs = notifications[-1]
        assert message.startswith("系统剪贴板不可用")
        assert "已复制" not in message
        assert "OSC 52" not in message
        assert "复制按钮" not in message
        assert "复制模式" not in message
        assert "Ctrl+C" not in message
        assert kwargs.get("severity") == "warning"


@pytest.mark.asyncio
async def test_second_ctrl_q_forces_exit_without_waiting_for_worker(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider(
        [Message(role="assistant", content="完成后才能返回")], gate=gate
    )
    app, _ = make_app(provider)
    try:
        async with app.run_test() as pilot:
            _type(app, "慢慢来")
            await pilot.press("enter")
            await _wait_until(pilot, lambda: provider.requests)
            await pilot.press("ctrl+q")
            await pilot.pause()
            assert app.state == "exiting"

            await pilot.press("ctrl+q")
            await _wait_until(pilot, lambda: provider.close_count == 1)
    finally:
        gate.set()
        thread = app._agent_thread
        assert thread is not None
        thread.join(timeout=5)

    assert not thread.is_alive()


@pytest.mark.asyncio
async def test_exit_during_model_request_waits_for_boundary(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider(
        [Message(role="assistant", content="已完成")], gate=gate
    )
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "慢慢来")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: provider.requests)
        await pilot.press("ctrl+q")
        await pilot.pause()

        assert app.state == "exiting"

        gate.set()
        await _wait_until(pilot, lambda: provider.close_count == 1)

        entries = _entries(app)
        assert f"[提示] {EXIT_NOTICE}" in entries
        assert not any(entry.startswith("[错误]") for entry in entries)


@pytest.mark.asyncio
async def test_exit_at_tool_boundary_skips_remaining_tools(make_app):
    executed: list[str] = []
    gate = threading.Event()

    def handler(args: dict) -> ToolResult:
        executed.append(args["name"])
        gate.wait(timeout=5)
        return ToolResult(ok=True, content=f"完成 {args['name']}")

    app, runtime = make_app(_ScriptedProvider([_two_tool_reply()]))
    runtime.tools["probe"] = ToolSpec(
        name="probe",
        description="测试用：可阻塞的工具",
        parameters={"type": "object", "properties": {"name": {"type": "string"}}},
        handler=handler,
    )
    provider = runtime.provider
    async with app.run_test() as pilot:
        _type(app, "两个工具")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: executed == ["first"])
        await pilot.press("ctrl+q")
        await pilot.pause()
        gate.set()
        await _wait_until(pilot, lambda: provider.close_count == 1)

        assert executed == ["first"]
        assert len(provider.requests) == 1
        assert not any(entry.startswith("[错误]") for entry in _entries(app))


@pytest.mark.asyncio
async def test_unmount_releases_runtime_without_exit_request(make_app):
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    async with app.run_test():
        pass

    assert provider.close_count == 1


@pytest.mark.asyncio
async def test_crash_during_approval_releases_resources(make_app):
    decisions: list[ApprovalDecision] = []
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="needs_approval", arguments="{}")],
            )
        ]
    )
    app, runtime = make_app(provider)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)

    def boom() -> None:
        raise RuntimeError("模拟 UI 线程未捕获异常")

    with pytest.raises(RuntimeError):
        async with app.run_test() as pilot:
            _type(app, "执行命令")
            await pilot.press("enter")
            await _wait_until(pilot, lambda: app.state == "awaiting_approval")
            app.call_later(boom)
            await pilot.pause()
            await asyncio.sleep(0.2)

    assert decisions == [DENY]
    assert provider.close_count == 1


def test_run_tui_releases_runtime_when_run_raises(monkeypatch, tmp_path):
    provider = _ScriptedProvider([])
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, specs: provider
    )

    def boom_run(self, **kwargs):
        raise RuntimeError("模拟 app.run() 崩溃")

    monkeypatch.setattr(PorryTui, "run", boom_run)
    settings = Settings(_env_file=None, model="mock", workspace_root=tmp_path)

    with pytest.raises(RuntimeError):
        run_tui(settings)

    assert provider.close_count == 1


@pytest.mark.parametrize("platform", ["darwin", "linux", "win32"])
def test_run_tui_enables_mouse_capture_on_all_platforms(
    monkeypatch, tmp_path, platform
):
    provider = _ScriptedProvider([])
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, specs: provider
    )
    captured_mouse: list[bool] = []

    def fake_run(self, *, mouse=True):
        captured_mouse.append(mouse)

    monkeypatch.setattr(PorryTui, "run", fake_run)
    monkeypatch.setattr(sys, "platform", platform)
    settings = Settings(_env_file=None, model="mock", workspace_root=tmp_path)

    assert run_tui(settings) == 0
    assert captured_mouse == [True]


@pytest.mark.asyncio
async def test_worker_finishes_without_raising_when_app_not_running(make_app):
    """应用未运行时工作线程直接跑完，不再抛 RuntimeError。"""
    provider = _ScriptedProvider([Message(role="assistant", content="你好")])
    app, _ = make_app(provider)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            app._run_agent_turn_in_worker("在吗", Transcript())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert errors == []
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_worker_finishes_after_resources_closed(make_app):
    """资源已释放后工作线程正常收尾：不再发模型请求，也不抛异常。"""
    provider = _ScriptedProvider([Message(role="assistant", content="你好")])
    app, _ = make_app(provider)
    app.close_resources()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            app._run_agent_turn_in_worker("在吗", Transcript())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert errors == []
    assert provider.requests == []


@pytest.mark.asyncio
async def test_approval_request_denied_immediately_when_ui_closed(make_app):
    """界面已收尾时审批请求立刻被拒绝，工作线程不阻塞。"""
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    app.close_resources()
    decisions: list[ApprovalDecision] = []

    thread = threading.Thread(
        target=lambda: decisions.append(app.command_approval_callback(REQUEST))
    )
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert decisions == [DENY]


@pytest.mark.asyncio
async def test_activity_line_covers_request_wait(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="好的")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "在吗")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: any(e.startswith("▸ 请求中 · ") for e in _entries(app))
        )

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        await _wait_typing_drained(app, pilot)
        assert _entries(app) == ["> 在吗", "好的"]


@pytest.mark.asyncio
async def test_activity_line_shows_tool_phase_while_executing(make_app):
    released = threading.Event()
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="slow_probe", arguments="{}")],
            ),
            Message(role="assistant", content="完成"),
        ]
    )
    app, runtime = make_app(provider)

    def handler(args: dict) -> ToolResult:
        released.wait(timeout=5)
        return ToolResult(ok=True, content="已处理")

    runtime.tools["slow_probe"] = ToolSpec(
        name="slow_probe",
        description="测试用：阻塞到放行",
        parameters={"type": "object", "properties": {}},
        handler=handler,
    )
    async with app.run_test() as pilot:
        _type(app, "跑一下")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: any(e.startswith("▸ 执行 slow_probe · ") for e in _entries(app)),
        )

        released.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        await _wait_typing_drained(app, pilot)
        assert _entries(app)[-1] == "完成"
        assert len(app.query_one(Transcript).query(".activity")) == 0


@pytest.mark.asyncio
async def test_activity_line_cleared_on_turn_failure(make_app):
    app, _ = make_app(_FailingProvider([]))
    async with app.run_test() as pilot:
        _type(app, "在吗")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert any(e.startswith("[错误]") for e in _entries(app))
        assert len(app.query_one(Transcript).query(".activity")) == 0


@pytest.mark.asyncio
async def test_activity_line_shows_thinking_and_tool_name(make_app):
    """思考期显示「思考中」，拿到工具名后显示「准备 <工具名>」。"""
    named = threading.Event()
    assembling = threading.Event()

    class ProgressProvider:
        def __init__(self) -> None:
            self.turn = 0

        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self, messages, *, on_text_delta, on_progress=None, should_stop=None
        ):
            self.turn += 1
            if self.turn == 1:
                on_progress(ReasoningDelta(text="先想"))
                named.wait(timeout=5)
                on_progress(ToolCallNamed(index=0, name="probe"))
                assembling.wait(timeout=5)
                return Message(
                    role="assistant",
                    content="",
                    tool_calls=[ToolCall(id="c1", name="probe", arguments="{}")],
                )
            on_text_delta("完成")
            return Message(role="assistant", content="完成")

        def close(self) -> None:
            pass

    app, runtime = make_app(ProgressProvider())
    runtime.tools["probe"] = ToolSpec(
        name="probe",
        description="测试用：立即返回",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: ToolResult(ok=True, content="已处理"),
    )
    async with app.run_test() as pilot:
        _type(app, "想一下")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: any(e.startswith("▸ 思考中 · ") for e in _entries(app))
        )

        named.set()
        await _wait_until(
            pilot, lambda: any(e.startswith("▸ 准备 probe · ") for e in _entries(app))
        )

        assembling.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        assert _entries(app)[-1] == "完成"
        assert len(app.query_one(Transcript).query(".activity")) == 0


@pytest.mark.asyncio
async def test_activity_line_shows_clipped_reasoning_tail(make_app):
    """思考尾窗按上限截断，并随新片段刷新。"""
    first = threading.Event()
    second = threading.Event()

    class ThinkingProvider:
        def complete(self, messages):
            raise AssertionError("不应走非流式路径")

        def stream_complete(
            self, messages, *, on_text_delta, on_progress=None, should_stop=None
        ):
            on_progress(ReasoningDelta(text="这段开头会被截掉" + "尾" * 30))
            first.wait(timeout=5)
            on_progress(ReasoningDelta(text="新"))
            second.wait(timeout=5)
            on_text_delta("结论")
            return Message(role="assistant", content="结论")

        def close(self) -> None:
            pass

    app, _ = make_app(ThinkingProvider())
    async with app.run_test() as pilot:
        _type(app, "想一下")
        await pilot.press("enter")
        await _wait_until(
            pilot,
            lambda: any("思考中 · " in e and "尾" * 30 in e for e in _entries(app)),
        )
        line = next(e for e in _entries(app) if "思考中 · " in e)
        assert "这段开头会被截掉" not in line

        first.set()
        await pilot.pause(0.3)
        await _wait_until(
            pilot,
            lambda: any("尾" * 29 + "新" in e for e in _entries(app)),
        )

        second.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        assert _entries(app)[-1] == "结论"
        assert len(app.query_one(Transcript).query(".activity")) == 0
        await _wait_process_children(app, pilot, ".reasoning", 1)

        thinking = app.query_one(Transcript).query_one(".reasoning", Collapsible)
        assert thinking.collapsed is True
        assert (
            thinking.query_one(".reasoning-body", Static).content.plain
            == "这段开头会被截掉" + "尾" * 30 + "新"
        )


@pytest.mark.asyncio
async def test_escape_dismisses_slash_suggestions_before_cancelling(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="完成")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "当前任务")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: provider.requests)
        _type(app, "/")
        await pilot.pause()
        suggestions = app.query_one("#composer-suggestions", Static)
        assert suggestions.display is True

        await pilot.press("escape")
        await pilot.pause()
        assert suggestions.display is False
        assert app.state == "running"
        assert app.query_one("#composer-input", TextArea).text == "/"

        await pilot.press("escape")
        await pilot.pause()
        assert app.state == "cancelling"
        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")


@pytest.mark.asyncio
async def test_enter_completes_slash_command_before_executing(make_app):
    provider = _ScriptedProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "/cl")
        await pilot.pause()
        suggestions = app.query_one("#composer-suggestions", Static)
        assert suggestions.display is True

        await pilot.press("enter")
        await pilot.pause()
        assert app.query_one("#composer-input", TextArea).text == "/clear"
        assert suggestions.display is False
        assert provider.requests == []
        assert _entries(app) == []

        await pilot.press("enter")
        await pilot.pause()
        assert _entries(app) == [f"[提示] {CLEAR_NOTICE}"]
        assert app.query_one("#composer-input", TextArea).text == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl+c", "super+c"])
async def test_copy_shortcut_without_selection_warns_without_copying(
    make_app, monkeypatch, key
):
    copied: list[str] = []
    notifications: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "porryagent_app.tui.copy_to_system_clipboard",
        lambda text: copied.append(text) or True,
    )
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        monkeypatch.setattr(
            app,
            "notify",
            lambda message, **kwargs: notifications.append((message, kwargs)),
        )
        composer = app.query_one("#composer-input", TextArea)
        composer.focus()
        composer.load_text("无选区")
        composer.move_cursor((0, 0))
        await pilot.pause()

        await pilot.press(key)
        await pilot.pause()

        assert copied == []
        assert app.clipboard == ""
        assert notifications[-1][0] == "请先选中要复制的文本。"
        assert notifications[-1][1].get("severity") == "warning"


@pytest.mark.asyncio
async def test_approval_notice_callback_adds_notice_to_transcript(make_app):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        app.approval_notice_callback("已按长期授权放行：git status")
        await pilot.pause()

        assert "[提示] 已按长期授权放行：git status" in _entries(app)


@pytest.mark.asyncio
async def test_approval_notice_is_dropped_after_resources_closed(make_app):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test() as pilot:
        app.close_resources()
        app.approval_notice_callback("关闭后不应上屏")
        await pilot.pause()

        assert all("关闭后不应上屏" not in entry for entry in _entries(app))


@pytest.mark.asyncio
async def test_stored_approval_skips_window_and_notices(make_app, monkeypatch, tmp_path):
    asked: list[ApprovalRequest] = []

    def spy(self, request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return DENY

    monkeypatch.setattr(ApprovalBridge, "request", spy)
    store = ApprovalStore(tmp_path / "approvals.json")
    store.remember(
        BashApprovalRequest(
            tool_name="Bash", command="printf ok", cwd=str(tmp_path.resolve())
        )
    )
    provider = _ScriptedProvider(
        [
            _single_tool_reply("Bash", '{"command": "printf ok"}'),
            Message(role="assistant", content="完成"),
        ]
    )
    app, _ = make_app(provider, approval_store=store)
    async with app.run_test() as pilot:
        _type(app, "跑一条已授权命令")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_process_children(app, pilot, ".tool", 1)

        assert asked == []
        assert not isinstance(app.screen, ApprovalScreen)
        assert "[提示] 已按长期授权放行：printf ok" in _entries(app)
        assert "[成功]" in _process_text(app)


def test_run_tui_wires_injected_store_and_notice_callback(monkeypatch, tmp_path):
    captured: dict = {}

    class _FakeRuntime:
        def close(self) -> None:
            return None

    def fake_build_runtime(settings, **kwargs):
        captured.update(kwargs)
        return _FakeRuntime()

    monkeypatch.setattr("porryagent_app.tui.build_runtime", fake_build_runtime)
    monkeypatch.setattr(PorryTui, "run", lambda self, **kwargs: None)
    store = ApprovalStore(tmp_path / "approvals.json")

    assert run_tui(Settings(_env_file=None, model="mock"), approval_store=store) == 0

    assert captured["approval_store"] is store
    assert callable(captured["on_approval_notice"])


def test_run_tui_defaults_to_home_backed_store(monkeypatch, tmp_path):
    captured: dict = {}

    class _FakeRuntime:
        def close(self) -> None:
            return None

    def fake_build_runtime(settings, **kwargs):
        captured.update(kwargs)
        return _FakeRuntime()

    monkeypatch.setattr("porryagent_app.tui.build_runtime", fake_build_runtime)
    monkeypatch.setattr(PorryTui, "run", lambda self, **kwargs: None)

    assert run_tui(Settings(_env_file=None, model="mock")) == 0

    store = captured["approval_store"]
    assert isinstance(store, ApprovalStore)
    assert store.path == DEFAULT_APPROVALS_PATH


@pytest.mark.asyncio
async def test_approval_is_asked_when_store_misses(make_app, monkeypatch, tmp_path):
    asked: list[ApprovalRequest] = []

    def spy(self, request: ApprovalRequest) -> ApprovalDecision:
        asked.append(request)
        return DENY

    monkeypatch.setattr(ApprovalBridge, "request", spy)
    store = ApprovalStore(tmp_path / "approvals.json")
    provider = _ScriptedProvider(
        [
            _single_tool_reply("Bash", '{"command": "printf ok"}'),
            Message(role="assistant", content="完成"),
        ]
    )
    app, _ = make_app(provider, approval_store=store)
    async with app.run_test() as pilot:
        _type(app, "跑一条未授权命令")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: app.state == "idle" and len(provider.requests) == 2
        )
        await _wait_process_children(app, pilot, ".tool", 1)

        assert len(asked) == 1
        assert isinstance(asked[0], BashApprovalRequest)
        assert asked[0].command == "printf ok"
        assert all("已按长期授权放行" not in entry for entry in _entries(app))
        assert not store.path.exists()
