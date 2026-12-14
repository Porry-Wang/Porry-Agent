import asyncio
import json
import shlex
import subprocess
import sys
import threading
import time

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Collapsible, Static, TextArea

from porry_agent.command_runner import CommandRequest
from porry_agent.config import Settings
from porry_agent.messages import Message, ReasoningDelta, ToolCall, ToolCallNamed
from porry_agent.openai_provider import ProviderError
from porry_agent.runtime import build_runtime
from porry_agent.tools import ToolResult, ToolSpec
from porryagent_app.approval import DEFAULT_APPROVAL_TIMEOUT_SECONDS, ApprovalBridge
from porryagent_app.tui import (
    APPROVAL_TIMEOUT_NOTICE,
    CANCEL_NOTICE,
    EXIT_NOTICE,
    PorryTui,
    run_tui,
)
from porryagent_app.widgets import (
    ApprovalScreen,
    Composer,
    StatusBar,
    Transcript,
)

REQUEST = CommandRequest(argv=("git", "status"), cwd=".")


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
        on_text,
        on_progress=None,
        should_stop=None,
    ) -> Message:
        reply = self._next(messages)
        if reply.content:
            cut = max(1, len(reply.content) // 2)
            on_text(reply.content[:cut])
            on_text(reply.content[cut:])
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
        on_text,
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
        approval_timeout_seconds: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
    ):
        monkeypatch.setattr(
            "porry_agent.runtime.build_provider", lambda settings, specs: provider
        )
        settings = Settings(
            _env_file=None,
            model="mock",
            max_turns=max_turns,
            workspace_root=tmp_path,
        )
        app = PorryTui(settings, approval_timeout_seconds=approval_timeout_seconds)
        runtime = build_runtime(
            settings,
            confirm_command=app.command_approval_callback,
            should_stop=app.stop_signal,
        )
        app.attach_runtime(runtime)
        return app, runtime

    return factory


def _entries(app: PorryTui) -> list[str]:
    """对话区可见文本：折叠的工具结果在收起时只占标题这一行。"""
    rendered: list[str] = []
    for entry in app.query_one(Transcript).query(".entry"):
        if isinstance(entry, Collapsible):
            rendered.append(entry.title)
        else:
            rendered.append(entry.content.plain)
    return rendered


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


def _approval_tool(
    app: PorryTui, decisions: list[bool], request: CommandRequest = REQUEST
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
    outcome: list[bool] = []

    def run() -> None:
        outcome.append(bridge.request(REQUEST))

    thread = threading.Thread(target=run)
    thread.start()
    return thread, outcome


def test_approval_bridge_times_out_without_ui_confirmation():
    bridge = ApprovalBridge(timeout_seconds=0.05)
    thread, outcome = _start_bridge_request(bridge)
    thread.join(1)

    assert not thread.is_alive()
    assert outcome == [False]
    assert bridge.pending_ticket is None


def test_approval_bridge_requires_confirmation_and_matching_request_id():
    notified = threading.Event()
    bridge = ApprovalBridge(on_request=lambda _: notified.set())
    thread, outcome = _start_bridge_request(bridge)

    assert notified.wait(5)
    ticket = bridge.pending_ticket
    assert ticket is not None
    assert ticket.request_id
    assert bridge.resolve(True, request_id="stale-request") is False
    assert bridge.resolve(True, request_id=ticket.request_id) is False
    assert bridge.confirm(ticket.request_id) is True
    assert bridge.resolve(True, request_id=ticket.request_id) is True
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [True]


def test_approval_bridge_deny_can_resolve_before_confirmation():
    notified = threading.Event()
    bridge = ApprovalBridge(on_request=lambda _: notified.set())
    thread, outcome = _start_bridge_request(bridge)

    assert notified.wait(5)
    ticket = bridge.pending_ticket
    assert ticket is not None
    assert bridge.resolve(False, request_id=ticket.request_id) is True
    thread.join(5)

    assert not thread.is_alive()
    assert outcome == [False]


def test_approval_bridge_stale_id_cannot_deny_next_request():
    notified = threading.Event()
    bridge = ApprovalBridge(on_request=lambda _: notified.set())
    first, first_outcome = _start_bridge_request(bridge)
    assert notified.wait(5)
    first_ticket = bridge.pending_ticket
    assert first_ticket is not None
    assert bridge.confirm(first_ticket.request_id) is True
    assert bridge.resolve(True, request_id=first_ticket.request_id) is True
    first.join(5)
    assert first_outcome == [True]

    notified.clear()
    second, second_outcome = _start_bridge_request(bridge)
    assert notified.wait(5)
    second_ticket = bridge.pending_ticket
    assert second_ticket is not None
    assert bridge.resolve(False, request_id=first_ticket.request_id) is False
    second.join(0.1)
    assert second.is_alive()
    assert bridge.resolve(False, request_id=second_ticket.request_id) is True
    second.join(5)

    assert not second.is_alive()
    assert second_outcome == [False]


@pytest.mark.asyncio
async def test_startup_shows_model_and_idle_state(make_app):
    app, _ = make_app(_ScriptedProvider([]))
    async with app.run_test():
        bar = app.query_one(StatusBar).content.plain

        assert "模型：mock" in bar
        assert "状态：空闲" in bar
        assert app.state == "idle"
        assert "Enter 发送" in app.query_one("#shortcuts").content.plain
        assert "Ctrl+J 换行" in app.query_one("#shortcuts").content.plain
        assert "Ctrl+C 取消" in app.query_one("#shortcuts").content.plain
        assert app.query_one(Composer).query_one("#composer-input", TextArea).has_focus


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
async def test_send_streams_reply_into_single_entry(make_app):
    provider = _ScriptedProvider([Message(role="assistant", content="你好世界")])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "在吗")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app) == ["你：在吗", "助手：你好世界"]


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

        assert _entries(app) == ["你：第一行\n第二行", "助手：收到"]


@pytest.mark.asyncio
async def test_send_button_submits_task(make_app):
    provider = _ScriptedProvider([Message(role="assistant", content="收到")])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "按钮发送")
        await pilot.click("#composer-send")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app) == ["你：按钮发送", "助手：收到"]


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

        entries = _entries(app)
        assert entries[0] == "你：看看目录"
        assert entries[1].startswith('[tool] list_directory {"path": "."}')
        assert entries[2] == "助手：目录已列出"
        assert len(entries) == 3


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

        result = app.query_one(Transcript).query_one(Collapsible)
        assert result.collapsed is True
        assert result.title.startswith('[tool] read_file {"path": "notes.txt"} 共 ')
        assert "｜第 0 行内容" in result.title
        assert _entries(app) == [
            "你：读文件",
            result.title,
            "助手：读完了",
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

        assert _entries(app) == ["你：第一条", "助手：好的"]


@pytest.mark.asyncio
async def test_turn_failure_shows_error_and_keeps_history_clean(make_app):
    provider = _FailingProvider([])
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "会失败")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "idle" and provider.requests)

        assert _entries(app) == ["你：会失败", "[错误] 模型请求失败：连接失败"]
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
    decisions: list[bool] = []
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

        await pilot.click("#approval-allow")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert decisions == [True]
        assert "[tool] needs_approval {} 已处理" in _entries(app)


@pytest.mark.asyncio
async def test_approval_escape_denies(make_app):
    decisions: list[bool] = []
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

        assert decisions == [False]


@pytest.mark.asyncio
async def test_long_command_approval_is_quoted_scrollable_and_counted_down(make_app):
    long_request = CommandRequest(
        argv=(
            "python",
            "-c",
            "print('" + "x" * 600 + "')",
            "a b",
            'quote"value',
        ),
        cwd=".",
    )
    decisions: list[bool] = []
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
        expected = (
            subprocess.list2cmdline(long_request.argv)
            if sys.platform == "win32"
            else shlex.join(long_request.argv)
        )
        assert command == expected
        assert len(command) > 600
        assert "风险摘要" in screen.query_one("#approval-risk", Static).content.plain
        assert "剩余" in screen.query_one("#approval-countdown", Static).content.plain
        assert screen.query_one("#approval-preview").styles.max_height is not None

        await pilot.click("#approval-deny")
        await _wait_until(pilot, lambda: app.state == "idle")
        assert decisions == [False]


@pytest.mark.asyncio
async def test_approval_timeout_denies_and_returns_idle(make_app):
    decisions: list[bool] = []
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
    app, runtime = make_app(provider, approval_timeout_seconds=0.5)
    runtime.tools["needs_approval"] = _approval_tool(app, decisions)
    async with app.run_test() as pilot:
        _type(app, "等待审批超时")
        await pilot.press("enter")
        await _wait_until(pilot, lambda: app.state == "awaiting_approval")
        started_at = time.monotonic()

        await _wait_until(
            pilot,
            lambda: f"[提示] {APPROVAL_TIMEOUT_NOTICE}" in _entries(app),
            timeout=3,
        )
        await _wait_until(
            pilot,
            lambda: app.state == "idle" and not isinstance(app.screen, ApprovalScreen),
        )

        assert time.monotonic() - started_at < 2
        assert decisions == [False]
        assert provider.close_count == 0


@pytest.mark.asyncio
async def test_exit_during_approval_denies_and_closes(make_app):
    decisions: list[bool] = []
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

        assert decisions == [False]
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
async def test_ctrl_c_cancels_turn_and_allows_next_turn(make_app):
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
        await pilot.press("ctrl+c")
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
async def test_ctrl_c_during_approval_denies_and_returns_idle(make_app):
    decisions: list[bool] = []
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
        await _wait_until(pilot, lambda: app.state == "idle")

        assert decisions == [False]
        assert provider.close_count == 0
        assert f"[提示] {CANCEL_NOTICE}" in _entries(app)
        assert not any(entry.startswith("[错误]") for entry in _entries(app))


@pytest.mark.asyncio
async def test_ctrl_c_cancels_running_command(make_app, tmp_path):
    marker = tmp_path / "started"
    provider = _ScriptedProvider(
        [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="run_command",
                        arguments=json.dumps(
                            {
                                "command": [
                                    sys.executable,
                                    "-u",
                                    "-c",
                                    "import time; from pathlib import Path; "
                                    f"print('started', flush=True); "
                                    f"Path({str(marker)!r}).write_text('x'); "
                                    "time.sleep(30)",
                                ]
                            }
                        ),
                    )
                ],
            )
        ]
    )
    app, runtime = make_app(provider)
    runtime.settings.command_approval = "allow"
    async with app.run_test() as pilot:
        _type(app, "执行长命令")
        await pilot.press("enter")
        await _wait_until(pilot, marker.exists)
        started_at = time.monotonic()

        await pilot.press("ctrl+c")
        await _wait_until(pilot, lambda: app.state == "idle")

        assert time.monotonic() - started_at < 3
        assert any("status=stopped" in entry for entry in _entries(app))
        assert f"[提示] {CANCEL_NOTICE}" in _entries(app)
        assert not any(entry.startswith("[错误]") for entry in _entries(app))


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
    decisions: list[bool] = []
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

    assert decisions == [False]
    assert provider.close_count == 1


def test_run_tui_releases_runtime_when_run_raises(monkeypatch, tmp_path):
    provider = _ScriptedProvider([])
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, specs: provider
    )

    def boom_run(self):
        raise RuntimeError("模拟 app.run() 崩溃")

    monkeypatch.setattr(PorryTui, "run", boom_run)
    settings = Settings(_env_file=None, model="mock", workspace_root=tmp_path)

    with pytest.raises(RuntimeError):
        run_tui(settings)

    assert provider.close_count == 1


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
    decisions: list[bool] = []

    thread = threading.Thread(
        target=lambda: decisions.append(app.command_approval_callback(REQUEST))
    )
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert decisions == [False]


@pytest.mark.asyncio
async def test_activity_line_covers_request_wait(make_app):
    gate = threading.Event()
    provider = _ScriptedProvider([Message(role="assistant", content="好的")], gate=gate)
    app, _ = make_app(provider)
    async with app.run_test() as pilot:
        _type(app, "在吗")
        await pilot.press("enter")
        await _wait_until(
            pilot, lambda: any(e.startswith("请求中 · ") for e in _entries(app))
        )

        gate.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        await _wait_typing_drained(app, pilot)
        assert _entries(app) == ["你：在吗", "助手：好的"]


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
            lambda: any(e.startswith("执行 slow_probe · ") for e in _entries(app)),
        )

        released.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        await _wait_typing_drained(app, pilot)
        assert _entries(app)[-1] == "助手：完成"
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
            self, messages, *, on_text, on_progress=None, should_stop=None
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
            on_text("完成")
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
            pilot, lambda: any(e.startswith("思考中 · ") for e in _entries(app))
        )

        named.set()
        await _wait_until(
            pilot, lambda: any(e.startswith("准备 probe · ") for e in _entries(app))
        )

        assembling.set()
        await _wait_until(pilot, lambda: app.state == "idle")
        assert _entries(app)[-1] == "助手：完成"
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
            self, messages, *, on_text, on_progress=None, should_stop=None
        ):
            on_progress(ReasoningDelta(text="这段开头会被截掉" + "尾" * 30))
            first.wait(timeout=5)
            on_progress(ReasoningDelta(text="新"))
            second.wait(timeout=5)
            on_text("结论")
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
        assert _entries(app)[-1] == "助手：结论"
        assert len(app.query_one(Transcript).query(".activity")) == 0

        thinking = app.query_one(Transcript).query_one(Collapsible)
        assert thinking.collapsed is True
        assert (
            thinking.query_one(".reasoning-body", Static).content.plain
            == "这段开头会被截掉" + "尾" * 30 + "新"
        )
