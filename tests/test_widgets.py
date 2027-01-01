import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.pilot import Pilot
from textual.widgets import Button, Collapsible, Input, Markdown, Static, TextArea

from porry_agent.approval import (
    ApprovalDecision,
    ApprovalRequest,
    BashApprovalRequest,
    WriteApprovalRequest,
)
from porry_agent.tools import ToolResult
from porryagent_app.transcript_archive import TranscriptArchive
from porryagent_app.welcome import build_welcome_info
from porryagent_app.widgets import (
    ASSISTANT_MAX_CHARS_PER_TICK,
    FOLLOW_BOTTOM_TOLERANCE,
    MAX_ACTIVITY_DETAIL,
    MAX_ENTRY_BODY,
    MAX_TOOL_TITLE_ARGUMENT,
    MAX_TRANSCRIPT_ENTRIES,
    REASONING_PHASE,
    TRUNCATION_MARK,
    ApprovalScreen,
    AssistantEntry,
    Composer,
    StatusBar,
    Transcript,
    WelcomeBanner,
    _tail_window,
)

REQUEST = BashApprovalRequest(
    tool_name="Bash", command="git status", cwd="/workspace/project"
)
WRITE_REQUEST = WriteApprovalRequest(
    tool_name="write_file",
    target="hello.txt",
    cwd="/workspace/project",
    summary="新建 hello.txt，共 19 字节。",
    diff="--- /dev/null\n+++ hello.txt\n@@ -0,0 +1,2 @@\n+Hello World\n+second",
)


class _WidgetsHost(App):
    def __init__(
        self,
        *,
        workspace: str = "/tmp/ws",
        archive_path: Path | None = None,
    ) -> None:
        super().__init__()
        self._workspace = workspace
        self._archive_path = archive_path

    def compose(self) -> ComposeResult:
        yield StatusBar(model="mock", vendor=None, workspace=self._workspace)
        yield Transcript(archive_path=self._archive_path)
        yield Composer()

    def copy_text(self, text: str, *, label: str = "") -> None:
        self.copy_to_clipboard(text)


class _ApprovalHost(App):
    def __init__(
        self,
        request: ApprovalRequest = REQUEST,
        *,
        workspace_root: str = "/workspace/project",
        request_id: str = "",
        on_confirmed: Callable[[str], bool] | None = None,
        on_abandoned: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.result: object = None
        self._request = request
        self._workspace_root = workspace_root
        self._request_id = request_id
        self._on_confirmed = on_confirmed
        self._on_abandoned = on_abandoned

    def compose(self) -> ComposeResult:
        yield Button("打开", id="open")

    def on_mount(self) -> None:
        self.push_screen(
            ApprovalScreen(
                self._request,
                workspace_root=self._workspace_root,
                request_id=self._request_id,
                on_confirmed=self._on_confirmed,
                on_abandoned=self._on_abandoned,
            ),
            self._record,
        )

    def _record(self, result: object) -> None:
        self.result = result


def _entries(transcript: Transcript) -> list[str]:
    """条目可见文本：折叠条目收起时只有标题，展开后正文跟在标题行下面。"""
    rendered: list[str] = []
    for entry in transcript.query(".entry"):
        if isinstance(entry, AssistantEntry):
            rendered.append(entry.plain_text)
        elif isinstance(entry, Collapsible):
            if entry.collapsed:
                rendered.append(entry.title)
            else:
                body = entry.query_one(".entry-body", Static)
                rendered.append(f"{entry.title}\n{_plain(body)}")
        else:
            rendered.append(entry.content.plain)
    return rendered


def _tool_result(transcript: Transcript) -> Collapsible:
    return transcript.query_one(Collapsible)


def _records(transcript: Transcript) -> list[str]:
    """不含活动行的条目文本：活动行自带秒表，跨快照不可比。"""
    rendered: list[str] = []
    for entry in transcript.query(".entry"):
        if "activity" in entry.classes:
            continue
        if isinstance(entry, AssistantEntry):
            rendered.append(entry.plain_text)
        elif isinstance(entry, Collapsible):
            rendered.append(entry.title)
        else:
            rendered.append(entry.content.plain)
    return rendered


def _plain(widget: Static) -> str:
    content = widget.content
    return content if isinstance(content, str) else content.plain


async def _wait_process_children(
    transcript: Transcript, pilot: Pilot, selector: str, expected: int
) -> None:
    """过程组子条目在延迟刷新后才挂载，断言前先等其落位。"""
    for _ in range(30):
        if len(transcript.query(selector)) >= expected:
            return
        await pilot.pause(0.05)


def _rendered_lines(app: App) -> list[str]:
    return [strip.text.rstrip() for strip in app.screen._compositor.render_strips()]


@pytest.mark.asyncio
async def test_status_bar_shows_model_vendor_workspace_and_state():
    async with _WidgetsHost().run_test(size=(120, 24)) as pilot:
        bar = pilot.app.query_one(StatusBar)
        text = bar.content.plain
        assert "模型：mock" in text
        assert "默认厂商：未设置" in text
        assert "工作目录：/tmp/ws" in text
        assert "状态：空闲" in text
        assert text.index("状态：") < text.index("模型：") < text.index("工作目录：")

        bar.set_state("running", "运行中")
        assert "状态：运行中" in bar.content.plain


@pytest.mark.asyncio
async def test_status_bar_tracks_semantic_state_classes():
    async with _WidgetsHost().run_test() as pilot:
        bar = pilot.app.query_one(StatusBar)
        idle_color = bar.rich_style.color
        assert bar.has_class("state-idle")

        for state, label in (
            ("running", "运行中"),
            ("awaiting_approval", "等待审批"),
            ("cancelling", "正在取消"),
            ("exiting", "正在退出"),
            ("idle", "空闲"),
        ):
            bar.set_state(state, label)
            await pilot.pause()
            assert bar.has_class(f"state-{state.replace('_', '-')}")
            assert f"状态：{label}" in bar.content.plain
            assert len([name for name in bar.classes if name.startswith("state-")]) == 1

        assert bar.rich_style.color == idle_color


@pytest.mark.asyncio
async def test_status_bar_single_line_when_narrow():
    """窄终端只保留状态与模型，厂商和工作目录不参与展示。"""
    workspace = "/Users/porry/VibeCoding/AgentDevelop/PorryAgent"
    async with _WidgetsHost(workspace=workspace).run_test(size=(40, 24)) as pilot:
        bar = pilot.app.query_one(StatusBar)
        bar.set_state("running", "运行中")
        await pilot.pause()

        assert bar.content.plain == "状态：运行中｜模型：mock"
        assert bar.region.height == 1
        assert bar.render_line(0).text.strip() == "状态：运行中｜模型：mock"


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [60, 80])
async def test_status_bar_adds_vendor_at_medium_width(width):
    async with _WidgetsHost().run_test(size=(width, 24)) as pilot:
        bar = pilot.app.query_one(StatusBar)
        assert bar.content.plain == "状态：空闲｜模型：mock｜默认厂商：未设置"
        assert "工作目录" not in bar.content.plain


@pytest.mark.asyncio
async def test_activity_line_single_line_when_narrow():
    """活动行是瞬时信息：窄终端单行省略，不再挤掉对话区一行可视高度。"""
    async with _WidgetsHost().run_test(size=(40, 24)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("思考中", "considering a fairly long reasoning tail")
        await pilot.pause()

        activity = transcript.query_one(".activity", Static)
        assert activity.region.height == 1
        assert activity.render_line(0).text.startswith("▸ 思考中 · ")
        assert activity.render_line(0).text.endswith("…")


@pytest.mark.asyncio
async def test_transcript_keeps_markup_like_text_literal():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_assistant_message()
        transcript.append_assistant_text("[bold]你好[/bold]")
        transcript.end_assistant_message()
        await pilot.pause(0.5)

        assert _entries(transcript) == ["[bold]你好[/bold]"]


@pytest.mark.asyncio
async def test_assistant_markdown_stays_plain_while_streaming():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        source = "# 标题\n- 列表项\n`代码`"
        transcript.begin_assistant_message()
        transcript.append_assistant_text(source)
        await pilot.pause(0.8)

        entry = transcript.query_one(".assistant", AssistantEntry)
        assert entry.plain_text == f"{source}"
        assert list(entry.query(Markdown)) == []
        assert entry.query_one(".assistant-stream", Static).content.plain == source


@pytest.mark.asyncio
async def test_assistant_markdown_renders_structure_after_finish():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        source = (
            "# 标题\n\n"
            "- 第一项\n"
            "- 第二项\n\n"
            "`代码` 和 **重点**\n\n"
            "```text\n"
            "代码块\n"
            "```\n"
        )
        transcript.begin_assistant_message()
        transcript.append_assistant_text(source)
        entry = transcript.query_one(".assistant", AssistantEntry)

        transcript.end_assistant_message()
        await pilot.pause(0.8)

        assert entry.plain_text == f"{source}"
        markdown = entry.query_one(Markdown)
        assert markdown.source == source
        assert entry.query_one(Markdown.BLOCKS["h1"])
        assert entry.query_one(Markdown.BLOCKS["bullet_list_open"])
        assert entry.query_one(Markdown.BLOCKS["fence"])


@pytest.mark.asyncio
async def test_assistant_markdown_renders_table_without_truncating_cells():
    class AnsiHost(_WidgetsHost):
        theme = "ansi-dark"

    source = (
        "| 路径 | 内容 |\n"
        "|---|---|\n"
        "| VibeCoding/PlatformAI/ | 问题01-接口标准化、问题02-错误语义、"
        "问题03-性能SLA.md，README 提出平台 API 的“AI 友好化改造”目标 |\n"
    )
    async with AnsiHost().run_test(size=(120, 24)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_assistant_message()
        transcript.append_assistant_text(source)
        entry = transcript.query_one(".assistant", AssistantEntry)
        transcript.end_assistant_message()
        tables = []
        for _ in range(30):
            await pilot.pause(0.1)
            tables = entry.query(Markdown.BLOCKS["table_open"])
            if tables:
                break

        assert tables
        lines = []
        for _ in range(30):
            await pilot.pause(0.1)
            lines = _rendered_lines(pilot.app)
            if any("┌" in line for line in lines):
                break
        assert any("┌" in line for line in lines)
        assert any("问题03-性能SLA.md" in line for line in lines)
        assert not any("|---|---|" in line for line in lines)


@pytest.mark.asyncio
async def test_assistant_finalize_swaps_without_empty_frame():
    source = "\n\n".join(
        f"## 小节 {i}\n\n这是一段中文说明。\n\n"
        f"| A | B |\n| --- | --- |\n| {i} | 值 |\n\n"
        f"```python\nprint({i})\n```"
        for i in range(4)
    )
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_turn()
        transcript.add_user_message("给我长回答")
        transcript.append_assistant_text(source)
        entry = transcript.query_one(".assistant", AssistantEntry)
        transcript.end_assistant_message()
        await pilot.pause()
        assert entry.region.height > 0

        heights = []
        for _ in range(600):
            await pilot.pause(0.01)
            heights.append(entry.region.height)
            if entry._markdown_widget is not None and not entry._stream_widget.display:
                break
        assert min(heights) > 0
        assert entry._markdown_widget.display is True


@pytest.mark.asyncio
async def test_assistant_finalize_scrolls_to_bottom():
    source = "\n\n".join(
        f"## 小节 {i}\n\n这是一段中文说明。\n\n"
        f"| A | B |\n| --- | --- |\n| {i} | 值 |\n\n"
        f"```python\nprint({i})\n```"
        for i in range(4)
    )
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_turn()
        transcript.add_user_message("给我长回答")
        transcript.append_assistant_text(source)
        transcript.end_assistant_message()
        for _ in range(600):
            await pilot.pause(0.01)
            if transcript._assistant is None:
                break
        for _ in range(10):
            await pilot.pause()

        assert transcript._follow_output is True
        assert transcript.max_scroll_y > 0
        assert transcript.max_scroll_y - transcript.scroll_y <= FOLLOW_BOTTOM_TOLERANCE


@pytest.mark.asyncio
async def test_failed_assistant_keeps_partial_markdown_literal():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("# 半截标题\n`未闭合")
        transcript.fail_assistant_message()
        await pilot.pause()

        entry = transcript.query_one(".assistant.incomplete", AssistantEntry)
        assert entry.plain_text == "（未完成）# 半截标题\n`未闭合"
        assert list(entry.query(Markdown)) == []


@pytest.mark.asyncio
async def test_tool_result_renders_diff_without_changing_text():
    diff = "@@ -1 +1 @@\n-old\n+new\n context\n"
    arguments = '{"path": "a.py"}'
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_call("apply_patch", arguments)
        transcript.add_tool_result(diff)
        await pilot.pause()

        entry = _tool_result(transcript)
        entry.collapsed = False
        await pilot.pause()
        body = entry.query_one(".entry-body", Static).content
        prefix = f"参数：{arguments}\n\n结果：\n"
        assert body.plain == f"{prefix}{diff}"
        deleted = body.get_style_at_offset(
            pilot.app.console, len(prefix) + len("@@ -1 +1 @@\n")
        )
        assert deleted.bold is True
        assert deleted.color.name == "red"
        added = body.get_style_at_offset(
            pilot.app.console, len(prefix) + len("@@ -1 +1 @@\n-old\n")
        )
        assert added.bold is True
        assert added.color.name == "green"


@pytest.mark.asyncio
async def test_plain_tool_output_is_not_rendered_as_diff():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_result("- 普通文本\n+ 普通文本")
        await pilot.pause()

        entry = _tool_result(transcript)
        entry.collapsed = False
        await pilot.pause()
        body = entry.query_one(".entry-body", Static).content
        assert body.plain == "- 普通文本\n+ 普通文本"
        assert body.spans == []


@pytest.mark.asyncio
async def test_entry_prefixes_are_bold_without_changing_body_text():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_user_message("[bold]用户原文[/bold]")
        transcript.begin_assistant_message()
        transcript.append_assistant_text("助手正文")
        transcript.end_assistant_message()
        transcript.add_error("错误正文")
        transcript.add_notice("提示正文")
        await pilot.pause()

        expected = {
            "user": ("> ", "[bold]用户原文[/bold]"),
            "error": ("[错误]", " 错误正文"),
            "notice": ("[提示]", " 提示正文"),
        }
        for kind, (prefix, body) in expected.items():
            entry = transcript.query_one(f".{kind}")
            content = entry.content
            assert content.plain == f"{prefix}{body}"
            assert content.get_style_at_offset(pilot.app.console, 0).bold is True
            assert (
                content.get_style_at_offset(pilot.app.console, len(prefix)).bold
                is not True
            )

        assistant = transcript.query_one(".assistant", AssistantEntry)
        assert assistant.plain_text == "助手正文"
        prefix_widget = assistant.query_one(".assistant-prefix", Static)
        assert prefix_widget.display is False


@pytest.mark.asyncio
async def test_semantic_entry_styles_do_not_rely_on_color_alone():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_user_message("用户消息")
        transcript.begin_assistant_message()
        transcript.append_assistant_text("助手消息")
        transcript.end_assistant_message()
        transcript.add_error("错误消息")
        transcript.add_notice("提示消息")
        transcript.add_tool_result("成功", result=ToolResult(ok=True, content="成功"))
        transcript.add_tool_result(
            "失败", result=ToolResult(ok=False, content="失败", error_type="io_error")
        )
        await pilot.pause()

        user = transcript.query_one(".user", Static)
        assistant = transcript.query_one(".assistant", AssistantEntry)
        error = transcript.query_one(".error", Static)
        notice = transcript.query_one(".notice", Static)
        success = transcript.query_one(".tool-success")
        failure = transcript.query_one(".tool-error")

        assert user.styles.background != notice.styles.background
        assert user.styles.margin.top == 1
        assert user.styles.margin.bottom == 1
        assert assistant.styles.border_left[0] == "solid"
        assert assistant.styles.padding.left == 1
        assert assistant.styles.margin.top == 0
        assert assistant.styles.margin.bottom == 0
        assert error.rich_style.color != notice.rich_style.color
        assert success.rich_style.color != failure.rich_style.color
        assert success.query_one("CollapsibleTitle").styles.color != failure.query_one(
            "CollapsibleTitle"
        ).styles.color
        assert _entries(transcript)[:4] == [
            "> 用户消息",
            "助手消息",
            "[错误] 错误消息",
            "[提示] 提示消息",
        ]


@pytest.mark.asyncio
async def test_reasoning_and_tool_entries_are_visually_distinct_from_assistant():
    class AnsiHost(_WidgetsHost):
        theme = "ansi-dark"

    async with AnsiHost().run_test(size=(100, 30)) as pilot:
        app = pilot.app
        transcript = app.query_one(Transcript)
        transcript.add_user_message("问题")
        transcript.append_reasoning("先想一想")
        transcript.clear_activity()
        transcript.add_tool_call("read_file", '{"path": "a.py"}')
        transcript.add_tool_result(
            "文件中内容", result=ToolResult(ok=True, content="文件中内容")
        )
        transcript.add_tool_result(
            "独立结果", result=ToolResult(ok=True, content="独立结果")
        )
        transcript.begin_assistant_message()
        transcript.append_assistant_text("最终回答")
        transcript.end_assistant_message()
        await pilot.pause(0.8)

        reasoning = transcript.query_one(".reasoning", Collapsible)
        tool = transcript.query_one(".tool", Collapsible)
        standalone = transcript.query_one(".tool-result", Collapsible)
        assistant = transcript.query_one(".assistant", AssistantEntry)
        reasoning.collapsed = False
        tool.collapsed = False
        await pilot.pause(0.8)

        assert assistant.styles.border_left[0] == "solid"
        assert assistant.styles.border_left[1].ansi == 2
        assert assistant.styles.padding.left == 1
        assert reasoning.query_one("CollapsibleTitle").styles.color.ansi == 8
        assert tool.query_one("CollapsibleTitle").styles.color.ansi == 2
        assert standalone.query_one("CollapsibleTitle").styles.color.ansi == 2

        strips = app.screen._compositor.render_strips()

        def line_colors(text: str) -> set[int | None]:
            strip = next(strip for strip in strips if strip.text.rstrip() == text)
            return {
                segment.style.color.number
                for segment in strip._segments
                if segment.text.strip() and segment.text.strip() != "│"
            }

        assert line_colors("   先想一想") == {8}
        assert line_colors('   参数：{"path": "a.py"}') == {8}
        assert line_colors("   文件中内容") == {8}
        assert line_colors(" │ 最终回答") == {None}
        assert any("[思考]" in strip.text for strip in strips)
        assert any("[工具] read_file" in strip.text for strip in strips)
        assert any("[结果] [成功] 独立结果" in strip.text for strip in strips)


@pytest.mark.asyncio
async def test_transcript_preserves_reading_position_and_offers_follow_button():
    async with _WidgetsHost().run_test(size=(80, 16)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        for index in range(60):
            transcript.add_notice(f"历史消息 {index}")
        await pilot.pause()
        transcript.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        assert transcript.scroll_y > 0

        transcript.focus()
        await pilot.press("up")
        await pilot.pause(0.3)
        button = transcript.query_one("#transcript-follow", Button)
        bar = transcript.query_one("#transcript-follow-bar")
        assert transcript._follow_output is False
        assert button.display is True
        assert bar.display is True
        assert button.label.plain == "↓"
        assert button.styles.border_top[0] == ""
        assert button.styles.border_bottom[0] == ""
        assert button.styles.border_left[0] == ""
        assert button.styles.border_right[0] == ""
        assert button.styles.background.a == 0
        button_center = button.region.x + button.region.width / 2
        bar_center = bar.region.x + bar.region.width / 2
        assert abs(button_center - bar_center) <= 0.5
        paused_y = transcript.scroll_y
        assert paused_y < transcript.max_scroll_y

        transcript.add_notice("用户上滚时收到的新消息")
        await pilot.pause()
        assert transcript.scroll_y == paused_y
        assert transcript._follow_output is False

        await pilot.click("#transcript-follow")
        await pilot.pause()
        assert transcript._follow_output is True
        assert button.display is False
        assert bar.display is False
        assert transcript.scroll_y == transcript.max_scroll_y

        transcript.add_notice("恢复跟随后收到的新消息")
        await pilot.pause()
        assert transcript.scroll_y == transcript.max_scroll_y


@pytest.mark.asyncio
async def test_transcript_streaming_does_not_move_paused_reader():
    async with _WidgetsHost().run_test(size=(80, 16)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        for index in range(60):
            transcript.add_notice(f"历史消息 {index}")
        await pilot.pause()
        transcript.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        transcript.scroll_to(y=0, animate=False, immediate=True)
        await pilot.pause()
        paused_y = transcript.scroll_y

        transcript.append_assistant_text("继续输出" * 80)
        await pilot.pause(0.2)

        assert transcript.scroll_y == paused_y
        assert transcript._follow_output is False


@pytest.mark.asyncio
async def test_transcript_streams_fragments_into_one_entry():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_user_message("在吗")
        transcript.begin_assistant_message()
        transcript.append_assistant_text("你")
        transcript.append_assistant_text("好")
        transcript.end_assistant_message()
        transcript.add_error("出错了")

        assert _entries(transcript) == ["> 在吗", "你好", "[错误] 出错了"]


@pytest.mark.asyncio
async def test_transcript_append_without_begin_starts_entry():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("直接来")

        assert _entries(transcript) == ["直接来"]


@pytest.mark.asyncio
async def test_assistant_first_fragment_paints_at_once_then_batches():
    """第一段立刻上屏，后续片段攒到节拍再画，不是一片一帧。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("开头")
        assert _entries(transcript) == ["开头"]

        transcript.append_assistant_text("第二段")
        assert transcript._assistant_pending == "第二段"
        assert transcript._assistant_timer is not None
        assert _entries(transcript) == ["开头"]

        await pilot.pause(0.15)
        assert _entries(transcript) == ["开头第二段"]
        assert transcript._assistant_pending == ""


@pytest.mark.asyncio
async def test_assistant_types_a_few_chars_per_beat():
    """每拍只出几个字，积压留给后续节拍，不是一次全上屏。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("一二三四五六七八九十")
        assert _entries(transcript) == ["一二三"]
        assert transcript._assistant_pending == "四五六七八九十"

        await pilot.pause(0.3)
        assert _entries(transcript) == ["一二三四五六七八九十"]
        assert transcript._assistant_timer is None


@pytest.mark.asyncio
async def test_backlog_types_at_fast_forward_cap():
    """积压够大时每拍按上限出字，显示速率不再无限跟随到达速率。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("开" * 2)
        transcript.append_assistant_text("字" * 200)
        await pilot.pause(0.06)
        typed = len(transcript._assistant_text) - 2
        assert typed <= ASSISTANT_MAX_CHARS_PER_TICK * 2


@pytest.mark.asyncio
async def test_end_assistant_keeps_typing_and_new_entry_forces_settle():
    """本轮结束不掐掉打字，新条目挂载前必须把上一条定稿。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("开头")
        transcript.append_assistant_text("后面还有一长串没打完的字")
        transcript.end_assistant_message()

        assert transcript._assistant_closed is True
        assert transcript._assistant_pending
        assert transcript._assistant_timer is not None

        transcript.add_tool_call("read_file", "{}")
        await pilot.pause(0.3)
        assert transcript._assistant_timer is None
        assert transcript._assistant_pending == ""
        assert _entries(transcript) == [
            "开头后面还有一长串没打完的字",
            "[工具] read_file {}",
        ]


@pytest.mark.asyncio
async def test_append_after_end_starts_new_entry_after_settling_old():
    """收尾后再来的片段属于新条目，上一条先定稿，顺序不串行污染。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("甲")
        transcript.append_assistant_text("乙丙丁")
        transcript.end_assistant_message()
        await pilot.pause(0.3)
        transcript.append_assistant_text("新一轮")
        await pilot.pause(0.3)

        assert _entries(transcript) == ["甲乙丙丁", "新一轮"]


@pytest.mark.asyncio
async def test_transcript_drops_empty_assistant_entry():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_assistant_message()
        transcript.end_assistant_message()
        await pilot.pause()

        assert _entries(transcript) == []


@pytest.mark.asyncio
async def test_failed_assistant_marks_partial_output_incomplete():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        partial = "未完成内容" * 40
        transcript.append_assistant_text(partial)
        assert transcript._assistant_pending

        transcript.fail_assistant_message()
        await pilot.pause()

        entry = transcript.query_one(".assistant", AssistantEntry)
        assert entry.plain_text == f"（未完成）{partial}"
        prefix_widget = entry.query_one(".assistant-prefix", Static)
        assert prefix_widget.display is True
        prefix = prefix_widget.content
        assert prefix.plain == "（未完成）"
        assert prefix.get_style_at_offset(pilot.app.console, 0).bold is True
        assert list(entry.query(Markdown)) == []
        assert "incomplete" in entry.classes
        assert entry.styles.border_left[0] == "solid"
        assert entry.styles.border_left[1] == entry.styles.color
        assert transcript._assistant_timer is None
        assert transcript._assistant_pending == ""

        transcript.append_assistant_text("新的回答")
        transcript.end_assistant_message()
        await pilot.pause(0.3)

        assert _entries(transcript) == [
            f"（未完成）{partial}",
            "新的回答",
        ]
        assert "incomplete" not in list(transcript.query(".assistant"))[-1].classes


@pytest.mark.asyncio
async def test_transcript_closes_assistant_before_new_entries():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("我先看看目录")
        transcript.add_tool_call("list_directory", '{"path": "."}')
        transcript.add_tool_result("a.py")
        transcript.append_assistant_text("目录已列出")
        await pilot.pause(0.3)

        assert _entries(transcript) == [
            "我先看看目录",
            '[工具] list_directory {"path": "."} a.py',
            "目录已列出",
        ]


@pytest.mark.asyncio
async def test_transcript_drops_empty_assistant_before_new_entry():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_assistant_message()
        transcript.add_tool_call("read_file", "{}")
        await pilot.pause()

        assert _entries(transcript) == ["[工具] read_file {}"]


@pytest.mark.asyncio
async def test_transcript_clips_title_but_keeps_full_tool_output():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        full_output = "y" * (MAX_ENTRY_BODY + 100)
        transcript.add_tool_call("apply_patch", "x" * (MAX_TOOL_TITLE_ARGUMENT + 100))
        transcript.add_tool_result(full_output)

        entry = _tool_result(transcript)
        assert entry.title.startswith("[工具] apply_patch ")
        assert entry.title.endswith(TRUNCATION_MARK)
        assert f"共 1 行 {len(full_output)} 字｜" in entry.title

        entry.collapsed = False
        await pilot.pause()
        body = entry.query_one(".entry-body", Static).content.plain
        assert body.startswith("参数：xxx")
        assert body.endswith(full_output)
        assert len(body) > MAX_ENTRY_BODY


@pytest.mark.asyncio
async def test_transcript_keeps_short_tool_output_intact():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_call("read_file", '{"path": "a.txt"}')
        transcript.add_tool_result("hello")

        assert _entries(transcript) == [
            '[工具] read_file {"path": "a.txt"} hello',
        ]
        assert _tool_result(transcript).collapsed is True


@pytest.mark.asyncio
async def test_tool_result_fills_call_entry_in_place():
    """一次调用一条：回执补进调用条目，不新增条目、不重建实例。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_call("read_file", '{"path": "a.py"}')
        await pilot.pause()
        entry = transcript.query_one(Collapsible)
        assert entry.title == '[工具] read_file {"path": "a.py"}'
        assert entry.collapsed is True

        transcript.add_tool_result("共 12 行命中")
        await pilot.pause()

        assert transcript.query_one(Collapsible) is entry
        assert entry.title == '[工具] read_file {"path": "a.py"} 共 12 行命中'
        assert entry.collapsed is True
        assert _records(transcript) == [entry.title]


@pytest.mark.asyncio
async def test_tool_result_collapses_full_output_behind_size_title():
    """多行回执默认只占一行，展开后能读到未裁剪的全文。"""
    full_output = "\n".join(f"第 {index} 行内容" for index in range(200))
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_result(full_output)
        await pilot.pause()

        result = _tool_result(transcript)
        assert result.collapsed is True
        assert result.title == f"[结果] 共 200 行 {len(full_output)} 字｜第 0 行内容"
        assert _entries(transcript) == [result.title]

        result.collapsed = False
        await pilot.pause()

        assert _entries(transcript) == [f"{result.title}\n{full_output}"]


@pytest.mark.asyncio
async def test_structured_tool_result_shows_status_and_output_action(monkeypatch):
    opened: list[str] = []
    async with _WidgetsHost().run_test() as pilot:
        monkeypatch.setattr(pilot.app, "open_url", opened.append)
        transcript = pilot.app.query_one(Transcript)
        result = ToolResult(
            ok=False,
            content="命令超时，令牌 sk-test-123456789",
            error_type="command_timeout",
            truncated=True,
            output_path="/tmp/command-output.txt",
        )
        transcript.add_tool_call("run_command", '{"command": "sleep 10"}')
        transcript.add_tool_result(result.content, result=result)

        entry = _tool_result(transcript)
        assert "[超时｜command_timeout｜已截断]" in entry.title
        assert "sk-test-123456789" not in entry.title

        entry.collapsed = False
        await pilot.pause()
        body = entry.query_one(".entry-body", Static).content.plain
        assert "命令超时，令牌 [已脱敏]" in body
        assert "sk-test-123456789" not in body
        assert not entry.query(".copy-tool-result")

        entry.query_one(".open-tool-output", Button).press()
        await pilot.pause()
        assert opened == ["file:///tmp/command-output.txt"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ok", "error_type", "expected_class"),
    [
        (True, None, "tool-success"),
        (False, "io_error", "tool-error"),
        (False, "command_timeout", "tool-timeout"),
    ],
)
async def test_tool_result_sets_semantic_state_class(ok, error_type, expected_class):
    result = ToolResult(ok=ok, content="结果", error_type=error_type)
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_call("probe", "{}")
        transcript.add_tool_result(result.content, result=result)
        transcript.add_tool_result("单独结果", result=result)
        await pilot.pause()

        entries = list(transcript.query(Collapsible))
        assert len(entries) == 2
        for entry in entries:
            state_classes = {
                name
                for name in entry.classes
                if name in {"tool-success", "tool-error", "tool-timeout"}
            }
            assert state_classes == {expected_class}


@pytest.mark.asyncio
async def test_tool_result_empty_output_title_and_expandable():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_result("   \n  ")
        await pilot.pause()

        result = _tool_result(transcript)
        assert result.title == "[结果] （空）"
        result.collapsed = False
        await pilot.pause()
        assert _entries(transcript) == ["[结果] （空）\n   \n  "]


def test_tail_window_prefers_word_boundary():
    assert _tail_window("alpha beta gamma delta", 10) == "delta"
    assert (
        _tail_window("I need to check the repository structure first", 30)
        == "the repository structure first"
    )


def test_tail_window_hard_cuts_without_word_boundary():
    """中日韩不按空格分词、超长单词退无可退：这两种情况保留末尾硬截。"""
    chinese = "先看目录结构再决定改哪个文件最后确认一遍"
    assert _tail_window(chinese, 10) == chinese[-10:]
    token = "prefix supercalifragilisticexpialidocious"
    assert _tail_window(token, 10) == token[-10:]
    assert _tail_window("short", 10) == "short"


@pytest.mark.asyncio
async def test_reasoning_tail_keeps_words_intact():
    """流式片段可以在词中间断开：拼接与尾窗都不能粘连单词或留下半截词。"""
    fragments = ["I need to check the repos", "itory structure before ", "editing"]
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        for fragment in fragments:
            transcript.append_reasoning(fragment)
        await pilot.pause(0.8)

        full = "".join(fragments)
        tail = transcript._reasoning_tail
        assert transcript._reasoning_text == full
        assert tail == "structure before editing"
        assert len(tail) <= MAX_ACTIVITY_DETAIL
        assert _entries(transcript)[-1].endswith(f"｜{tail}")


@pytest.mark.asyncio
async def test_reasoning_tail_does_not_insert_space_inside_split_word():
    """跨片段单词按原文拼接，展示尾窗不能擅自插入空格。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_reasoning("repo")
        transcript.append_reasoning("sitory")
        await pilot.pause(0.8)

        assert transcript._reasoning_text == "repository"
        assert transcript._reasoning_tail == "repository"
        assert _entries(transcript)[-1].endswith("｜repository")


@pytest.mark.asyncio
async def test_reasoning_full_text_collapses_when_phase_ends():
    """思考全文不留尾窗：挂进度条目或切阶段时折成一条，展开能读到拼接后的原文。"""
    fragments = ["先看目录结构，", "再决定", "改哪个文件。\n最后一行的结论"]
    full_text = "".join(fragments)
    tail = "先看目录结构，再决定改哪个文件。 最后一行的结论"
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        for fragment in fragments:
            transcript.append_reasoning(fragment)
        assert transcript._reasoning_text == full_text

        await pilot.pause(0.8)
        assert any(e.endswith(tail) for e in _entries(transcript))

        transcript.add_tool_call("read_file", "{}")
        await pilot.pause()

        thinking = transcript.query_one(Collapsible)
        assert thinking.collapsed is True
        expected_title = (
            f"[思考] 共 2 行 {len(full_text)} 字｜先看目录结构，再决定改哪个文件。"
        )
        assert thinking.title == expected_title
        assert _entries(transcript)[:2] == [
            thinking.title,
            "[工具] read_file {}",
        ]
        assert _entries(transcript)[-1].startswith("▸ " + REASONING_PHASE + " · ")
        assert transcript.query(".entry")[-1] is transcript._activity

        transcript.set_activity("执行 read_file")
        await pilot.pause()
        assert list(transcript.query(Collapsible)) == [
            thinking,
            transcript._pending_tool,
        ]
        assert transcript.query(".entry")[-1] is transcript._activity

        thinking.collapsed = False
        await pilot.pause()
        assert _entries(transcript)[:2] == [
            f"{thinking.title}\n{full_text}",
            "[工具] read_file {}",
        ]


@pytest.mark.asyncio
async def test_collapsed_reasoning_expands_and_collapses_on_title_click():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_user_message("问题")
        transcript.append_reasoning("先想清楚再回答。")
        transcript.clear_activity()
        await pilot.pause()

        thinking = transcript.query_one(".reasoning", Collapsible)
        assert thinking.collapsed is True

        assert await pilot.click("CollapsibleTitle")
        await pilot.pause()
        assert thinking.collapsed is False
        assert "先想清楚再回答。" in _entries(transcript)[-1]

        assert await pilot.click("CollapsibleTitle")
        await pilot.pause()
        assert thinking.collapsed is True


@pytest.mark.asyncio
async def test_reasoning_folds_on_phase_change_without_entry():
    """没有新条目也要折：阶段直接切走时思考全文同样定稿上屏。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_reasoning("先想清楚要改哪一处，再动手。")
        await pilot.pause()
        assert list(transcript.query(Collapsible)) == []

        transcript.set_activity("请求中")
        await pilot.pause()

        thinking = transcript.query_one(Collapsible)
        assert thinking.title.startswith("[思考] 先想清楚要改哪一处，再动手。")
        assert transcript.query(".entry")[-1] is transcript._activity
        assert _entries(transcript)[-1].startswith("▸ 请求中 · ")


@pytest.mark.asyncio
async def test_reasoning_phase_enter_and_exit_add_no_extra_entries():
    """进出思考阶段各只按阶段折一条：进入不产生条目，退出不重复、不留空条目。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_tool_call("read_file", "{}")
        await pilot.pause()
        baseline = _records(transcript)

        transcript.append_reasoning("先看结构。")
        await pilot.pause()
        assert _records(transcript) == baseline

        transcript.set_activity(REASONING_PHASE, "先看结构。")
        await pilot.pause()
        assert _records(transcript) == baseline

        transcript.set_activity("请求中")
        await pilot.pause()
        assert len(_records(transcript)) == len(baseline) + 1
        assert _records(transcript)[-1].startswith("[思考] 先看结构。")

        transcript.set_activity("请求中")
        await pilot.pause()
        assert len(_records(transcript)) == len(baseline) + 1

        transcript.append_reasoning("再想一下。")
        transcript.set_activity("执行 read_file")
        await pilot.pause()
        titles = [t for t in _records(transcript) if t.startswith("[思考]")]
        assert len(titles) == 2
        assert not any("（空）" in title for title in titles)


@pytest.mark.asyncio
async def test_empty_reasoning_produces_no_entry():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("思考中", "只有阶段没有文本")
        transcript.clear_activity()
        await pilot.pause()

        assert list(transcript.query(Collapsible)) == []
        assert _entries(transcript) == []


@pytest.mark.asyncio
async def test_transcript_archives_old_entries_and_redacts_secrets(tmp_path):
    archive_path = tmp_path / "transcript.jsonl"
    async with _WidgetsHost(archive_path=archive_path).run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        for index in range(MAX_TRANSCRIPT_ENTRIES + 5):
            suffix = " sk-test-123456789" if index == 0 else ""
            transcript.add_user_message(f"消息 {index}{suffix}")
        await pilot.pause()

        assert len(transcript._entries) == MAX_TRANSCRIPT_ENTRIES
        records = [
            json.loads(line)
            for line in archive_path.read_text(encoding="utf-8").splitlines()
        ]
        assert [record["body"] for record in records] == [
            "> 消息 0 [已脱敏]",
            *[f"> 消息 {index}" for index in range(1, 5)],
        ]
        assert "[已脱敏]" in records[0]["body"]
        assert "sk-test-123456789" not in archive_path.read_text(encoding="utf-8")
        assert transcript._archived_count == 5
        assert _entries(transcript)[0] == "> 消息 5"
        notice = transcript.query_one("#transcript-archive", Static)
        assert notice.display is True
        assert "已归档 5 条较早记录" in notice.content.plain


@pytest.mark.asyncio
async def test_transcript_archives_assistant_markdown_source(tmp_path):
    archive_path = tmp_path / "transcript.jsonl"
    source = "# 标题\n\n- 第一项\n\n`代码`\n"
    async with _WidgetsHost(archive_path=archive_path).run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text(source)
        transcript.end_assistant_message()
        await pilot.pause(0.2)

        for index in range(MAX_TRANSCRIPT_ENTRIES):
            transcript.add_notice(f"新提示 {index}")
        await pilot.pause()

        records = [
            json.loads(line)
            for line in archive_path.read_text(encoding="utf-8").splitlines()
        ]
        assert records[0]["kind"] == "assistant"
        assert records[0]["body"] == f"{source}"


@pytest.mark.asyncio
async def test_transcript_protects_current_assistant_and_pending_tool(tmp_path):
    archive_path = tmp_path / "transcript.jsonl"
    async with _WidgetsHost(archive_path=archive_path).run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        for index in range(MAX_TRANSCRIPT_ENTRIES):
            transcript.add_user_message(f"消息 {index}")
        await pilot.pause()

        transcript.append_assistant_text("当前回答")
        assistant = transcript._assistant
        transcript.add_tool_call("read_file", "{}")
        for index in range(5):
            transcript.add_notice(f"新提示 {index}")
        await pilot.pause()

        assert len(transcript._entries) == MAX_TRANSCRIPT_ENTRIES
        assert assistant in transcript._entries
        assert transcript._pending_tool in transcript._entries
        assert assistant.plain_text == "当前回答"
        assert _entries(transcript)[-1] == "[提示] 新提示 4"


@pytest.mark.asyncio
async def test_assistant_streaming_reuses_fragments_and_rich_text():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.append_assistant_text("开头")
        rendered = transcript._assistant.stream_text
        entry = transcript._assistant

        transcript.append_assistant_text("后续内容")
        await pilot.pause(0.2)

        assert transcript._assistant.stream_text is rendered
        assert entry.stream_text is rendered
        assert "".join(transcript._assistant_fragments) == "开头后续内容"
        assert entry.plain_text == "开头后续内容"


def test_transcript_archive_rotates_and_keeps_backups(tmp_path):
    path = tmp_path / "transcript.jsonl"
    archive = TranscriptArchive(path, max_bytes=1, backup_count=2)
    for index in range(3):
        archive.append([{"kind": "notice", "title": "", "body": str(index)}])

    assert json.loads(path.read_text())["body"] == "2"
    assert json.loads((tmp_path / "transcript.jsonl.1").read_text())["body"] == "1"
    assert json.loads((tmp_path / "transcript.jsonl.2").read_text())["body"] == "0"


@pytest.mark.asyncio
async def test_composer_consume_input_text_returns_and_clears():
    async with _WidgetsHost().run_test() as pilot:
        composer = pilot.app.query_one(Composer)
        composer.query_one("#composer-input", TextArea).load_text("第一行\n第二行")

        assert composer.text == "第一行\n第二行"
        assert composer.consume_input_text() == "第一行\n第二行"
        assert composer.text == ""


@pytest.mark.asyncio
async def test_composer_set_and_clear_input_text():
    async with _WidgetsHost().run_test() as pilot:
        composer = pilot.app.query_one(Composer)
        composer.set_input_text("第一行\n第二行")
        assert composer.text == "第一行\n第二行"

        composer.clear_input()
        assert composer.text == ""


@pytest.mark.asyncio
async def test_composer_has_no_send_button_and_enter_posts_submitted():
    submitted: list[Composer.Submitted] = []

    class Host(_WidgetsHost):
        def on_composer_submitted(self, event: Composer.Submitted) -> None:
            submitted.append(event)

    async with Host().run_test() as pilot:
        composer = pilot.app.query_one(Composer)
        assert len(composer.query("#composer-send")) == 0
        area = composer.query_one("#composer-input", TextArea)
        area.focus()
        area.load_text("按钮发送")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

    assert len(submitted) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("width", "expected_height"), [(40, 3), (60, 5), (120, 5)])
async def test_composer_height_follows_terminal_width(width, expected_height):
    async with _WidgetsHost().run_test(size=(width, 24)) as pilot:
        composer = pilot.app.query_one(Composer)
        await pilot.pause()
        assert (
            composer.query_one("#composer-input", TextArea).styles.height.value
            == expected_height
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [40, 120])
async def test_approval_dialog_docks_to_bottom_at_full_width(width):
    async with _ApprovalHost().run_test(size=(width, 24)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        dialog = screen.query_one("#approval-dialog")
        assert dialog.region.x == 1
        assert dialog.region.width == width - 2
        assert dialog.region.bottom == screen.size.height
        assert screen.query_one("#approval-tool").region.y == dialog.region.y


@pytest.mark.asyncio
async def test_approval_screen_shows_english_skeleton():
    async with _ApprovalHost().run_test() as pilot:
        await pilot.pause()
        screen = pilot.app.screen

        assert _plain(screen.query_one("#approval-tool", Static)) == "Tool: Bash"
        assert (
            screen.query_one("#approval-command", Static).content.plain
            == "Command: git status"
        )
        assert (
            _plain(screen.query_one("#approval-question", Static))
            == "Allow this command to run?"
        )
        assert len(screen.query("#approval-header")) == 0
        assert len(screen.query("#approval-rule")) == 0
        assert [_plain(widget) for widget in screen.query("#approval-options Static")] == [
            "  ❯ 1. Allow once",
            "    2. Always allow this exact command for future sessions [user]",
            "    3. Reject and type something",
            "    4. No",
        ]


@pytest.mark.asyncio
async def test_approval_screen_hides_cwd_at_workspace_root():
    async with _ApprovalHost().run_test() as pilot:
        await pilot.pause()

        assert len(pilot.app.screen.query("#approval-cwd")) == 0


@pytest.mark.asyncio
async def test_approval_screen_shows_relative_cwd_inside_workspace():
    request = BashApprovalRequest(
        tool_name="Bash", command="ls", cwd="/workspace/project/sub/dir"
    )
    async with _ApprovalHost(request).run_test() as pilot:
        await pilot.pause()

        assert (
            _plain(pilot.app.screen.query_one("#approval-cwd", Static)) == "Cwd: sub/dir"
        )


@pytest.mark.asyncio
async def test_approval_screen_flags_cwd_outside_workspace():
    request = BashApprovalRequest(tool_name="Bash", command="ls", cwd="/elsewhere")
    async with _ApprovalHost(request).run_test() as pilot:
        await pilot.pause()

        assert _plain(pilot.app.screen.query_one("#approval-cwd", Static)) == (
            "Cwd: ⚠ /elsewhere (outside workspace)"
        )


@pytest.mark.asyncio
async def test_approval_screen_shows_purpose_as_bare_line():
    request = BashApprovalRequest(
        tool_name="Bash",
        command="rm -rf build && pytest -q",
        cwd="/workspace/project",
        description="清理构建产物后跑测试",
    )
    async with _ApprovalHost(request).run_test() as pilot:
        await pilot.pause()
        screen = pilot.app.screen
        command = screen.query_one("#approval-command", Static).content.plain

        assert command == "Command: rm -rf build && pytest -q"
        assert "bash -lc" not in command
        assert (
            screen.query_one("#approval-purpose", Static).content.plain
            == "清理构建产物后跑测试"
        )


@pytest.mark.asyncio
async def test_approval_screen_omits_purpose_row_without_description():
    async with _ApprovalHost().run_test() as pilot:
        await pilot.pause()

        assert len(pilot.app.screen.query("#approval-purpose")) == 0


@pytest.mark.asyncio
async def test_approval_screen_write_shows_file_row_and_three_options():
    async with _ApprovalHost(WRITE_REQUEST).run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        screen = pilot.app.screen

        assert _plain(screen.query_one("#approval-file", Static)) == "File: hello.txt"
        assert (
            _plain(screen.query_one("#approval-question", Static))
            == "Allow this file change?"
        )
        diff = screen.query_one("#approval-diff", Static).content.plain
        assert diff.split("\n")[-2:] == ["  1 +Hello World", "  2 +second"]
        assert [_plain(widget) for widget in screen.query("#approval-options Static")] == [
            "  ❯ 1. Allow once",
            "    2. Reject and type something",
            "    3. No",
        ]


@pytest.mark.asyncio
async def test_approval_screen_omits_file_row_without_target():
    request = WriteApprovalRequest(
        tool_name="apply_patch",
        target="",
        cwd="/workspace/project",
        summary="新增 1 个文件，删除 1 个文件。",
        diff="*** Add File: new.txt\n+x",
    )
    async with _ApprovalHost(request).run_test() as pilot:
        await pilot.pause()
        screen = pilot.app.screen

        assert len(screen.query("#approval-file")) == 0
        assert _plain(screen.query_one("#approval-tool", Static)) == "Tool: apply_patch"
        assert "新增 1 个文件" in screen.query_one("#approval-summary", Static).content.plain


@pytest.mark.asyncio
async def test_approval_screen_escape_denies():
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()

    assert app.result == ApprovalDecision(approved=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("keys", [["enter"], ["1"]])
async def test_approval_screen_allow_once_approves(keys):
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        assert not app.screen.query(Button)
        for key in keys:
            await pilot.press(key)
            await pilot.pause()

    assert app.result == ApprovalDecision(approved=True)


@pytest.mark.asyncio
async def test_approval_screen_always_allow_persists_for_user():
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("2")
        await pilot.pause()

    assert app.result == ApprovalDecision(approved=True, persist="user")


@pytest.mark.asyncio
@pytest.mark.parametrize("keys", [["4"], ["down", "down", "down", "enter"]])
async def test_approval_screen_no_denies(keys):
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        for key in keys:
            await pilot.press(key)
            await pilot.pause()

    assert app.result == ApprovalDecision(approved=False)


@pytest.mark.asyncio
async def test_approval_screen_selection_moves_and_returns():
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down")
        await pilot.pause()
        assert "❯ 2. Always allow" in _plain(
            app.screen.query_one("#approval-option-1", Static)
        )
        await pilot.press("up")
        await pilot.pause()
        assert "❯ 1. Allow once" in _plain(
            app.screen.query_one("#approval-option-0", Static)
        )
        await pilot.press("enter")
        await pilot.pause()

    assert app.result == ApprovalDecision(approved=True)


@pytest.mark.asyncio
async def test_approval_screen_reject_and_type_something_returns_feedback():
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("3")
        await pilot.pause()
        box = app.screen.query_one("#approval-feedback", Input)
        assert box.display is True

        await pilot.press("h", "i")
        await pilot.press("enter")
        await pilot.pause()

    assert app.result == ApprovalDecision(approved=False, feedback="hi")


@pytest.mark.asyncio
async def test_approval_screen_feedback_escape_returns_to_options():
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("3")
        await pilot.pause()
        await pilot.press("h", "i")
        await pilot.press("escape")
        await pilot.pause()

        assert isinstance(app.screen, ApprovalScreen)
        box = app.screen.query_one("#approval-feedback", Input)
        assert box.display is False
        assert box.value == ""

        await pilot.press("escape")
        await pilot.pause()

    assert app.result == ApprovalDecision(approved=False)


@pytest.mark.asyncio
async def test_approval_screen_feedback_ignores_option_keys_and_arrows():
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("3")
        await pilot.pause()
        await pilot.press("2", "down")
        await pilot.pause()

        options = [_plain(widget) for widget in app.screen.query("#approval-options Static")]
        assert "❯ 3. Reject and type something" in options[2]
        assert app.result is None


@pytest.mark.asyncio
async def test_approval_screen_empty_feedback_denies_without_text():
    app = _ApprovalHost()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("3")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

    assert app.result == ApprovalDecision(approved=False)


@pytest.mark.asyncio
async def test_approval_screen_write_ignores_fourth_option_key():
    app = _ApprovalHost(WRITE_REQUEST)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("4")
        await pilot.pause()

        assert isinstance(app.screen, ApprovalScreen)
        assert app.result is None


@pytest.mark.asyncio
async def test_approval_screen_denies_when_mount_confirmation_fails():
    app = _ApprovalHost(request_id="ticket-1", on_confirmed=lambda _request_id: False)
    async with app.run_test() as pilot:
        for _ in range(3):
            await pilot.pause()

    assert app.result == ApprovalDecision(approved=False)


@pytest.mark.asyncio
async def test_approval_screen_skips_abandoned_after_decision():
    abandoned: list[str] = []
    app = _ApprovalHost(on_abandoned=lambda: abandoned.append("yes"))
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

    assert app.result == ApprovalDecision(approved=True)
    assert abandoned == []


@pytest.mark.asyncio
async def test_approval_screen_reports_abandoned_when_popped_undecided():
    abandoned: list[str] = []
    app = _ApprovalHost(on_abandoned=lambda: abandoned.append("yes"))
    async with app.run_test() as pilot:
        await pilot.pause()
        app.pop_screen()
        await pilot.pause()

    assert app.result is None
    assert abandoned == ["yes"]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(50, 20), (40, 20)])
async def test_approval_screen_keeps_command_and_options_visible_when_narrow(size):
    request = BashApprovalRequest(
        tool_name="Bash",
        command="rm -rf build && python -m build",
        cwd="/workspace/project",
    )
    async with _ApprovalHost(request).run_test(size=size) as pilot:
        for _ in range(6):
            await pilot.pause()
        lines = _rendered_lines(pilot.app)
        body = " ".join(" ".join(line.split()) for line in lines)

        assert "rm -rf build && python -m build" in body
        assert "1. Allow once" in body
        assert "4. No" in body
        dialog = pilot.app.screen.query_one("#approval-dialog")
        assert dialog.region.height <= size[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("height", [20, 14, 12, 10, 8])
async def test_approval_options_stay_visible_on_short_terminal(height):
    async with _ApprovalHost().run_test(size=(40, height)) as pilot:
        for _ in range(6):
            await pilot.pause()
        screen = pilot.app.screen
        options = screen.query_one("#approval-options")
        assert options.region.bottom == screen.size.height
        text = "\n".join(_rendered_lines(pilot.app))
        assert "1. Allow once" in text
        assert "4. No" in text
        assert "git status" in text


@pytest.mark.asyncio
async def test_approval_screen_hints_overflowing_command_lines():
    request = BashApprovalRequest(
        tool_name="Bash",
        command="\n".join(f"echo line-{index}" for index in range(20)),
        cwd="/workspace/project",
    )
    async with _ApprovalHost(request).run_test(size=(40, 10)) as pilot:
        for _ in range(6):
            await pilot.pause()
        hint = _plain(pilot.app.screen.query_one("#approval-overflow", Static))

        assert hint.startswith("… (")
        assert hint.endswith(" more lines)")


@pytest.mark.asyncio
async def test_approval_screen_has_no_overflow_hint_when_command_fits():
    async with _ApprovalHost().run_test(size=(80, 24)) as pilot:
        for _ in range(6):
            await pilot.pause()

        assert _plain(pilot.app.screen.query_one("#approval-overflow", Static)) == ""


@pytest.mark.asyncio
async def test_activity_line_overwrites_in_place_and_ticks():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("请求中")
        await pilot.pause()
        assert _entries(transcript)[0].startswith("▸ 请求中 · ")

        transcript.set_activity("请求中")
        await pilot.pause()
        assert len(transcript.query(".activity")) == 1

        before = _entries(transcript)[0]
        await pilot.pause(0.3)
        assert _entries(transcript)[0] != before


@pytest.mark.asyncio
async def test_progress_entry_keeps_activity_line_and_clock():
    """进度条目只把活动行挪到末尾：实例、定时器与计时都不该被重建。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("执行 read_file")
        await pilot.pause()
        widget = transcript._activity
        timer = transcript._activity_timer
        started = transcript._activity_started

        transcript.add_tool_call("read_file", '{"path": "a.py"}')
        transcript.add_tool_result("共 12 行命中")
        await pilot.pause()

        assert transcript._activity is widget
        assert transcript._activity_timer is timer
        assert transcript._activity_started == started
        assert transcript.query(".entry")[-1] is widget
        assert _entries(transcript)[0] == (
            '[工具] read_file {"path": "a.py"} 共 12 行命中'
        )
        assert _entries(transcript)[1].startswith("▸ 执行 read_file · ")

        transcript.set_activity("请求中")
        await pilot.pause()
        assert transcript._activity is widget
        assert transcript.query(".entry")[-1] is widget


@pytest.mark.asyncio
async def test_terminal_entry_drops_activity_line_and_keeps_it_last():
    """终结条目代表当前阶段结束：活动行摘除，后续条目才接在它原来的位置下面。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("请求中")
        await pilot.pause()
        assert len(transcript.query(".activity")) == 1

        transcript.begin_assistant_message()
        transcript.append_assistant_text("你好")
        transcript.end_assistant_message()
        await pilot.pause(0.5)

        assert len(transcript.query(".activity")) == 0
        assert _entries(transcript) == ["你好"]

        transcript.add_notice("已达最大轮数")
        await pilot.pause()
        assert _entries(transcript) == ["你好", "[提示] 已达最大轮数"]


@pytest.mark.asyncio
async def test_clear_activity_releases_widget_and_timer():
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("请求中")
        await pilot.pause()
        assert transcript._activity_timer is not None

        transcript.clear_activity()
        await pilot.pause()
        assert len(transcript.query(".activity")) == 0
        assert transcript._activity_timer is None


@pytest.mark.asyncio
async def test_set_activity_same_phase_does_not_restart_clock():
    """同阶段重复调用不重置计时、不重挂组件，刷新交给定时器。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("思考中")
        await pilot.pause()
        started = transcript._activity_started
        widget = transcript._activity
        timer = transcript._activity_timer

        for _ in range(50):
            transcript.set_activity("思考中")
        await pilot.pause()

        assert transcript._activity_started == started
        assert transcript._activity is widget
        assert transcript._activity_timer is timer
        assert len(transcript.query(".activity")) == 1


@pytest.mark.asyncio
async def test_show_welcome_mounts_card_first_without_becoming_entry():
    info = build_welcome_info(is_mock=False)
    async with _WidgetsHost().run_test(size=(120, 30)) as pilot:
        transcript = pilot.app.query_one(Transcript)

        transcript.show_welcome(info)
        await pilot.pause()

        banner = transcript.query_one(WelcomeBanner)
        assert transcript.children[0] is banner
        assert banner.has_class("welcome")
        assert "entry" not in banner.classes
        assert transcript._welcome is banner
        assert transcript._entries == []
        assert _entries(transcript) == []
        assert banner._rendered_size is not None
        width, height = banner._rendered_size
        assert 0 < width <= 120
        assert height == 30


@pytest.mark.asyncio
async def test_show_welcome_is_idempotent_and_redraws_on_resize():
    info = build_welcome_info(is_mock=False)
    async with _WidgetsHost().run_test(size=(120, 30)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.show_welcome(info)
        await pilot.pause()
        banner = transcript.query_one(WelcomeBanner)
        initial_size = banner._rendered_size

        transcript.show_welcome(info)
        await pilot.pause()
        assert len(transcript.query(WelcomeBanner)) == 1
        assert transcript._welcome is banner

        await pilot.resize_terminal(70, 24)
        await pilot.pause()
        assert banner._rendered_size == (68, 24)
        assert banner._rendered_size != initial_size


@pytest.mark.asyncio
async def test_welcome_stays_on_top_after_messages_and_clear(tmp_path):
    info = build_welcome_info(is_mock=False)
    async with _WidgetsHost(archive_path=tmp_path / "transcript.jsonl").run_test(
        size=(80, 24)
    ) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.show_welcome(info)
        await pilot.pause()

        transcript.add_user_message("你好")
        await pilot.pause()
        banner = transcript.query_one(WelcomeBanner)
        assert transcript.children[0] is banner
        assert _entries(transcript) == ["> 你好"]

        transcript.clear()
        await pilot.pause()
        assert transcript.children[0] is banner
        assert transcript._welcome is banner
        assert transcript._entries == []
        assert _entries(transcript) == []


@pytest.mark.asyncio
async def test_transcript_clear_removes_entries_and_keeps_archive(tmp_path):
    """清空只重置当前界面状态，不删除已经落盘的归档记录。"""
    archive_path = tmp_path / "transcript.jsonl"
    archive = TranscriptArchive(archive_path)
    archive.append([{"kind": "notice", "title": "旧记录", "body": "保留"}])
    original_archive = archive_path.read_text(encoding="utf-8")

    async with _WidgetsHost(archive_path=archive_path).run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_user_message("当前消息")
        transcript.begin_assistant_message()
        transcript.append_assistant_text("未完成")
        transcript.set_activity("请求中")
        transcript.begin_turn()
        await pilot.pause()

        transcript.clear()
        await pilot.pause()

        assert list(transcript.query(".entry")) == []
        assert transcript._assistant is None
        assert transcript._assistant_timer is None
        assert transcript._activity_timer is None
        assert transcript._turn_started is None
        assert archive_path.read_text(encoding="utf-8") == original_archive


@pytest.mark.asyncio
async def test_process_group_collapses_reasoning_and_tools_by_turn():
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_turn()
        transcript.add_user_message("处理任务")
        transcript.append_reasoning("先分析问题")
        transcript.add_tool_call("read_file", "{}")
        transcript.add_tool_result(
            "文件内容", result=ToolResult(ok=True, content="文件内容")
        )
        transcript.append_reasoning("再检查结果")
        transcript.clear_activity()
        transcript.end_turn()
        await pilot.pause()
        await _wait_process_children(transcript, pilot, ".reasoning", 2)
        await _wait_process_children(transcript, pilot, ".tool", 1)

        group = transcript.query_one(".process-group", Collapsible)
        assert group.collapsed is True
        assert group.title.startswith("[过程]｜思考 2｜工具 1｜已完成｜")
        assert group.region.height == 1
        assert len(group.query(".reasoning")) == 2
        assert len(group.query(".tool")) == 1
        assert transcript._entries[0].content.plain == "> 处理任务"
        assert transcript._entries[1] is group

        group.collapsed = False
        await pilot.pause()
        assert group.region.height > 1
        last_entry = list(group.query(".process-body .entry"))[-1]
        assert group.region.bottom == last_entry.region.bottom


@pytest.mark.asyncio
async def test_process_group_expands_on_failure():
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_turn()
        transcript.add_user_message("处理任务")
        transcript.add_tool_call("read_file", "{}")
        transcript.add_tool_result(
            "读取失败",
            result=ToolResult(ok=False, content="读取失败", error_type="io_error"),
        )
        transcript.end_turn(failed=True)
        await pilot.pause()

        group = transcript.query_one(".process-group", Collapsible)
        assert group.collapsed is False
        assert "失败 1" in group.title
        await _wait_process_children(transcript, pilot, ".tool", 1)


@pytest.mark.asyncio
async def test_process_group_archive_keeps_all_children(tmp_path):
    archive_path = tmp_path / "transcript.jsonl"
    async with _WidgetsHost(archive_path=archive_path).run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_turn()
        transcript.add_user_message("处理任务")
        transcript.append_reasoning("先思考再执行")
        transcript.add_tool_call("read_file", "{}")
        transcript.add_tool_result(
            "工具结果", result=ToolResult(ok=True, content="工具结果")
        )
        transcript.end_turn()
        await pilot.pause()
        await _wait_process_children(transcript, pilot, ".reasoning", 1)
        await _wait_process_children(transcript, pilot, ".tool", 1)

        for index in range(MAX_TRANSCRIPT_ENTRIES):
            transcript.add_notice(f"新提示 {index}")
        await pilot.pause()

        records = [
            json.loads(line)
            for line in archive_path.read_text(encoding="utf-8").splitlines()
        ]
        process = next(record for record in records if record["kind"] == "process")
        assert "先思考再执行" in process["body"]
        assert "工具结果" in process["body"]


@pytest.mark.asyncio
async def test_activity_shows_phase_and_turn_elapsed(monkeypatch):
    """阶段切换只重置本阶段，本轮从开始持续到结束。"""
    clock = [100.0]
    monkeypatch.setattr(
        "porryagent_app.widgets.time",
        SimpleNamespace(monotonic=lambda: clock[0]),
    )
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.begin_turn()
        clock[0] = 102.0
        transcript.set_activity("请求中", "详情")
        await pilot.pause()

        assert _entries(transcript)[0] == "▸ 请求中 · 0.0s｜本轮 2.0s｜详情"

        clock[0] = 104.0
        transcript.set_activity("执行工具")
        await pilot.pause()
        assert _entries(transcript)[0] == "▸ 执行工具 · 0.0s｜本轮 4.0s"

        clock[0] = 106.0
        transcript._refresh_activity_line()
        assert _entries(transcript)[0] == "▸ 执行工具 · 2.0s｜本轮 6.0s"

        assert transcript.end_turn() == 6.0
        transcript._refresh_activity_line()
        assert _entries(transcript)[0] == "▸ 执行工具 · 2.0s"


@pytest.mark.asyncio
async def test_activity_detail_refreshes_by_timer_without_resetting_clock():
    """尾窗文本变化只存字段，由定时器刷新，不重置计时、不重挂组件。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("思考中", "第一段")
        await pilot.pause()
        assert _entries(transcript)[0] == "▸ 思考中 · 0.0s｜第一段"
        started = transcript._activity_started
        widget = transcript._activity

        for _ in range(30):
            transcript.set_activity("思考中", "第二段")
        assert transcript._activity_started == started
        assert transcript._activity is widget

        await pilot.pause(0.9)
        assert _entries(transcript)[0].endswith("｜第二段")


@pytest.mark.asyncio
async def test_activity_detail_cleared_on_phase_change_and_clear():
    """换阶段与摘除活动行都不残留上一阶段的尾窗。"""
    async with _WidgetsHost().run_test() as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.set_activity("思考中", "尾巴")
        await pilot.pause()

        transcript.set_activity("请求中")
        await pilot.pause()
        assert "尾巴" not in _entries(transcript)[0]
        assert "｜" not in _entries(transcript)[0]

        transcript.set_activity("思考中", "尾巴")
        await pilot.pause()
        transcript.clear_activity()
        await pilot.pause()
        transcript.set_activity("思考中")
        await pilot.pause()
        assert "尾巴" not in _entries(transcript)[0]


@pytest.mark.asyncio
async def test_composer_renders_prompt_and_horizontal_borders():
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        composer = pilot.app.query_one(Composer)
        prompt = composer.query_one("#composer-prompt", Static)
        frame = composer.query_one("#composer-frame")
        area = composer.query_one("#composer-input", TextArea)

        assert len(composer.query("#composer-send")) == 0
        assert _plain(prompt) == ">"
        assert area.placeholder == "输入任务，Enter 发送 / Ctrl+J 换行"
        assert frame.styles.border_top[0] == "solid"
        assert frame.styles.border_bottom[0] == "solid"
        assert not frame.styles.border_left[0]
        assert not frame.styles.border_right[0]
        assert prompt.region.y == area.region.y
        assert prompt.region.x < area.region.x


@pytest.mark.asyncio
async def test_transcript_spacing_and_turn_divider_rules():
    class AnsiHost(_WidgetsHost):
        theme = "ansi-dark"

    async with AnsiHost().run_test(size=(80, 24)) as pilot:
        transcript = pilot.app.query_one(Transcript)
        transcript.add_user_message("你好")
        transcript.append_reasoning("再想一步")
        transcript.clear_activity()
        transcript.begin_assistant_message()
        transcript.append_assistant_text("你好！")
        transcript.end_assistant_message()
        await pilot.pause(0.8)

        user = transcript.query_one(".user", Static)
        reasoning = transcript.query_one(".reasoning", Collapsible)
        assistant = transcript.query_one(".assistant", AssistantEntry)

        assert user.styles.margin.top == 1
        assert user.styles.margin.bottom == 1
        assert user.styles.padding.left == 0
        assert user.styles.border_top[0] == ""
        assert "turn-start" not in user.classes
        assert assistant.styles.margin.top == 0
        assert assistant.styles.margin.bottom == 0
        assert assistant.styles.border_left[0] == "solid"
        assert assistant.styles.border_left[1].ansi == 2
        assert assistant.styles.padding.left == 1
        assert reasoning.styles.margin.top == 1
        assert reasoning.styles.margin.bottom == 1
        assert reasoning.styles.border_top[0] == ""
        assert reasoning.styles.background.a == 0

        transcript.add_user_message("下一轮")
        await pilot.pause()

        second_user = list(transcript.query(".user"))[1]
        assert "turn-start" in second_user.classes
        assert second_user.styles.border_top[0] == "hkey"
        assert second_user.styles.border_top[1].ansi == 4


@pytest.mark.asyncio
async def test_turn_divider_only_between_turns_not_between_tool_calls():
    class AnsiHost(_WidgetsHost):
        theme = "ansi-dark"

    async with AnsiHost().run_test(size=(80, 24)) as pilot:
        app = pilot.app
        transcript = app.query_one(Transcript)
        transcript.add_user_message("第一问")
        transcript.append_reasoning("先思考")
        transcript.add_tool_call("read_file", "{}")
        transcript.add_tool_result("A", result=ToolResult(ok=True, content="A"))
        transcript.add_tool_call("grep", "{}")
        transcript.add_tool_result("B", result=ToolResult(ok=True, content="B"))
        transcript.clear_activity()
        await pilot.pause()

        collapsibles = list(transcript.query(Collapsible))
        assert len(collapsibles) == 3
        assert all(entry.styles.border_top[0] == "" for entry in collapsibles)
        assert all(entry.styles.margin.top == 1 for entry in collapsibles)
        assert all(entry.styles.margin.bottom == 1 for entry in collapsibles)
        lines = _rendered_lines(app)
        assert not any(
            line.strip() and set(line.strip()) == {"▔"} for line in lines
        )

        transcript.add_user_message("第二问")
        await pilot.pause()

        lines = _rendered_lines(app)
        dividers = [
            line for line in lines if line.strip() and set(line.strip()) == {"▔"}
        ]
        assert len(dividers) == 1
        second_user_row = lines.index(" > 第二问")
        assert lines[second_user_row - 1] == dividers[0]

        transcript.clear()
        await pilot.pause()
        transcript.add_user_message("清空后的第一问")
        await pilot.pause()

        assert "turn-start" not in list(transcript.query(".user"))[0].classes


@pytest.mark.asyncio
async def test_running_and_finished_turn_keep_common_left_edge_and_turn_spacing():
    class AnsiHost(_WidgetsHost):
        theme = "ansi-dark"

    async with AnsiHost().run_test(size=(120, 24)) as pilot:
        app = pilot.app
        transcript = app.query_one(Transcript)
        transcript.add_user_message("给我200字的诗歌")
        transcript.append_reasoning("先分析用户需要的诗歌主题和字数限制，再组织语言。")
        await pilot.pause(0.3)

        user = transcript.query_one(".user", Static)
        activity = transcript.query_one(".activity", Static)
        layout = user.region.x, activity.region.x
        assert layout == (1, 1)
        assert activity.styles.background.a == 0
        assert activity.styles.color.ansi == 8
        lines = _rendered_lines(app)
        assert lines[0].startswith(" 状态：")
        assert lines[1] == ""
        assert lines[2] == " > 给我200字的诗歌"
        assert lines[3] == ""
        assert lines[4].startswith(" ▸ 思考中 · ")
        assert [len(line) - len(line.lstrip()) for line in lines[:5] if line] == [
            1,
            1,
            1,
        ]

        transcript.begin_assistant_message()
        transcript.append_assistant_text("春风又绿江南岸，明月何时照我还。")
        await pilot.pause(0.3)

        reasoning = transcript.query_one(".reasoning", Collapsible)
        assistant = transcript.query_one(".assistant", AssistantEntry)
        assert (reasoning.region.x, assistant.region.x) == layout
        lines = _rendered_lines(app)
        assert lines[2] == " > 给我200字的诗歌"
        assert lines[3] == ""
        assert lines[4].startswith(" ▶ [思考] ")
        assert lines[5] == ""
        assert lines[6] == " │ 春风又绿江南岸，明月何时照我还。"
        assert lines[7] == ""
        assert [len(line) - len(line.lstrip()) for line in lines[2:7] if line] == [
            1,
            1,
            1,
        ]

        transcript.end_assistant_message()
        await pilot.pause(0.8)

        lines = _rendered_lines(app)
        assert lines[2:7] == [
            " > 给我200字的诗歌",
            "",
            " ▶ [思考] 先分析用户需要的诗歌主题和字数限制，再组织语言。",
            "",
            " │ 春风又绿江南岸，明月何时照我还。",
        ]
        assert lines[7] == ""

        transcript.add_user_message("再来一首")
        await pilot.pause(0.3)

        lines = _rendered_lines(app)
        assert lines[6] == " │ 春风又绿江南岸，明月何时照我还。"
        assert lines[7] == ""
        assert lines[8].startswith(" ▔")
        assert set(lines[8].strip()) == {"▔"}
        assert lines[9] == " > 再来一首"


@pytest.mark.asyncio
async def test_composer_slash_suggestions_filter_and_hide_exact_command():
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        composer = pilot.app.query_one(Composer)
        area = composer.query_one("#composer-input", TextArea)
        suggestions = composer.query_one("#composer-suggestions", Static)
        area.focus()

        area.load_text("/")
        await pilot.pause()
        menu = _plain(suggestions)
        assert suggestions.display is True
        assert "› /copy  复制上次助手回复" in menu
        assert "/retry  重试上一轮失败任务" in menu
        assert "/clear  清空当前会话" in menu

        area.load_text("/c")
        await pilot.pause()
        menu = _plain(suggestions)
        assert "/clear" in menu
        assert "/copy" in menu
        assert "/retry" not in menu

        area.load_text("/clear")
        await pilot.pause()
        assert suggestions.display is False

        area.load_text("/clear 后续")
        await pilot.pause()
        assert suggestions.display is False

        area.load_text("/unknown")
        await pilot.pause()
        assert suggestions.display is False


@pytest.mark.asyncio
async def test_composer_slash_suggestions_navigate_and_complete_with_tab():
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        composer = pilot.app.query_one(Composer)
        area = composer.query_one("#composer-input", TextArea)
        suggestions = composer.query_one("#composer-suggestions", Static)
        area.focus()
        area.load_text("/")
        await pilot.pause()

        await pilot.press("down")
        await pilot.pause()
        assert "› /retry" in _plain(suggestions)

        await pilot.press("up")
        await pilot.pause()
        assert "› /copy" in _plain(suggestions)

        await pilot.press("tab")
        await pilot.pause()
        assert area.text == "/copy"
        assert area.cursor_location == (0, len("/copy"))
        assert suggestions.display is False
        assert area.has_focus


@pytest.mark.asyncio
async def test_composer_enter_completes_suggestion_before_submitting():
    submitted: list[Composer.Submitted] = []

    class Host(_WidgetsHost):
        def on_composer_submitted(self, event: Composer.Submitted) -> None:
            submitted.append(event)

    async with Host().run_test(size=(80, 24)) as pilot:
        composer = pilot.app.query_one(Composer)
        area = composer.query_one("#composer-input", TextArea)
        area.focus()
        area.load_text("/cl")
        await pilot.pause()

        await pilot.press("enter")
        await pilot.pause()
        assert area.text == "/clear"
        assert submitted == []

        await pilot.press("enter")
        await pilot.pause()
        assert len(submitted) == 1


@pytest.mark.asyncio
async def test_composer_arrows_and_tab_keep_default_behavior_without_suggestions():
    async with _WidgetsHost().run_test(size=(80, 24)) as pilot:
        composer = pilot.app.query_one(Composer)
        area = composer.query_one("#composer-input", TextArea)
        area.focus()
        area.load_text("第一行\n第二行")
        area.move_cursor(area.document.end)
        await pilot.pause()

        await pilot.press("up")
        await pilot.pause()
        assert area.cursor_location[0] == 0

        await pilot.press("tab")
        await pilot.pause()
        assert not area.has_focus
