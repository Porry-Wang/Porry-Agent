"""终端界面组件：状态区、对话区、输入区与命令审批窗口。"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from string import ascii_letters, digits
from typing import TypeVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.message import Message
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Collapsible, Input, Markdown, Static, TextArea

from porry_agent.approval import (
    BASH_APPROVAL_OPTIONS,
    BASH_APPROVAL_QUESTION,
    WRITE_APPROVAL_OPTIONS,
    WRITE_APPROVAL_QUESTION,
    ApprovalDecision,
    ApprovalOptionKind,
    ApprovalRequest,
    BashApprovalRequest,
    WriteApprovalRequest,
    format_cwd,
)
from porry_agent.redaction import redact_text
from porry_agent.tools import ToolResult
from porryagent_app.rendering import (
    make_markdown_parser,
    number_diff_lines,
    style_diff,
)
from porryagent_app.transcript_archive import TranscriptArchive, TranscriptRecord
from porryagent_app.welcome import WelcomeInfo, render_welcome

EntryWidget = TypeVar("EntryWidget", bound=Widget)

MAX_TOOL_TITLE_ARGUMENT = 60
MAX_ENTRY_TITLE = 80
MAX_ENTRY_BODY = 32_000
MAX_TRANSCRIPT_ENTRIES = 200
TRUNCATION_MARK = "…（已截断）"
MAX_ACTIVITY_DETAIL = 30
ACTIVITY_DETAIL_TICKS = 3
REASONING_PHASE = "思考中"
ASSISTANT_FLUSH_INTERVAL = 0.05
ASSISTANT_CHARS_PER_TICK = 3
ASSISTANT_MAX_CHARS_PER_TICK = 12
ASSISTANT_CATCHUP_DIVISOR = 8
FOLLOW_BOTTOM_TOLERANCE = 2

SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/copy", "复制上次助手回复"),
    ("/retry", "重试上一轮失败任务"),
    ("/clear", "清空当前会话"),
)


def _matching_slash_commands(text: str) -> tuple[tuple[str, str], ...]:
    if not text.startswith("/") or any(char.isspace() for char in text):
        return ()
    matches = tuple(
        (name, description)
        for name, description in SLASH_COMMANDS
        if name.startswith(text)
    )
    if len(matches) == 1 and matches[0][0] == text:
        return ()
    return matches


MAX_APPROVAL_PREVIEW_HEIGHT = 10
COMPACT_APPROVAL_HEIGHT = 14
TINY_APPROVAL_HEIGHT = 10
ASCII_WORD_CHARS = frozenset(ascii_letters + digits + "_-")
LINE_BREAK_TABLE = str.maketrans("\n\r\t\v\f", "     ")
_ENTRY_PREFIXES = {
    "user": ("> ",),
    "error": ("[错误]",),
    "notice": ("[提示]",),
}
_TOOL_STATE_CLASSES = ("tool-success", "tool-error", "tool-timeout")
_STATUS_CLASSES = (
    "state-idle",
    "state-running",
    "state-awaiting-approval",
    "state-cancelling",
    "state-exiting",
)


def _entry_text(content: str, entry_kind: str) -> Text:
    """只强调条目前缀，正文继续按普通文本渲染。"""
    text = Text(content)
    for prefix in _ENTRY_PREFIXES.get(entry_kind, ()):
        if content.startswith(prefix):
            style = "bold green" if entry_kind == "user" else "bold"
            text.stylize(style, 0, len(prefix))
            break
    return text


def _tool_body_text(content: str, arguments: str | None = None) -> Text:
    """工具参数保持纯文本，只对结果部分尝试 diff 高亮。"""
    if arguments is None:
        text = Text(content)
        style_diff(text)
        return text
    prefix = f"参数：{arguments}\n\n结果：\n"
    text = Text(f"{prefix}{content}")
    style_diff(text, start=len(prefix))
    return text


def _tool_state_class(result: ToolResult | None) -> str:
    """把结构化工具回执映射到展示状态类。"""
    if result is None:
        return ""
    if result.ok:
        return "tool-success"
    if result.error_type == "command_timeout":
        return "tool-timeout"
    return "tool-error"


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + TRUNCATION_MARK


def _tail_window(text: str, max_chars: int) -> str:
    """尾部窗口：保留末尾若干字符，起点优先落在词边界，避免出现半截单词。

    多带一个字符用于判断截断点是否落在 ASCII 词内部——是就退到下一个空格；
    单词本身长过窗口时退无可退，只能硬截。中日韩不按空格分词，硬截即最少损失。
    """
    buffered = max_chars + 1
    window = text[-buffered:]
    if len(window) <= max_chars:
        return window
    tail = window[1:]
    if window[0] not in ASCII_WORD_CHARS or tail[0] not in ASCII_WORD_CHARS:
        return tail
    _, separator, rest = tail.partition(" ")
    return rest if separator and rest else tail


def _single_line(text: str) -> str:
    """换行与制表符换成空格，其余原样：活动行是单行，但不能吞掉分词的空白。"""
    return text.translate(LINE_BREAK_TABLE)


def _static_text(widget: Static) -> str:
    content = widget.content
    return content if isinstance(content, str) else content.plain


def _collapsed_title(tag: str, content: str) -> str:
    """收起态标题：规模在前、首行摘要在后，窄终端裁掉的只会是摘要而不是规模。"""
    lines = content.splitlines()
    summary = next((line.strip() for line in lines if line.strip()), "")
    head = f"{tag} "
    if summary and (len(lines) > 1 or len(content) > MAX_ENTRY_TITLE):
        head = f"{head}共 {len(lines)} 行 {len(content)} 字｜"
    return f"{head}{_truncate_text(summary or '（空）', MAX_ENTRY_TITLE)}"


def _tool_status(result: ToolResult) -> str:
    """把结构化回执压成标题中的状态标签。"""
    if result.ok:
        label = "成功"
    elif result.error_type == "command_timeout":
        label = "超时"
    else:
        label = "失败"
    details = []
    if result.error_type:
        details.append(result.error_type)
    if result.truncated:
        details.append("已截断")
    suffix = f"｜{'｜'.join(details)}" if details else ""
    return f"[{label}{suffix}]"


class ToolOutputButton(Button):
    """打开命令完整输出文件；路径来自结构化工具回执。"""

    def __init__(self, output_path: str) -> None:
        super().__init__(
            "打开输出文件", classes="open-tool-output", compact=True, flat=True
        )
        self.output_path = output_path


class StatusBar(Static):
    """顶部状态区：模型、默认厂商、工作目录与当前状态。"""

    DEFAULT_CSS = """
    StatusBar {
        height: auto;
        padding: 0 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    StatusBar.state-running {
        color: $accent;
    }
    StatusBar.state-awaiting-approval {
        color: $warning;
    }
    StatusBar.state-cancelling,
    StatusBar.state-exiting {
        color: $error;
    }
    """

    def __init__(self, *, model: str, vendor: str | None, workspace: Path) -> None:
        super().__init__(Text(""), classes="state-idle")
        self._model = model
        self._vendor = vendor or "未设置"
        self._workspace = str(workspace)
        self._state = "空闲"
        self._refresh_status()

    def set_state(self, state: str, label: str) -> None:
        """更新状态文案与语义样式类。"""
        self._state = label
        for class_name in _STATUS_CLASSES:
            self.remove_class(class_name)
        self.add_class(f"state-{state.replace('_', '-')}")
        self._refresh_status()

    def on_mount(self) -> None:
        self._refresh_status()

    def on_resize(self, event: Resize) -> None:
        self._refresh_status()

    def _refresh_status(self) -> None:
        """状态与模型始终可见，厂商和工作目录随终端宽度逐级显示。"""
        parts = [f"状态：{self._state}", f"模型：{self._model}"]
        width = self.app.size.width if self.is_mounted else self.size.width
        if width >= 60:
            parts.append(f"默认厂商：{self._vendor}")
        if width >= 100:
            parts.append(f"工作目录：{self._workspace}")
        self.update(Text("｜".join(parts)))


class AssistantEntry(Vertical):
    """助手条目：流式保持纯文本，成功定稿后切换为受限 Markdown。"""

    DEFAULT_CSS = """
    AssistantEntry {
        height: auto;
    }
    AssistantEntry .assistant-prefix,
    AssistantEntry .assistant-stream {
        height: auto;
    }
    AssistantEntry Markdown {
        padding: 0;
    }
    AssistantEntry Markdown MarkdownTableContent > .cell,
    AssistantEntry Markdown MarkdownTableContent > .header {
        text-overflow: fold;
    }
    AssistantEntry Markdown > *:last-child {
        margin-bottom: 0;
    }
    """

    def __init__(self, prefix: str = "") -> None:
        super().__init__(classes="entry assistant")
        self._prefix = prefix
        self._source = ""
        self._body_text = Text("")
        self._prefix_widget = Static(
            Text(prefix, style="bold"), classes="assistant-prefix"
        )
        self._prefix_widget.display = bool(prefix)
        self._stream_widget = Static(self._body_text, classes="assistant-stream")
        self._markdown_widget: Markdown | None = None

    def compose(self) -> ComposeResult:
        yield self._prefix_widget
        yield self._stream_widget

    @property
    def plain_text(self) -> str:
        """返回带状态前缀的原始文本，供归档与复制使用。"""
        return f"{self._prefix}{self._source}"

    @property
    def source_text(self) -> str:
        return self._source

    @property
    def stream_text(self) -> Text:
        """返回流式正文对象，便于验证实例复用。"""
        return self._body_text

    def append_text(self, fragment: str) -> None:
        """追加一段流式正文，并立即更新纯文本显示。"""
        self._source += fragment
        self._body_text.append(fragment)
        self._stream_widget.update(self._body_text)

    def finish(self) -> None:
        """挂载 Markdown 视图，等它排版完成再与流式正文一次性互换。"""
        if self._markdown_widget is not None:
            return
        markdown = Markdown(
            self._source,
            parser_factory=make_markdown_parser,
            open_links=False,
            classes="assistant-markdown",
        )
        markdown.display = False
        self._markdown_widget = markdown
        self.mount(markdown)

    def on_markdown_table_of_contents_updated(
        self, event: Markdown.TableOfContentsUpdated
    ) -> None:
        """Markdown 块全部挂载后才隐藏流式正文，避免中间出现零高度空帧。"""
        if event.markdown is not self._markdown_widget:
            return
        self._stream_widget.display = False
        self._markdown_widget.display = True

    def fail(self) -> None:
        """保留纯文本正文，并将条目标记为未完成。"""
        self._prefix = "（未完成）"
        self._prefix_widget.update(Text(self._prefix, style="bold"))
        self._prefix_widget.display = True
        self.add_class("incomplete")


class WelcomeBanner(Static):
    """欢迎卡片：按对话区可用尺寸重绘，不参与问答条目与归档。"""

    DEFAULT_CSS = """
    WelcomeBanner {
        height: auto;
        padding: 0;
        margin: 0 0 1 0;
    }
    """

    def __init__(self, info: WelcomeInfo) -> None:
        super().__init__(classes="welcome")
        self._info = info
        self._rendered_size: tuple[int, int] | None = None

    def on_mount(self) -> None:
        self._render_for_size()

    def on_resize(self, event: Resize) -> None:
        self._render_for_size()

    def _render_for_size(self) -> None:
        width = self.content_size.width if self.is_mounted else self.size.width
        if width <= 0:
            width = max(1, self.app.size.width - 4)
        height = self.app.size.height if self.is_mounted else 24
        if (width, height) == self._rendered_size:
            return
        self._rendered_size = (width, height)
        self.update(render_welcome(self._info, width=width, height=height))


class Transcript(VerticalScroll):
    """对话区：保留原始条目，助手定稿后使用受限 Markdown 排版。"""

    DEFAULT_CSS = """
    Transcript {
        height: 1fr;
        padding: 0 1;
    }
    Transcript .entry {
        height: auto;
    }
    Transcript .user {
        background: $surface;
        padding: 0;
        margin: 1 0 1 0;
    }
    Transcript .user.turn-start {
        border-top: hkey ansi_blue;
    }
    Transcript .assistant {
        border-left: solid $accent;
        padding-left: 1;
        margin: 0;
    }
    Transcript .error {
        color: $error;
        margin-top: 1;
    }
    Transcript .notice {
        color: $text-muted;
    }
    Transcript .reasoning,
    Transcript .tool,
    Transcript .tool-result {
        margin: 1 0 1 0;
    }
    Transcript .reasoning {
        color: ansi_bright_black;
    }
    Transcript .reasoning CollapsibleTitle {
        color: ansi_bright_black;
    }
    Transcript .tool CollapsibleTitle,
    Transcript .tool-result CollapsibleTitle {
        color: $text-secondary;
    }
    Transcript .tool-success {
        color: $success;
    }
    Transcript .tool-error {
        color: $error;
    }
    Transcript .tool-timeout {
        color: $warning;
    }
    Transcript .tool-success CollapsibleTitle {
        color: $success;
    }
    Transcript .tool-error CollapsibleTitle {
        color: $error;
    }
    Transcript .tool-timeout CollapsibleTitle {
        color: $warning;
    }
    Transcript .tool .entry-body,
    Transcript .tool-result .entry-body {
        color: ansi_bright_black;
    }
    Transcript Collapsible {
        padding-bottom: 0;
        padding-left: 0;
        border-top: none;
    }
    Transcript Collapsible:ansi {
        border-top: none;
        background: transparent;
    }
    Transcript Collapsible > Contents {
        padding: 0 0 0 2;
    }
    Transcript CollapsibleTitle {
        padding: 0 1 0 0;
    }
    Transcript .activity {
        background: transparent;
        color: ansi_bright_black;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    Transcript .process-group {
        margin: 1 0;
        padding-bottom: 0;
        padding-left: 0;
        border-top: none;
    }
    Transcript .process-group CollapsibleTitle {
        color: ansi_bright_black;
    }
    Transcript .process-body {
        height: auto;
    }
    Transcript .process-body .reasoning,
    Transcript .process-body .tool,
    Transcript .process-body .tool-result {
        margin: 0;
    }
    Transcript .assistant.incomplete {
        color: $warning;
        border-left: solid $warning;
    }
    Transcript .tool-entry-body {
        height: auto;
    }
    Transcript .tool-actions {
        height: auto;
        align-horizontal: right;
        padding: 0 0 1 0;
    }
    Transcript .tool-actions Button {
        width: auto;
        min-width: 12;
        height: 1;
        margin-left: 1;
    }
    Transcript #transcript-archive {
        height: auto;
        color: $text-muted;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    Transcript #transcript-follow-bar {
        dock: bottom;
        width: 100%;
        height: 1;
        align-horizontal: center;
        background: transparent;
    }
    Transcript #transcript-follow {
        width: 3;
        min-width: 0;
        height: 1;
        padding: 0;
        border: none !important;
        background: transparent !important;
        color: $accent;
        text-style: bold;
        content-align: center middle;
    }
    Transcript #transcript-follow:hover,
    Transcript #transcript-follow:focus {
        color: $foreground;
        border: none !important;
        background: transparent !important;
    }
    """

    def __init__(self, *, archive_path: Path | None = None) -> None:
        super().__init__()
        self._archive = TranscriptArchive(archive_path) if archive_path else None
        self._welcome: WelcomeBanner | None = None
        self._entries: list[Widget] = []
        self._archived_count = 0
        self._archive_failed = False
        self._archive_notice: Static | None = None
        self._trim_scheduled = False
        self._follow_output = True
        self._follow_bar: Horizontal | None = None
        self._follow_button: Button | None = None
        self._assistant: AssistantEntry | None = None
        self._assistant_fragments: list[str] = []
        self._assistant_length = 0
        self._assistant_pending = ""
        self._assistant_timer: Timer | None = None
        self._assistant_closed = False
        self._last_assistant_source = ""
        self._reasoning_text = ""
        self._reasoning_tail = ""
        self._activity: Static | None = None
        self._activity_phase = ""
        self._activity_detail = ""
        self._shown_detail = ""
        self._activity_ticks = 0
        self._activity_started = 0.0
        self._activity_timer: Timer | None = None
        self._turn_started: float | None = None
        self._has_user_message = False
        self._pending_tool: Collapsible | None = None
        self._pending_tool_body: Static | None = None
        self._pending_tool_open_button: ToolOutputButton | None = None
        self._pending_tool_tag = ""
        self._pending_tool_arguments = ""
        self._process_group: Collapsible | None = None
        self._process_body: Vertical | None = None
        self._process_reasoning_count = 0
        self._process_tool_count = 0
        self._process_failure_count = 0
        self._process_failed = False

    @property
    def _assistant_text(self) -> str:
        return "".join(self._assistant_fragments)

    @property
    def last_assistant_text(self) -> str:
        return self._last_assistant_source

    def compose(self) -> ComposeResult:
        yield Static("", id="transcript-archive")
        with Horizontal(id="transcript-follow-bar"):
            yield Button("↓", id="transcript-follow", compact=True, flat=True)

    def on_mount(self) -> None:
        self._archive_notice = self.query_one("#transcript-archive", Static)
        self._archive_notice.display = False
        self._follow_bar = self.query_one("#transcript-follow-bar", Horizontal)
        self._follow_button = self.query_one("#transcript-follow", Button)
        self._follow_bar.display = False
        self._follow_button.display = False

    def show_welcome(self, info: WelcomeInfo) -> None:
        """在对话区顶部挂载欢迎卡片；已有卡片时不重复挂载。"""
        if self._welcome is not None and self._welcome.is_mounted:
            return
        welcome = WelcomeBanner(info)
        self._welcome = welcome
        self.mount(welcome, before=0)

    def begin_turn(self) -> None:
        """记录本轮开始时间；阶段切换只重置阶段计时。"""
        self._turn_started = time.monotonic()
        self._process_group = None
        self._process_body = None
        self._process_reasoning_count = 0
        self._process_tool_count = 0
        self._process_failure_count = 0
        self._process_failed = False

    def end_turn(self, *, failed: bool = False) -> float:
        """结束本轮计时并返回累计秒数；未开始时返回零。"""
        if self._turn_started is None:
            return 0.0
        elapsed = time.monotonic() - self._turn_started
        self._turn_started = None
        self._finish_process_group(elapsed, failed=failed)
        return elapsed

    def clear(self) -> None:
        """清空当前会话的可见条目与计时，不删除已归档文件。"""
        self._stop_assistant_timer()
        if self._activity_timer is not None:
            self._activity_timer.stop()
            self._activity_timer = None
        for entry in list(self._entries):
            entry.remove()
        if self._activity is not None:
            self._activity.remove()
        self._entries = []
        self._archived_count = 0
        self._archive_failed = False
        self._trim_scheduled = False
        self._assistant = None
        self._assistant_fragments = []
        self._assistant_length = 0
        self._assistant_pending = ""
        self._assistant_closed = False
        self._last_assistant_source = ""
        self._reasoning_text = ""
        self._reasoning_tail = ""
        self._activity = None
        self._activity_phase = ""
        self._activity_detail = ""
        self._shown_detail = ""
        self._activity_started = 0.0
        self._turn_started = None
        self._has_user_message = False
        self._pending_tool = None
        self._pending_tool_body = None
        self._pending_tool_open_button = None
        self._pending_tool_tag = ""
        self._pending_tool_arguments = ""
        self._process_group = None
        self._process_body = None
        self._process_reasoning_count = 0
        self._process_tool_count = 0
        self._process_failure_count = 0
        self._process_failed = False
        self._set_follow_output(True)
        if self._archive_notice is not None:
            self._archive_notice.update(Text(""))
            self._archive_notice.display = False
        self._scroll_to_end_if_following()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """用户主动上滚时暂停跟随，滚回底部后恢复跟随。"""
        super().watch_scroll_y(old_value, new_value)
        if new_value < old_value and new_value >= self.scroll_target_y - 0.5:
            self._set_follow_output(False)
        elif (
            not self._follow_output
            and self.max_scroll_y - new_value <= FOLLOW_BOTTOM_TOLERANCE
        ):
            self._set_follow_output(True)

    def follow_output(self) -> None:
        """恢复跟随输出并立即滚到底部。"""
        self._set_follow_output(True)
        self._scroll_to_end_if_following()

    def _set_follow_output(self, follow: bool) -> None:
        self._follow_output = follow
        if self._follow_bar is not None:
            self._follow_bar.display = not follow
        if self._follow_button is not None:
            self._follow_button.display = not follow

    def _scroll_to_end_if_following(self) -> None:
        if not self._follow_output:
            return
        self.call_after_refresh(self._scroll_to_end)

    def _scroll_to_end(self) -> None:
        if self._follow_output and self.is_mounted:
            self.scroll_end(animate=False, immediate=True, x_axis=False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button = event.button
        if button.id == "transcript-follow":
            self.follow_output()
        elif isinstance(button, ToolOutputButton):
            self.app.open_url(Path(button.output_path).as_uri())

    def add_user_message(self, text: str) -> None:
        classes = "entry user"
        if self._has_user_message:
            classes += " turn-start"
        self._has_user_message = True
        self._mount_entry(Static(_entry_text(f"> {text}", "user"), classes=classes))

    def begin_assistant_message(self) -> None:
        self._assistant = self._mount_entry(AssistantEntry())

    def append_assistant_text(self, fragment: str) -> None:
        """接住流式片段：上一段已定稿或没有条目时另起一条，其余交给节拍出字。"""
        if self._assistant is None or self._assistant_closed:
            self.begin_assistant_message()
        self._assistant_pending += fragment
        if self._assistant_length == 0:
            self._flush_pending_assistant_text()
        self._ensure_assistant_timer()

    def _ensure_assistant_timer(self) -> None:
        if self._assistant_pending and self._assistant_timer is None:
            self._assistant_timer = self.set_interval(
                ASSISTANT_FLUSH_INTERVAL, self._flush_pending_assistant_text
            )

    def _stop_assistant_timer(self) -> None:
        if self._assistant_timer is not None:
            self._assistant_timer.stop()
            self._assistant_timer = None

    def _flush_pending_assistant_text(self) -> None:
        """每拍出一段字：积压按基速出，积压多了按快进上限追，打空即停表。"""
        if self._assistant is None or not self._assistant_pending:
            self._stop_assistant_timer()
            return
        take = min(
            ASSISTANT_MAX_CHARS_PER_TICK,
            max(
                ASSISTANT_CHARS_PER_TICK,
                len(self._assistant_pending) // ASSISTANT_CATCHUP_DIVISOR,
            ),
        )
        fragment = self._assistant_pending[:take]
        self._assistant_pending = self._assistant_pending[take:]
        self._assistant_fragments.append(fragment)
        self._assistant_length += len(fragment)
        self._assistant.append_text(fragment)
        if self._assistant_closed and not self._assistant_pending:
            self._finish_assistant_message()
            return
        self._scroll_to_end_if_following()

    def end_assistant_message(self) -> None:
        """本轮正文结束：不再接收片段，已积压的内容由节拍继续打完。"""
        if self._assistant is None:
            return
        if not self._assistant_pending:
            self._finish_assistant_message()
            return
        self._assistant_closed = True

    def fail_assistant_message(self) -> None:
        """本轮失败：立即定稿已输出内容，并明确标记为未完成。"""
        self._finish_assistant_message(incomplete=True)

    def _finish_assistant_message(self, *, incomplete: bool = False) -> None:
        """定稿当前条目：剩余片段一次性上屏、停表、空条目移除。"""
        self._stop_assistant_timer()
        if self._assistant is not None:
            if self._assistant_pending:
                fragment = self._assistant_pending
                self._assistant_pending = ""
                self._assistant_fragments.append(fragment)
                self._assistant_length += len(fragment)
                self._assistant.append_text(fragment)
            if self._assistant_length:
                self._last_assistant_source = self._assistant.source_text
                if incomplete:
                    self._assistant.fail()
                else:
                    self._assistant.finish()
            else:
                self._forget_entry(self._assistant)
                self._assistant.remove()
        self._assistant = None
        self._assistant_fragments = []
        self._assistant_length = 0
        self._assistant_pending = ""
        self._assistant_closed = False
        self._scroll_to_end_if_following()

    def on_markdown_table_of_contents_updated(
        self, event: Markdown.TableOfContentsUpdated
    ) -> None:
        """定稿互换后内容高度会变，跟随状态下重新落底。"""
        self._scroll_to_end_if_following()

    def append_reasoning(self, fragment: str) -> None:
        """累积思考全文；活动行只显示词边界上的尾窗，全文要等阶段结束才折叠上屏。"""
        self._reasoning_text += fragment
        self._reasoning_tail = _tail_window(
            self._reasoning_tail + _single_line(fragment), MAX_ACTIVITY_DETAIL
        )
        self.set_activity(REASONING_PHASE, self._reasoning_tail)

    def set_activity(self, phase: str, detail: str = "") -> None:
        """显示当前阶段与已持续时长；detail 是尾窗文本，由定时器按拍取最新值。

        阶段切换即上一阶段文本定稿：思考全文在这里折成条目，活动行本身继续复用。
        """
        self._activity_detail = detail
        if phase == self._activity_phase:
            return
        if phase != REASONING_PHASE:
            self._commit_reasoning()
        self._activity_phase = phase
        self._activity_started = time.monotonic()
        self._activity_ticks = 0
        self._shown_detail = ""
        if self._activity is None:
            self._activity = Static(Text(""), classes="entry activity")
            self.mount(self._activity)
            self._activity_timer = self.set_interval(0.25, self._refresh_activity_line)
        self._refresh_activity_line()
        self._scroll_to_end_if_following()

    def clear_activity(self) -> None:
        """摘除活动行并停表；定时器挂在 Transcript 上，移除子组件不会停它。

        活动行是思考文本唯一的可见处，它消失或阶段切换都代表该阶段文本定稿。
        """
        if self._activity_timer is not None:
            self._activity_timer.stop()
            self._activity_timer = None
        if self._activity is not None:
            self._activity.remove()
            self._activity = None
        self._activity_phase = ""
        self._activity_detail = ""
        self._shown_detail = ""
        self._commit_reasoning()

    def _commit_reasoning(self) -> None:
        """把累积的思考全文挂成一条收起条目；没有文字就不产生条目。"""
        text = self._reasoning_text
        self._reasoning_text = ""
        self._reasoning_tail = ""
        if not text.strip():
            return
        self._mount_process_entry(
            self._collapsed_entry(_collapsed_title("[思考]", text), text, "reasoning"),
            "reasoning",
        )

    def _process_title(
        self,
        *,
        elapsed: float | None = None,
        finished: bool = False,
        failed: bool = False,
    ) -> str:
        parts = ["[过程]"]
        if self._process_reasoning_count:
            parts.append(f"思考 {self._process_reasoning_count}")
        if self._process_tool_count:
            parts.append(f"工具 {self._process_tool_count}")
        if self._process_failure_count:
            parts.append(f"失败 {self._process_failure_count}")
        if len(parts) == 1:
            parts.append("进行中")
        elif failed or self._process_failed:
            if not self._process_failure_count:
                parts.append("失败")
        elif finished:
            parts.append("已完成")
        else:
            parts.append("进行中")
        if elapsed is not None:
            parts.append(f"{elapsed:.1f}s")
        return "｜".join(parts)

    def _mount_process_entry(self, entry: EntryWidget, kind: str) -> None:
        if self._turn_started is None:
            self._mount_record(entry)
            return
        group = self._process_group
        if group is None:
            body = Vertical(classes="process-body")
            group = Collapsible(
                body,
                title=self._process_title(),
                collapsed=True,
                classes="entry process-group",
            )
            self._process_group = group
            self._process_body = body
            self._finish_assistant_message()
            self._mount_last(group)
        if kind == "reasoning":
            self._process_reasoning_count += 1
        else:
            self._process_tool_count += 1
        body = self._process_body
        if body is None:
            raise RuntimeError("过程组缺少正文容器。")
        group.display = True
        group.title = self._process_title()
        if body.is_attached:
            body.mount(entry)
        else:
            self.call_after_refresh(self._mount_process_child, group, body, entry)
        self._scroll_to_end_if_following()

    def _mount_process_child(
        self, group: Collapsible, body: Vertical, entry: Widget
    ) -> None:
        if not group.is_attached:
            return
        if body.is_attached:
            body.mount(entry)
        else:
            self.call_after_refresh(self._mount_process_child, group, body, entry)

    def _finish_process_group(self, elapsed: float, *, failed: bool) -> None:
        group = self._process_group
        if group is None:
            return
        if not self._process_reasoning_count and not self._process_tool_count:
            self._forget_entry(group)
            group.remove()
        else:
            group.collapsed = not (failed or self._process_failed)
            group.title = self._process_title(
                elapsed=elapsed,
                finished=True,
                failed=failed,
            )
        self._process_group = None
        self._process_body = None

    def _refresh_activity_line(self) -> None:
        if self._activity is None:
            return
        self._activity_ticks += 1
        elapsed = time.monotonic() - self._activity_started
        line = f"▸ {self._activity_phase} · {elapsed:.1f}s"
        if self._turn_started is not None:
            line = f"{line}｜本轮 {time.monotonic() - self._turn_started:.1f}s"
        if self._activity_detail and (
            self._activity_ticks % ACTIVITY_DETAIL_TICKS == 0 or not self._shown_detail
        ):
            self._shown_detail = self._activity_detail
        if self._shown_detail:
            line = f"{line}｜{self._shown_detail}"
        self._activity.update(Text(line))

    def _make_tool_body(
        self,
        content: str,
        *,
        arguments: str | None = None,
        output_path: str | None = None,
    ) -> tuple[Vertical, Static, ToolOutputButton]:
        body = Static(
            _tool_body_text(content, arguments), classes="tool-body entry-body"
        )
        open_button = ToolOutputButton(output_path or "")
        open_button.display = bool(output_path)
        actions = Horizontal(open_button, classes="tool-actions")
        return (
            Vertical(body, actions, classes="tool-entry-body"),
            body,
            open_button,
        )

    def add_tool_call(self, name: str, arguments: str) -> None:
        """调用先挂一条收起条目，回执到达时补进同一条：一次调用只占一行。"""
        arguments = redact_text(arguments)
        preview = _truncate_text(arguments, MAX_TOOL_TITLE_ARGUMENT)
        tag = f"[工具] {name} {preview}".rstrip()
        container, body, open_button = self._make_tool_body("", arguments=arguments)
        entry = Collapsible(container, title=tag, collapsed=True, classes="entry tool")
        self._pending_tool = entry
        self._pending_tool_tag = tag
        self._pending_tool_arguments = arguments
        self._pending_tool_body = body
        self._pending_tool_open_button = open_button
        self._commit_reasoning()
        self._mount_process_entry(entry, "tool")

    def add_tool_result(
        self, content: str, *, result: ToolResult | None = None
    ) -> None:
        """回执补进对应调用条目；结构化状态与完整输出位置保留给展示层。"""
        content = redact_text(content)
        entry = self._pending_tool
        body = self._pending_tool_body
        open_button = self._pending_tool_open_button
        tag = self._pending_tool_tag
        arguments = self._pending_tool_arguments
        self._pending_tool = None
        self._pending_tool_body = None
        self._pending_tool_open_button = None
        self._pending_tool_tag = ""
        self._pending_tool_arguments = ""
        if result is not None:
            tag = f"{tag} {_tool_status(result)}"
        state_class = _tool_state_class(result)
        if result is not None and not result.ok:
            self._process_failed = True
            self._process_failure_count += 1
            if self._process_group is not None:
                self._process_group.collapsed = False
                self._process_group.title = self._process_title()
        if entry is None or body is None:
            container, _, _ = self._make_tool_body(
                content, output_path=result.output_path if result else None
            )
            standalone = Collapsible(
                container,
                title=_collapsed_title(
                    f"[结果] {_tool_status(result)}" if result else "[结果]",
                    content,
                ),
                collapsed=True,
                classes="entry tool-result",
            )
            if state_class:
                standalone.add_class(state_class)
            self._commit_reasoning()
            self._mount_process_entry(standalone, "tool")
            return
        for class_name in _TOOL_STATE_CLASSES:
            entry.remove_class(class_name)
        if state_class:
            entry.add_class(state_class)
        entry.title = _collapsed_title(tag, content)
        body.update(_tool_body_text(content, arguments))
        if result is not None and result.output_path and open_button is not None:
            open_button.output_path = result.output_path
            open_button.display = True

    def _collapsed_entry(self, title: str, body: str, kind: str) -> Collapsible:
        """收起态条目：只占标题一行，正文留到展开才参与布局。"""
        return Collapsible(
            Static(
                Text(_truncate_text(body, MAX_ENTRY_BODY)),
                classes=f"{kind}-body entry-body",
            ),
            title=title,
            collapsed=True,
            classes=f"entry {kind}",
        )

    def add_error(self, text: str) -> None:
        self._add_entry(f"[错误] {redact_text(text)}", "error")

    def add_notice(self, text: str) -> None:
        self._add_entry(f"[提示] {redact_text(text)}", "notice")

    def _add_entry(self, content: str, entry_kind: str) -> Static:
        return self._mount_entry(
            Static(_entry_text(content, entry_kind), classes=f"entry {entry_kind}")
        )

    def _mount_entry(self, entry: EntryWidget) -> EntryWidget:
        """终结当前阶段的条目：定稿助手条目、摘除活动行，再挂载保证活动行只在末尾。"""
        self.clear_activity()
        self._finish_assistant_message()
        self._mount_last(entry)
        self._scroll_to_end_if_following()
        return entry

    def _mount_record(self, entry: EntryWidget) -> EntryWidget:
        """阶段内的进度条目：先折好思考全文，活动行只挪到末尾，实例与计时都保住。"""
        self._commit_reasoning()
        self._finish_assistant_message()
        self._mount_last(entry)
        self._scroll_to_end_if_following()
        return entry

    def _mount_last(self, entry: EntryWidget) -> None:
        """挂在对话区末尾并维持可见条目上限，活动行始终保持在最后。"""
        self.mount(entry)
        self._entries.append(entry)
        self._trim_entries()
        if self._activity is not None:
            self.move_child(self._activity, after=entry)

    def _forget_entry(self, entry: Widget) -> None:
        if entry in self._entries:
            self._entries.remove(entry)

    def _trim_entries(self) -> None:
        protected = {
            self._assistant,
            self._activity,
            self._pending_tool,
            self._process_group,
        }
        records: list[TranscriptRecord] = []
        while len(self._entries) > MAX_TRANSCRIPT_ENTRIES:
            oldest = next(
                (entry for entry in self._entries if entry not in protected),
                None,
            )
            if oldest is None:
                break
            if not oldest.is_mounted:
                self._schedule_trim()
                break
            records.append(self._archive_record(oldest))
            self._forget_entry(oldest)
            oldest.remove()
            self._archived_count += 1
        if records and self._archive is not None:
            try:
                self._archive.append(records)
            except OSError:
                self._archive_failed = True
        self._refresh_archive_notice()

    def _schedule_trim(self) -> None:
        if self._trim_scheduled:
            return
        self._trim_scheduled = True
        self.call_after_refresh(self._trim_mounted_entries)

    def _trim_mounted_entries(self) -> None:
        self._trim_scheduled = False
        self._trim_entries()

    def _archive_record(self, entry: Widget) -> TranscriptRecord:
        if "process-group" in entry.classes:
            kind = "process"
        else:
            kind = next(
                (
                    name
                    for name in (
                        "user",
                        "assistant",
                        "tool",
                        "reasoning",
                        "error",
                        "notice",
                    )
                    if name in entry.classes
                ),
                "entry",
            )
        if isinstance(entry, AssistantEntry):
            title = ""
            body = entry.plain_text
        elif isinstance(entry, Collapsible):
            title = entry.title
            if "process-group" in entry.classes:
                sections = []
                for child in entry.query(Collapsible):
                    child_body = child.query_one(".entry-body", Static)
                    sections.append(f"{child.title}\n{_static_text(child_body)}")
                body = "\n\n".join(sections)
            else:
                body = _static_text(entry.query_one(".entry-body", Static))
        else:
            title = ""
            body = _static_text(entry)
        return {
            "kind": kind,
            "title": redact_text(title),
            "body": redact_text(body),
        }

    def _refresh_archive_notice(self) -> None:
        if self._archive_notice is None or not self._archived_count:
            return
        if self._archive is None:
            text = f"已移除 {self._archived_count} 条较早记录（未启用归档）"
        else:
            text = f"已归档 {self._archived_count} 条较早记录：{self._archive.path}"
        if self._archive_failed:
            text += "（归档写入失败）"
        self._archive_notice.update(Text(text))
        self._archive_notice.display = True


class ComposerInput(TextArea):
    """任务输入框：Enter 发送，Shift+Enter / Ctrl+J 换行，Tab 补全斜杠命令。"""

    BINDINGS = [
        Binding("enter", "submit", "发送", priority=True),
        Binding("shift+enter", "insert_newline", "换行", show=False, priority=True),
        Binding("ctrl+j", "insert_newline", "换行", show=False, priority=True),
        Binding("tab", "complete_suggestion", "补全命令", show=False),
        Binding("up", "previous_suggestion", "上一候选", show=False),
        Binding("down", "next_suggestion", "下一候选", show=False),
    ]

    def _composer(self) -> Composer:
        node = self.parent
        while node is not None:
            if isinstance(node, Composer):
                return node
            node = node.parent
        raise RuntimeError("ComposerInput 必须挂载在 Composer 内。")

    def action_submit(self) -> None:
        if self._composer().accept_suggestion():
            return
        self.post_message(Composer.Submitted())

    def action_insert_newline(self) -> None:
        start, end = self.selection
        self.replace("\n", start, end, maintain_selection_offset=False)

    def action_complete_suggestion(self) -> None:
        if not self._composer().accept_suggestion():
            self.screen.focus_next()

    def action_previous_suggestion(self) -> None:
        if not self._composer().move_suggestion(-1):
            self.action_cursor_up()

    def action_next_suggestion(self) -> None:
        if not self._composer().move_suggestion(1):
            self.action_cursor_down()


class Composer(Vertical):
    """底部输入区：斜杠命令候选与带边框输入框。"""

    class Submitted(Message):
        """用户提交当前任务。"""

    DEFAULT_CSS = """
    Composer {
        height: auto;
        padding: 0 1;
    }
    Composer #composer-suggestions {
        height: auto;
        padding: 0 1;
        color: $text-muted;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    Composer #composer-frame {
        height: auto;
        border-top: solid $foreground;
        border-bottom: solid $foreground;
    }
    Composer #composer-row {
        height: auto;
    }
    Composer #composer-prompt {
        width: 2;
        height: 1;
        color: $accent;
        text-style: bold;
    }
    Composer TextArea {
        width: 1fr;
        height: 5;
        border: none;
        padding: 0;
        background: transparent;
    }
    Composer TextArea:focus {
        border: none;
    }
    Composer TextArea .text-area--placeholder {
        color: ansi_bright_black;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._completion_matches: tuple[tuple[str, str], ...] = ()
        self._completion_index = 0

    def compose(self) -> ComposeResult:
        yield Static(Text(""), id="composer-suggestions")
        with Vertical(id="composer-frame"):
            with Horizontal(id="composer-row"):
                yield Static(">", id="composer-prompt")
                yield ComposerInput(
                    id="composer-input",
                    placeholder="输入任务，Enter 发送 / Ctrl+J 换行",
                )

    def on_mount(self) -> None:
        self._update_input_height()
        self._refresh_completions(reset_index=True)

    def on_resize(self, event: Resize) -> None:
        self._update_input_height()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id == "composer-input":
            self._refresh_completions(reset_index=True)

    def _update_input_height(self) -> None:
        width = self.app.size.width if self.is_mounted else self.size.width
        height = 3 if width < 60 else 5
        self.query_one("#composer-input", TextArea).styles.height = height

    @property
    def has_suggestions(self) -> bool:
        return bool(self._completion_matches)

    def _refresh_completions(self, *, reset_index: bool) -> None:
        matches = _matching_slash_commands(self.text)
        if reset_index:
            self._completion_index = 0
        self._completion_matches = matches
        self._completion_index = min(self._completion_index, max(len(matches) - 1, 0))
        self._render_completions()

    def _render_completions(self) -> None:
        widget = self.query_one("#composer-suggestions", Static)
        if not self._completion_matches:
            widget.update(Text(""))
            widget.display = False
            return
        text = Text()
        for index, (name, description) in enumerate(self._completion_matches):
            if index:
                text.append("\n")
            selected = index == self._completion_index
            marker = "› " if selected else "  "
            text.append(f"{marker}{name}", style="bold reverse" if selected else "bold")
            text.append(
                f"  {description}",
                style="reverse" if selected else "dim",
            )
        widget.update(text)
        widget.display = True

    def move_suggestion(self, delta: int) -> bool:
        if not self._completion_matches:
            return False
        count = len(self._completion_matches)
        self._completion_index = (self._completion_index + delta) % count
        self._render_completions()
        return True

    def accept_suggestion(self) -> bool:
        if not self._completion_matches:
            return False
        name = self._completion_matches[self._completion_index][0]
        input_widget = self.query_one("#composer-input", ComposerInput)
        input_widget.load_text(name)
        input_widget.move_cursor(input_widget.document.end)
        self._completion_matches = ()
        self._completion_index = 0
        self._render_completions()
        input_widget.focus()
        return True

    def dismiss_suggestions(self) -> bool:
        if not self._completion_matches:
            return False
        self._completion_matches = ()
        self._completion_index = 0
        self._render_completions()
        return True

    @property
    def text(self) -> str:
        return self.query_one("#composer-input", TextArea).text

    def clear_input(self) -> None:
        """清空当前输入。"""
        self.query_one("#composer-input", TextArea).clear()

    def set_input_text(self, text: str) -> None:
        """恢复指定输入，并把光标放到末尾。"""
        self.query_one("#composer-input", TextArea).load_text(text)

    def consume_input_text(self) -> str:
        """取出当前输入并清空。"""
        text = self.text
        self.clear_input()
        return text

    def focus_input(self) -> None:
        """把键盘焦点放回输入框。"""
        self.query_one("#composer-input", TextArea).focus()


class ApprovalScreen(ModalScreen[ApprovalDecision]):
    """命令或文件变更审批窗口：默认选中 Allow once，Esc 拒绝当次审批。"""

    # 输入框挂载时不能被自动聚焦，否则数字键会被它吞掉、选项无法用键盘选。
    AUTO_FOCUS = "#approval-options"

    BINDINGS = [
        Binding("escape", "deny", "Deny", show=False),
        Binding("enter", "confirm", "Confirm", show=False),
        Binding("up", "move_selection(-1)", "Up", show=False),
        Binding("down", "move_selection(1)", "Down", show=False),
        Binding("1", "choose(0)", "Option 1", show=False),
        Binding("2", "choose(1)", "Option 2", show=False),
        Binding("3", "choose(2)", "Option 3", show=False),
        Binding("4", "choose(3)", "Option 4", show=False),
    ]

    DEFAULT_CSS = """
    ApprovalScreen {
        padding: 0 1;
    }
    ApprovalScreen #approval-dialog {
        dock: bottom;
        width: 100%;
        height: auto;
        max-height: 100%;
        background: $surface;
    }
    ApprovalScreen #approval-tool,
    ApprovalScreen #approval-file,
    ApprovalScreen #approval-cwd,
    ApprovalScreen #approval-purpose,
    ApprovalScreen #approval-summary,
    ApprovalScreen #approval-overflow {
        color: $text-muted;
    }
    ApprovalScreen #approval-tool,
    ApprovalScreen #approval-file,
    ApprovalScreen #approval-cwd,
    ApprovalScreen #approval-purpose,
    ApprovalScreen #approval-summary,
    ApprovalScreen #approval-command,
    ApprovalScreen #approval-diff {
        height: auto;
        text-wrap: wrap;
    }
    ApprovalScreen #approval-gap-top,
    ApprovalScreen #approval-gap-bottom,
    ApprovalScreen #approval-overflow,
    ApprovalScreen #approval-question {
        height: 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    ApprovalScreen #approval-preview {
        height: auto;
        overflow-y: auto;
    }
    ApprovalScreen #approval-options {
        height: auto;
    }
    ApprovalScreen #approval-options Static {
        height: auto;
        text-wrap: wrap;
    }
    ApprovalScreen #approval-options Static.selected {
        text-style: bold;
    }
    ApprovalScreen #approval-feedback {
        height: 1;
    }
    """

    def __init__(
        self,
        request: ApprovalRequest,
        *,
        workspace_root: Path | str,
        request_id: str = "",
        on_confirmed: Callable[[str], bool] | None = None,
        on_abandoned: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(request, (BashApprovalRequest, WriteApprovalRequest)):
            raise TypeError(f"不支持的审批请求类型：{type(request).__name__}")
        self._request = request
        self._workspace_root = workspace_root
        self._request_id = request_id
        self._on_confirmed = on_confirmed
        self._on_abandoned = on_abandoned
        self._options = (
            WRITE_APPROVAL_OPTIONS
            if isinstance(request, WriteApprovalRequest)
            else BASH_APPROVAL_OPTIONS
        )
        self._finished = False
        self._selected = 0
        self._feedback_active = False

    def compose(self) -> ComposeResult:
        request = self._request
        is_write = isinstance(request, WriteApprovalRequest)
        with Vertical(id="approval-dialog"):
            yield Static(Text(f"Tool: {request.tool_name}"), id="approval-tool")
            yield Static(Text(""), id="approval-gap-top")
            if is_write and request.target:
                yield Static(
                    Text(redact_text(f"File: {request.target}")), id="approval-file"
                )
            cwd_text, _ = format_cwd(request, self._workspace_root)
            if cwd_text:
                yield Static(
                    Text(redact_text(f"Cwd: {cwd_text}")), id="approval-cwd"
                )
            with VerticalScroll(id="approval-preview") as preview:
                if is_write:
                    yield Static(
                        Text(redact_text(request.summary)), id="approval-summary"
                    )
                    yield Static(
                        Text(number_diff_lines(redact_text(request.diff).rstrip("\n"))),
                        id="approval-diff",
                    )
                else:
                    if request.description:
                        yield Static(
                            Text(redact_text(request.description)),
                            id="approval-purpose",
                        )
                    yield Static(
                        Text(redact_text(f"Command: {request.command}")),
                        id="approval-command",
                    )
            preview.can_focus = False
            yield Static(Text(""), id="approval-overflow")
            yield Static(
                Text(
                    WRITE_APPROVAL_QUESTION if is_write else BASH_APPROVAL_QUESTION
                ),
                id="approval-question",
            )
            yield Static(Text(""), id="approval-gap-bottom")
            with Vertical(id="approval-options"):
                for index in range(len(self._options)):
                    yield Static(Text(""), id=f"approval-option-{index}")
                yield Input(id="approval-feedback")

    def on_mount(self) -> None:
        self.query_one("#approval-feedback", Input).display = False
        self._refresh_options()
        self._update_layout()
        if self._finished:
            return
        if self._on_confirmed is not None and self._request_id:
            if not self._on_confirmed(self._request_id):
                self.call_after_refresh(self._finish, ApprovalDecision(approved=False))

    def on_resize(self, event: Resize) -> None:
        self._update_layout()

    def on_unmount(self) -> None:
        """窗口在未决时被卸载：交回决定权，避免工作线程永久阻塞。"""
        if not self._finished and self._on_abandoned is not None:
            self._on_abandoned()

    def _update_layout(self) -> None:
        """矮终端先舍弃空行，再舍弃说明与问句；命令原文与选项区始终保留。"""
        height = self.size.height
        for gap in self.query("#approval-gap-top, #approval-gap-bottom"):
            gap.display = height >= COMPACT_APPROVAL_HEIGHT
        self.query_one("#approval-question", Static).display = (
            height >= TINY_APPROVAL_HEIGHT
        )
        for widget in self.query("#approval-purpose, #approval-summary"):
            widget.display = height >= TINY_APPROVAL_HEIGHT
        self._after_refresh(self._fit_preview)

    def _after_refresh(self, callback: Callable[[], None]) -> None:
        """窗口被卸载后排队的刷新回调直接跳过，此时子组件已不存在。"""

        def run() -> None:
            if self.query("#approval-dialog"):
                callback()

        self.call_after_refresh(run)

    def _fit_preview(self) -> None:
        """先把命令块压到一行量出其余行高，再把剩余高度分给它。"""
        self.query_one("#approval-preview", VerticalScroll).styles.max_height = 1
        self._after_refresh(self._apply_preview_height)

    def _apply_preview_height(self) -> None:
        dialog = self.query_one("#approval-dialog", Vertical)
        preview = self.query_one("#approval-preview", VerticalScroll)
        others = sum(
            child.region.height
            for child in dialog.children
            if child is not preview and child.display
        )
        available = self.size.height - others
        preview.styles.max_height = max(
            1, min(MAX_APPROVAL_PREVIEW_HEIGHT, available)
        )
        self._after_refresh(self._update_overflow_hint)

    def _update_overflow_hint(self) -> None:
        preview = self.query_one("#approval-preview", VerticalScroll)
        hidden = preview.virtual_size.height - preview.size.height
        self.query_one("#approval-overflow", Static).update(
            Text(f"… ({hidden} more lines)" if hidden > 0 else "")
        )

    def _refresh_options(self) -> None:
        for index, (label, _) in enumerate(self._options):
            marker = "❯" if index == self._selected else " "
            widget = self.query_one(f"#approval-option-{index}", Static)
            widget.update(Text(f"  {marker} {index + 1}. {label}"))
            widget.set_class(index == self._selected, "selected")

    def _finish(self, decision: ApprovalDecision) -> None:
        if self._finished:
            return
        self._finished = True
        self.dismiss(decision)

    def _activate(self, kind: ApprovalOptionKind) -> None:
        if kind == "feedback":
            self._enter_feedback()
        elif kind == "always":
            self._finish(ApprovalDecision(approved=True, persist="user"))
        elif kind == "allow":
            self._finish(ApprovalDecision(approved=True))
        else:
            self._finish(ApprovalDecision(approved=False))

    def _enter_feedback(self) -> None:
        self._feedback_active = True
        box = self.query_one("#approval-feedback", Input)
        box.display = True
        box.focus()
        self._update_layout()

    def _exit_feedback(self) -> None:
        self._feedback_active = False
        box = self.query_one("#approval-feedback", Input)
        box.value = ""
        box.display = False
        self.set_focus(None)
        self._update_layout()

    def action_move_selection(self, delta: int) -> None:
        if self._feedback_active:
            return
        self._selected = (self._selected + delta) % len(self._options)
        self._refresh_options()

    def action_choose(self, index: int) -> None:
        if self._feedback_active or index >= len(self._options):
            return
        self._selected = index
        self._refresh_options()
        self._activate(self._options[index][1])

    def action_confirm(self) -> None:
        if self._feedback_active:
            return
        self._activate(self._options[self._selected][1])

    def action_deny(self) -> None:
        if self._feedback_active:
            self._exit_feedback()
            return
        self._finish(ApprovalDecision(approved=False))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if not self._feedback_active:
            return
        self._finish(
            ApprovalDecision(approved=False, feedback=event.value.strip())
        )
