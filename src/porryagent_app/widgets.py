"""终端界面组件：状态区、对话区、输入区与命令审批窗口。"""

from __future__ import annotations
import time
from pathlib import Path
from string import ascii_letters, digits
from typing import TypeVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Collapsible, Label, Static, TextArea

from porry_agent.command_runner import CommandRequest

EntryWidget = TypeVar("EntryWidget", bound=Widget)

MAX_TOOL_TITLE_ARGUMENT = 60
MAX_ENTRY_TITLE = 80
MAX_ENTRY_BODY = 32_000
TRUNCATION_MARK = "…（已截断）"
MAX_ACTIVITY_DETAIL = 30
ACTIVITY_DETAIL_TICKS = 3
REASONING_PHASE = "思考中"
ASSISTANT_FLUSH_INTERVAL = 0.05
ASSISTANT_CHARS_PER_TICK = 3
ASSISTANT_MAX_CHARS_PER_TICK = 12
ASSISTANT_CATCHUP_DIVISOR = 8

SANDBOX_WARNING = "命令不是操作系统沙箱，可能修改文件、启动子进程或访问网络。"

ASCII_WORD_CHARS = frozenset(ascii_letters + digits + "_-")
LINE_BREAK_TABLE = str.maketrans("\n\r\t\v\f", "     ")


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


def _collapsed_title(tag: str, content: str) -> str:
    """收起态标题：规模在前、首行摘要在后，窄终端裁掉的只会是摘要而不是规模。"""
    lines = content.splitlines()
    summary = next((line.strip() for line in lines if line.strip()), "")
    head = f"{tag} "
    if summary and (len(lines) > 1 or len(content) > MAX_ENTRY_TITLE):
        head = f"{head}共 {len(lines)} 行 {len(content)} 字｜"
    return f"{head}{_truncate_text(summary or '（空）', MAX_ENTRY_TITLE)}"


class StatusBar(Static):
    """顶部状态区：模型、默认厂商、工作目录与当前状态。"""

    DEFAULT_CSS = """
    StatusBar {
        height: auto;
        padding: 0 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    """

    def __init__(self, *, model: str, vendor: str | None, workspace: Path) -> None:
        super().__init__(Text(""))
        self._model = model
        self._vendor = vendor or "未设置"
        self._workspace = str(workspace)
        self._state = "空闲"
        self._refresh_status()

    def set_state_label(self, label: str) -> None:
        self._state = label
        self._refresh_status()

    def _refresh_status(self) -> None:
        """状态与模型放最前：窄终端裁掉的是尾部的工作目录，不是当前状态。"""
        self.update(
            Text(
                f"状态：{self._state}｜模型：{self._model}｜"
                f"默认厂商：{self._vendor}｜工作目录：{self._workspace}"
            )
        )


class Transcript(VerticalScroll):
    """对话区：按条目追加，内容按纯文本渲染，不解析 Markup。"""

    DEFAULT_CSS = """
    Transcript {
        height: 1fr;
        padding: 0 1;
    }
    Transcript .entry {
        height: auto;
    }
    Transcript Collapsible {
        padding-bottom: 0;
        padding-left: 0;
        border-top: none;
    }
    Transcript Collapsible > Contents {
        padding: 0 0 0 2;
    }
    Transcript .activity {
        color: $text-muted;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._assistant: Static | None = None
        self._assistant_text = ""
        self._assistant_pending = ""
        self._assistant_timer: Timer | None = None
        self._assistant_closed = False
        self._reasoning_text = ""
        self._reasoning_tail = ""
        self._activity: Static | None = None
        self._activity_phase = ""
        self._activity_detail = ""
        self._shown_detail = ""
        self._activity_ticks = 0
        self._activity_started = 0.0
        self._activity_timer: Timer | None = None
        self._pending_tool: Collapsible | None = None
        self._pending_tool_body: Static | None = None
        self._pending_tool_tag = ""
        self._pending_tool_arguments = ""

    def add_user_message(self, text: str) -> None:
        self._add_entry(f"你：{text}", "user")

    def begin_assistant_message(self) -> None:
        self._assistant = self._add_entry("助手：", "assistant")

    def append_assistant_text(self, fragment: str) -> None:
        """接住流式片段：上一段已定稿或没有条目时另起一条，其余交给节拍出字。"""
        if self._assistant is None or self._assistant_closed:
            self.begin_assistant_message()
        self._assistant_pending += fragment
        if not self._assistant_text:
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
        self._assistant_text += self._assistant_pending[:take]
        self._assistant_pending = self._assistant_pending[take:]
        self._assistant.update(Text(f"助手：{self._assistant_text}"))
        self.scroll_end(animate=False)

    def end_assistant_message(self) -> None:
        """本轮正文结束：不再接收片段，已积压的内容由节拍继续打完。"""
        if self._assistant is None:
            return
        if not self._assistant_text and not self._assistant_pending:
            self._finish_assistant_message()
            return
        self._assistant_closed = True

    def _finish_assistant_message(self) -> None:
        """定稿当前条目：剩余片段一次性上屏、停表、空条目移除。"""
        self._stop_assistant_timer()
        if self._assistant is not None:
            if self._assistant_pending:
                self._assistant_text += self._assistant_pending
                self._assistant_pending = ""
                self._assistant.update(Text(f"助手：{self._assistant_text}"))
            if not self._assistant_text:
                self._assistant.remove()
        self._assistant = None
        self._assistant_text = ""
        self._assistant_pending = ""
        self._assistant_closed = False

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
        self.scroll_end(animate=False)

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
        self._mount_last(
            self._collapsed_entry(_collapsed_title("[思考]", text), text, "reasoning")
        )

    def _refresh_activity_line(self) -> None:
        if self._activity is None:
            return
        self._activity_ticks += 1
        elapsed = time.monotonic() - self._activity_started
        line = f"{self._activity_phase} · {elapsed:.1f}s"
        if self._activity_detail and (
            self._activity_ticks % ACTIVITY_DETAIL_TICKS == 0 or not self._shown_detail
        ):
            self._shown_detail = self._activity_detail
        if self._shown_detail:
            line = f"{line}｜{self._shown_detail}"
        self._activity.update(Text(line))

    def add_tool_call(self, name: str, arguments: str) -> None:
        """调用先挂一条收起条目，回执到达时补进同一条：一次调用只占一行。"""
        preview = _truncate_text(arguments, MAX_TOOL_TITLE_ARGUMENT)
        tag = f"[tool] {name} {preview}".rstrip()
        body = Static(
            Text(_truncate_text(f"参数：{arguments}", MAX_ENTRY_BODY)),
            classes="tool-body entry-body",
        )
        entry = Collapsible(body, title=tag, collapsed=True, classes="entry tool")
        self._pending_tool = entry
        self._pending_tool_tag = tag
        self._pending_tool_arguments = arguments
        self._pending_tool_body = body
        self._mount_record(entry)

    def add_tool_result(self, content: str) -> None:
        """回执补进对应的调用条目；没有待补条目时退化为独立的结果条目。"""
        entry = self._pending_tool
        body = self._pending_tool_body
        tag = self._pending_tool_tag
        arguments = self._pending_tool_arguments
        self._pending_tool = None
        self._pending_tool_body = None
        self._pending_tool_tag = ""
        self._pending_tool_arguments = ""
        if entry is None or body is None:
            self._mount_record(
                self._collapsed_entry(
                    _collapsed_title("[result]", content), content, "tool-result"
                )
            )
            return
        entry.title = _collapsed_title(tag, content)
        body.update(
            Text(
                _truncate_text(
                    f"参数：{arguments}\n\n结果：\n{content}", MAX_ENTRY_BODY
                )
            )
        )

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
        self._add_entry(f"[错误] {text}", "error")

    def add_notice(self, text: str) -> None:
        self._add_entry(f"[提示] {text}", "notice")

    def _add_entry(self, content: str, entry_kind: str) -> Static:
        return self._mount_entry(Static(Text(content), classes=f"entry {entry_kind}"))

    def _mount_entry(self, entry: EntryWidget) -> EntryWidget:
        """终结当前阶段的条目：定稿助手条目、摘除活动行，再挂载保证活动行只在末尾。"""
        self.clear_activity()
        self._finish_assistant_message()
        self.mount(entry)
        self.scroll_end(animate=False)
        return entry

    def _mount_record(self, entry: EntryWidget) -> EntryWidget:
        """阶段内的进度条目：先折好思考全文，活动行只挪到末尾，实例与计时都保住。"""
        self._commit_reasoning()
        self._finish_assistant_message()
        self._mount_last(entry)
        self.scroll_end(animate=False)
        return entry

    def _mount_last(self, entry: EntryWidget) -> None:
        """挂在对话区末尾，活动行紧跟其后，保证活动行始终是最后一行。"""
        self.mount(entry)
        if self._activity is not None:
            self.move_child(self._activity, after=entry)


class ComposerInput(TextArea):
    """任务输入框：Enter 发送，Ctrl+J 换行。"""

    BINDINGS = [
        Binding("enter", "submit", "发送", priority=True),
        Binding("ctrl+j", "insert_newline", "换行", show=False, priority=True),
    ]

    def action_submit(self) -> None:
        self.post_message(Composer.Submitted())

    def action_insert_newline(self) -> None:
        start, end = self.selection
        self.replace("\n", start, end, maintain_selection_offset=False)


class Composer(Vertical):
    """底部输入区：多行输入加发送按钮。"""

    class Submitted(Message):
        """用户提交当前任务。"""

    DEFAULT_CSS = """
    Composer {
        height: auto;
        padding: 0 1;
    }
    Composer TextArea {
        height: 5;
    }
    Composer #composer-send {
        width: 12;
    }
    """

    def compose(self) -> ComposeResult:
        yield ComposerInput(
            id="composer-input",
            placeholder="输入任务，Enter 发送 / Ctrl+J 换行",
        )
        yield Button("发送", id="composer-send")

    @property
    def text(self) -> str:
        return self.query_one("#composer-input", TextArea).text

    def consume_input_text(self) -> str:
        """取出当前输入并清空。"""
        area = self.query_one("#composer-input", TextArea)
        text = area.text
        area.clear()
        return text

    def set_enabled(self, enabled: bool) -> None:
        """启用或禁用输入与发送。"""
        self.query_one("#composer-input", TextArea).disabled = not enabled
        self.query_one("#composer-send", Button).disabled = not enabled

    def focus_input(self) -> None:
        """把键盘焦点放回输入框。"""
        self.query_one("#composer-input", TextArea).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "composer-send":
            self.post_message(self.Submitted())


class ApprovalScreen(ModalScreen[bool]):
    """命令审批窗口：默认拒绝，Esc 等同拒绝。"""

    BINDINGS = [Binding("escape", "deny", "拒绝")]

    DEFAULT_CSS = """
    ApprovalScreen {
        align: center middle;
    }
    ApprovalScreen #approval-dialog {
        width: 70%;
        max-width: 80;
        height: auto;
        padding: 1 2;
        background: $surface;
        border: thick $background 80%;
    }
    ApprovalScreen #approval-buttons {
        height: auto;
        align: right middle;
    }
    """

    def __init__(self, request: CommandRequest) -> None:
        super().__init__()
        self._request = request

    def compose(self) -> ComposeResult:
        with Vertical(id="approval-dialog"):
            yield Label("允许执行该命令？")
            yield Static(Text(f"工作目录：{self._request.cwd}"))
            yield Static(Text(f"命令：{self._request.argv!r}"))
            yield Static(Text(SANDBOX_WARNING))
            with Horizontal(id="approval-buttons"):
                yield Button("拒绝", id="approval-deny", variant="error")
                yield Button("允许", id="approval-allow", variant="success")

    def on_mount(self) -> None:
        self.query_one("#approval-deny", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approval-allow")

    def action_deny(self) -> None:
        self.dismiss(False)
