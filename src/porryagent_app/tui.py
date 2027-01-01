"""终端界面应用：状态机、单个 Agent 工作线程、审批接线与优雅退出。"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Literal

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static, TextArea
from textual.message import Message as TextualMessage

from porry_agent.approval import ApprovalDecision, ApprovalRequest
from porry_agent.approval_store import ApprovalStore
from porry_agent.config import Settings
from porry_agent.logging_setup import default_log_path
from porry_agent.loop import LoopError, LoopResult, run_loop
from porry_agent.messages import Message, ToolCall
from porry_agent.provider import ProviderError
from porry_agent.runtime import Runtime, build_runtime
from porry_agent.stream_events import ReasoningDelta, StreamProgress
from porry_agent.tools import ToolResult, make_executor
from porryagent_app.approval import (
    ApprovalBridge,
    ApprovalTicket,
)
from porryagent_app.clipboard import copy_to_system_clipboard
from porryagent_app.welcome import build_welcome_info
from porryagent_app.widgets import (
    SLASH_COMMANDS,
    ApprovalScreen,
    Composer,
    StatusBar,
    Transcript,
)

TuiState = Literal["idle", "running", "awaiting_approval", "cancelling", "exiting"]

STATE_LABELS: dict[TuiState, str] = {
    "idle": "空闲",
    "running": "运行中",
    "awaiting_approval": "Awaiting approval",
    "cancelling": "正在取消",
    "exiting": "正在退出",
}

SHORTCUT_HINT = "Ctrl+C 复制｜Ctrl+Q 退出"

EXIT_NOTICE = "已请求退出，正在取消当前操作。"
CANCEL_NOTICE = "已取消当前轮次。"
FAILED_TURN_NOTICE = "本轮未完成，以上输出不会作为上下文发送给模型。"
APPROVAL_OPEN_FAILED_NOTICE = "审批窗口打开失败，操作已拒绝。"
CLEAR_NOTICE = "会话已清空。"
CLEAR_BUSY_NOTICE = "当前轮次结束后再清空会话。"
RETRY_BUSY_NOTICE = "当前轮次结束后再重试。"
RETRY_NONE_NOTICE = "当前没有可重试的失败轮次。"
COPY_EMPTY_NOTICE = "当前没有可复制的助手回复。"
UNKNOWN_COMMAND_NOTICE = (
    "未知命令，可用：" + "、".join(name for name, _ in SLASH_COMMANDS) + "。"
)
STREAM_BUFFER_INTERVAL = 0.05

logger = logging.getLogger(__name__)


class UiAssistantText(TextualMessage):
    """工作线程投递的流式文本片段。"""

    def __init__(self, fragment: str, transcript: Transcript) -> None:
        super().__init__()
        self.fragment = fragment
        self.transcript = transcript


class UiToolCall(TextualMessage):
    """工作线程投递的工具调用。"""

    def __init__(self, name: str, arguments: str, transcript: Transcript) -> None:
        super().__init__()
        self.name = name
        self.arguments = arguments
        self.transcript = transcript


class UiToolResult(TextualMessage):
    """工作线程投递的结构化工具结果。"""

    def __init__(self, result: ToolResult, transcript: Transcript) -> None:
        super().__init__()
        self.result = result
        self.transcript = transcript


class UiActivity(TextualMessage):
    """工作线程投递的当前阶段，用于对话区活动行。"""

    def __init__(self, phase: str, transcript: Transcript, detail: str = "") -> None:
        super().__init__()
        self.phase = phase
        self.detail = detail
        self.transcript = transcript


class UiReasoningDelta(TextualMessage):
    """工作线程投递的思考片段，全文由对话区累积后折叠回看。"""

    def __init__(self, fragment: str, transcript: Transcript) -> None:
        super().__init__()
        self.fragment = fragment
        self.transcript = transcript


class UiTurnFinished(TextualMessage):
    """工作线程投递的本轮正常结束。"""

    def __init__(self, result: LoopResult) -> None:
        super().__init__()
        self.result = result


class UiTurnFailed(TextualMessage):
    """工作线程投递的本轮失败。"""

    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message


class UiApprovalRequested(TextualMessage):
    """工作线程投递的审批请求。"""

    def __init__(self, ticket: ApprovalTicket) -> None:
        super().__init__()
        self.ticket = ticket


class UiApprovalNotice(TextualMessage):
    """工作线程投递的审批提示：命中长期授权或未能持久化。"""

    def __init__(self, message: str, transcript: Transcript) -> None:
        super().__init__()
        self.message = message
        self.transcript = transcript


class _StreamEventBuffer:
    """在工作线程按时间窗口合并流式片段，终态与工具事件前强制冲刷。"""

    def __init__(
        self,
        post_message: Callable[[TextualMessage], bool],
        transcript: Transcript,
    ) -> None:
        self._post_message = post_message
        self._transcript = transcript
        self._lock = threading.Lock()
        self._pending: list[tuple[str, str]] = []
        self._timer: threading.Timer | None = None
        self._generation = 0
        self._closed = False

    def append_assistant(self, fragment: str) -> None:
        self._append("assistant", fragment)

    def append_reasoning(self, fragment: str) -> None:
        self._append("reasoning", fragment)

    def _append(self, kind: str, fragment: str) -> None:
        if not fragment:
            return
        with self._lock:
            if self._closed:
                return
            self._pending.append((kind, fragment))
            if self._timer is not None:
                return
            self._generation += 1
            self._timer = threading.Timer(
                STREAM_BUFFER_INTERVAL,
                self._expire,
                args=(self._generation,),
            )
            self._timer.daemon = True
            self._timer.start()

    def _expire(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation:
                return
            self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        self._generation += 1
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        pending = self._pending
        self._pending = []
        batches: list[tuple[str, list[str]]] = []
        for kind, fragment in pending:
            if batches and batches[-1][0] == kind:
                batches[-1][1].append(fragment)
            else:
                batches.append((kind, [fragment]))
        for kind, fragments in batches:
            text = "".join(fragments)
            if kind == "assistant":
                self._post_message(UiAssistantText(text, self._transcript))
            else:
                self._post_message(UiReasoningDelta(text, self._transcript))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._flush_locked()


class PorryTui(App[None]):
    """单列终端界面：状态区、对话区、输入区与快捷键提示。"""

    theme = "ansi-dark"

    DEFAULT_CSS = """
    PorryTui #shortcuts {
        height: 1;
        color: ansi_bright_black;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel_turn", "取消本轮", priority=True),
        Binding("ctrl+q", "request_exit", "退出", priority=True),
        Binding("ctrl+c", "copy_selection", "复制", show=False, priority=True),
        Binding("super+c", "copy_selection", "复制", show=False, priority=True),
        Binding(
            "pageup", "scroll_transcript_up", "对话上翻", show=False, priority=True
        ),
        Binding(
            "pagedown", "scroll_transcript_down", "对话下翻", show=False, priority=True
        ),
    ]

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self._settings = settings
        self._runtime: Runtime | None = None
        self._bridge = ApprovalBridge(on_request=self._handle_approval_request)
        self._stop = threading.Event()
        self._state: TuiState = "idle"
        self._history: list[Message] = []
        self._agent_thread: threading.Thread | None = None
        self._stream_buffer: _StreamEventBuffer | None = None
        self._last_user_input: str | None = None
        self._last_turn_failed = False
        self._turn_active = False
        self._exit_started = False
        self._resources_closed = False

    @property
    def state(self) -> TuiState:
        return self._state

    @property
    def stop_signal(self) -> Callable[[], bool]:
        """交给主循环、工具层与运行时装配的停止信号。"""
        return self._stop.is_set

    @property
    def command_approval_callback(
        self,
    ) -> Callable[[ApprovalRequest], ApprovalDecision]:
        """交给工具层的审批回调，工作线程里会阻塞到界面给出决定。"""
        return self._bridge.request

    @property
    def approval_notice_callback(self) -> Callable[[str], None]:
        """交给运行时装配的审批提示回调，工作线程里投递给对话区。"""

        def notify(message: str) -> None:
            if self._stream_buffer is not None:
                self._stream_buffer.flush()
            self.post_message(UiApprovalNotice(message, self._transcript))

        return notify

    def attach_runtime(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def close_resources(self) -> None:
        """释放桥接与运行时；重复调用只生效一次。

        先置位停止标志，让被唤醒的工作线程在下一个边界停下，不再发起新的模型请求。
        """
        if self._resources_closed:
            return
        self._resources_closed = True

        self._stop.set()
        self._bridge.close()
        if self._runtime is not None:
            self._runtime.close()

    def compose(self) -> ComposeResult:
        yield StatusBar(
            model=self._settings.model,
            vendor=self._settings.vendor,
            workspace=self._settings.resolved_workspace_root,
        )
        yield Transcript(archive_path=default_log_path().with_name("transcript.jsonl"))
        yield Composer()
        yield Static(Text(SHORTCUT_HINT), id="shortcuts")

    def on_mount(self) -> None:
        self._transcript.show_welcome(
            build_welcome_info(is_mock=bool(self._runtime and self._runtime.is_mock))
        )
        if self._runtime is not None and self._runtime.mock_notice:
            notice = self._runtime.mock_notice.removeprefix("[警告] ")
            self._transcript.add_notice(notice)
        self._apply_state("idle")

    def on_unmount(self) -> None:
        """界面卸载时兜底释放资源，覆盖异常退出与未走退出动作的收尾。"""
        self.close_resources()

    def action_submit(self) -> None:
        original_text = self._composer.text
        command = original_text.strip()
        if command == "/clear":
            self._clear_session()
            return
        if command == "/retry":
            self._retry_turn()
            return
        if command == "/copy":
            self._copy_last_assistant()
            return
        if command.startswith("/"):
            self._transcript.add_notice(UNKNOWN_COMMAND_NOTICE)
            return
        if self._state != "idle":
            return
        self._start_agent_turn(original_text)

    def _copy_last_assistant(self) -> None:
        text = self._transcript.last_assistant_text
        if not text:
            self._transcript.add_notice(COPY_EMPTY_NOTICE)
            return
        self._composer.consume_input_text()
        self.copy_text(text, label="上次回复")

    def _clear_session(self) -> None:
        if self._state != "idle":
            self._transcript.add_notice(CLEAR_BUSY_NOTICE)
            return
        self._history.clear()
        self._transcript.clear()
        self._last_user_input = None
        self._last_turn_failed = False
        self._composer.consume_input_text()
        self._transcript.add_notice(CLEAR_NOTICE)
        logger.info("session_cleared")

    def _retry_turn(self) -> None:
        if self._state != "idle":
            self._transcript.add_notice(RETRY_BUSY_NOTICE)
            return
        if not self._last_turn_failed or self._last_user_input is None:
            self._transcript.add_notice(RETRY_NONE_NOTICE)
            return
        original_text = self._last_user_input
        self._composer.consume_input_text()
        self._start_agent_turn(original_text, retry=True)

    def action_cancel_turn(self) -> None:
        if isinstance(self.screen, ApprovalScreen):
            self.screen.action_deny()
            return
        if self._composer.dismiss_suggestions():
            return
        if self._state not in {"running", "awaiting_approval"}:
            return
        logger.info("turn_cancel_requested")
        self._stop.set()
        self._apply_state("cancelling")

    def action_help_quit(self) -> None:
        """屏蔽 Textual 继承的 Ctrl+C 退出提示，Ctrl+C 只保留复制语义。"""

    def action_copy_selection(self) -> None:
        focused = self.focused
        if isinstance(focused, TextArea) and focused.selected_text:
            self.copy_text(focused.selected_text)
            return
        selection = self.screen.get_selected_text()
        if selection:
            self.copy_text(selection)
            return
        self.notify("请先选中要复制的文本。", severity="warning")

    def action_scroll_transcript_up(self) -> None:
        self._scroll_transcript_page(up=True)

    def action_scroll_transcript_down(self) -> None:
        self._scroll_transcript_page(up=False)

    def _scroll_transcript_page(self, *, up: bool) -> None:
        if isinstance(self.screen, ApprovalScreen):
            preview = self.screen.query_one("#approval-preview", VerticalScroll)
            if up:
                preview.scroll_page_up(animate=False)
            else:
                preview.scroll_page_down(animate=False)
            return
        transcript = self._transcript
        if up:
            transcript.scroll_page_up(animate=False)
        else:
            transcript.scroll_page_down(animate=False)

    def copy_to_clipboard(self, text: str) -> None:
        self.copy_text(text)

    def copy_text(self, text: str, *, label: str = "") -> None:
        if not text:
            self.notify("没有可复制的内容。", severity="warning")
            return

        target = label or "内容"
        local = copy_to_system_clipboard(text)
        super().copy_to_clipboard(text)

        if local:
            self.notify(f"已复制{target}到系统剪贴板。")
        else:
            self.notify(
                f"系统剪贴板不可用，已把{target}交给终端剪贴板。",
                severity="warning",
            )

    def action_request_exit(self) -> None:
        if self._state == "exiting":
            logger.warning("forced_exit_requested")
            self._finish_exit()
            return
        if self._state == "idle":
            self._finish_exit()
            return
        logger.info("exit_requested")
        self._stop.set()
        self._apply_state("exiting")
        self._transcript.add_notice(EXIT_NOTICE)
        if isinstance(self.screen, ApprovalScreen):
            self.screen.dismiss(ApprovalDecision(approved=False))

    def on_composer_submitted(self, event: Composer.Submitted) -> None:
        self.action_submit()

    @property
    def _status_bar(self) -> StatusBar:
        return self.query_one(StatusBar)

    @property
    def _transcript(self) -> Transcript:
        return self.query_one(Transcript)

    @property
    def _composer(self) -> Composer:
        return self.query_one(Composer)

    def _apply_state(self, state: TuiState) -> None:
        self._state = state
        self._status_bar.set_state(state, STATE_LABELS[state])
        if state == "idle":
            self._composer.focus_input()

    def _set_input_visible(self, visible: bool) -> None:
        """审批期间输入区失效，隐藏它以免「Enter 发送」与审批键位冲突。"""
        self._composer.display = visible
        self.query_one("#shortcuts", Static).display = visible

    def _start_agent_turn(self, original_text: str, *, retry: bool = False) -> None:
        text = original_text.strip()
        if not text:
            return
        logger.info("turn_started", extra={"retry": retry})
        self._stop.clear()
        self._turn_active = True
        self._last_turn_failed = False
        if not retry:
            self._last_user_input = original_text
        self._apply_state("running")
        transcript = self._transcript
        transcript.begin_turn()
        try:
            self._agent_thread = threading.Thread(
                target=self._run_agent_turn_in_worker,
                args=(text, transcript),
                name="porry-agent-turn",
                daemon=True,
            )
            self._agent_thread.start()
        except Exception as exc:
            logger.exception("turn_thread_start_failed")
            transcript.end_turn(failed=True)
            self._turn_active = False
            self._last_turn_failed = True
            self._agent_thread = None
            self._composer.set_input_text(original_text)
            self._apply_state("idle")
            self._transcript.add_error(f"工作线程启动失败：{exc}")
            return
        self._composer.clear_input()
        if not retry:
            self._transcript.add_user_message(text)

    def _run_agent_turn_in_worker(self, text: str, transcript: Transcript) -> None:
        """工作线程：跑一轮主循环，只通过 Textual 消息更新界面。

        职责边界：
        - 本方法只负责「在 worker 里调 run_loop + 异常分派」；
        - 工具执行与流式文本的界面桥接，分别由
          _execute_tool_with_transcript_updates / _post_assistant_text 承担；
        - 不在这里做状态迁移，状态迁移由 _handle_turn_completion / _handle_turn_failure 负责。
        """
        buffer = _StreamEventBuffer(self.post_message, transcript)
        self._stream_buffer = buffer

        def finish(message: TextualMessage) -> None:
            buffer.close()
            self.post_message(message)

        try:
            runtime = self._runtime
            if runtime is None:
                logger.error("runtime_missing")
                finish(UiTurnFailed("运行时尚未装配。"))
                return

            def on_tool_result(call: ToolCall, result: ToolResult) -> None:
                buffer.flush()
                log = logger.warning if not result.ok else logger.info
                log(
                    "tool_finished",
                    extra={
                        "tool": call.name,
                        "ok": result.ok,
                        "error_type": result.error_type,
                        "truncated": result.truncated,
                    },
                )
                self.post_message(UiToolResult(result, transcript))

            executor = make_executor(
                runtime.tools,
                should_stop=self._stop.is_set,
                on_result=on_tool_result,
            )

            def execute_tool_with_transcript_updates(call: ToolCall) -> str:
                return self._execute_tool_with_transcript_updates(
                    call, executor, transcript, buffer
                )

            def on_assistant_text_delta(fragment: str) -> None:
                self._post_assistant_text(fragment, buffer)

            def on_progress(event: StreamProgress) -> None:
                if isinstance(event, ReasoningDelta):
                    buffer.append_reasoning(event.text)
                else:
                    buffer.flush()
                    self.post_message(UiActivity(f"准备 {event.name}", transcript))

            self.post_message(UiActivity("请求中", transcript))
            logger.info("provider_request_started")
            result = run_loop(
                runtime.provider,
                text,
                max_turns=runtime.settings.max_turns,
                system_prompt=runtime.system,
                tool_executor=execute_tool_with_transcript_updates,
                history=self._history,
                on_text_delta=on_assistant_text_delta,
                on_progress=on_progress,
                should_stop=self._stop.is_set,
            )
        except ProviderError as exc:
            logger.exception(
                "provider_request_failed", extra={"error_type": type(exc).__name__}
            )
            finish(UiTurnFailed(f"模型请求失败：{exc}"))
        except LoopError as exc:
            logger.exception(
                "agent_loop_failed", extra={"error_type": type(exc).__name__}
            )
            finish(UiTurnFailed(f"主循环错误：{exc}"))
        except Exception as exc:
            logger.exception("turn_failed", extra={"error_type": type(exc).__name__})
            finish(UiTurnFailed(f"未预期的错误：{exc}"))
        else:
            finish(UiTurnFinished(result))
        finally:
            buffer.close()
            if self._stream_buffer is buffer:
                self._stream_buffer = None

    def _execute_tool_with_transcript_updates(
        self,
        call: ToolCall,
        executor: Callable[[ToolCall], str],
        transcript: Transcript,
        buffer: _StreamEventBuffer,
    ) -> str:
        """执行一个工具调用，并在执行前后把调用、阶段与结果写入对话区。

        这是 run_loop 的 tool_executor 回调：run_loop 决定「何时调」，
        本方法负责「调的时候怎么展示」。
        """
        buffer.flush()
        logger.info("tool_started", extra={"tool": call.name})
        self.post_message(UiToolCall(call.name, call.arguments, transcript))
        self.post_message(UiActivity(f"执行 {call.name}", transcript))
        output = executor(call)
        buffer.flush()
        self.post_message(UiActivity("请求中", transcript))
        return output

    def _post_assistant_text(
        self,
        fragment: str,
        buffer: _StreamEventBuffer,
    ) -> None:
        """把模型流式片段交给工作线程缓冲，按时间窗口合并后上屏。

        这是 run_loop 的 on_text_delta 回调：run_loop 决定「何时吐片段」，
        本方法负责「吐出来之后怎么展示」。
        """
        buffer.append_assistant(fragment)

    def _handle_approval_request(self, request: ApprovalRequest) -> None:
        ticket = self._bridge.pending_ticket
        if ticket is None or ticket.command != request:
            return
        if self._stream_buffer is not None:
            self._stream_buffer.flush()
        if not self.post_message(UiApprovalRequested(ticket)):
            # 界面已收尾，请求无处可去；立刻拒绝，避免工作线程永久等待。
            self._bridge.resolve(
                ApprovalDecision(approved=False), request_id=ticket.request_id
            )

    def on_ui_assistant_text(self, message: UiAssistantText) -> None:
        if self._resources_closed:
            return
        message.transcript.append_assistant_text(message.fragment)

    def on_ui_tool_call(self, message: UiToolCall) -> None:
        if self._resources_closed:
            return
        message.transcript.add_tool_call(message.name, message.arguments)

    def on_ui_tool_result(self, message: UiToolResult) -> None:
        if self._resources_closed:
            return
        message.transcript.add_tool_result(
            message.result.content, result=message.result
        )

    def on_ui_activity(self, message: UiActivity) -> None:
        if self._resources_closed:
            return
        message.transcript.set_activity(message.phase, message.detail)

    def on_ui_reasoning_delta(self, message: UiReasoningDelta) -> None:
        if self._resources_closed:
            return
        message.transcript.append_reasoning(message.fragment)

    def on_ui_turn_finished(self, message: UiTurnFinished) -> None:
        if self._resources_closed:
            return
        self._handle_turn_completion(message.result)

    def on_ui_turn_failed(self, message: UiTurnFailed) -> None:
        if self._resources_closed:
            return
        self._handle_turn_failure(message.message)

    def on_ui_approval_requested(self, message: UiApprovalRequested) -> None:
        if self._resources_closed:
            self._bridge.resolve(
                ApprovalDecision(approved=False), request_id=message.ticket.request_id
            )
            return
        self._open_approval_screen(message.ticket)

    def on_ui_approval_notice(self, message: UiApprovalNotice) -> None:
        if self._resources_closed:
            return
        message.transcript.add_notice(message.message)

    def _open_approval_screen(self, ticket: ApprovalTicket) -> None:
        if self._state in {"exiting", "cancelling"}:
            self._bridge.resolve(
                ApprovalDecision(approved=False), request_id=ticket.request_id
            )
            return

        def handle_result(decision: ApprovalDecision | None) -> None:
            self._set_input_visible(True)
            self._handle_approval_result(ticket.request_id, decision)

        def handle_abandoned() -> None:
            # 窗口未决即被卸载：按拒绝收尾，否则工作线程会永久阻塞。
            self._set_input_visible(True)
            self._handle_approval_result(
                ticket.request_id, ApprovalDecision(approved=False)
            )

        screen = ApprovalScreen(
            ticket.command,
            workspace_root=self._settings.resolved_workspace_root,
            request_id=ticket.request_id,
            on_confirmed=self._bridge.confirm,
            on_abandoned=handle_abandoned,
        )

        logger.info("approval_requested", extra={"request_id": ticket.request_id})
        self._apply_state("awaiting_approval")
        self._set_input_visible(False)
        try:
            self.push_screen(screen, handle_result)
        except Exception:
            self._set_input_visible(True)
            logger.exception(
                "approval_open_failed", extra={"request_id": ticket.request_id}
            )
            self._bridge.resolve(
                ApprovalDecision(approved=False), request_id=ticket.request_id
            )
            self._transcript.add_notice(APPROVAL_OPEN_FAILED_NOTICE)
            if self._state != "exiting":
                self._apply_state("running")

    def _handle_approval_result(
        self, request_id: str, decision: ApprovalDecision | None
    ) -> None:
        if decision is None:
            decision = ApprovalDecision(approved=False)
        logger.info(
            "approval_resolved",
            extra={"request_id": request_id, "approved": decision.approved},
        )
        accepted = self._bridge.resolve(decision, request_id=request_id)
        if not accepted:
            return
        if self._state != "exiting":
            self._apply_state("running" if self._turn_active else "idle")

    def _handle_turn_failure(self, message: str) -> None:
        self._turn_active = False
        self._last_turn_failed = True
        self._transcript.fail_assistant_message()
        self._transcript.clear_activity()
        elapsed = self._transcript.end_turn(failed=True)
        logger.warning("turn_failed_ui", extra={"turn_elapsed": round(elapsed, 3)})
        self._transcript.add_notice(FAILED_TURN_NOTICE)
        self._transcript.add_error(message)
        if self._state == "exiting":
            self._finish_exit()
            return
        if not self._composer.text and self._last_user_input is not None:
            self._composer.set_input_text(self._last_user_input)
        self._apply_state("idle")

    def _handle_turn_completion(self, result: LoopResult) -> None:
        self._turn_active = False
        self._last_turn_failed = False
        self._history = result.messages
        self._transcript.end_assistant_message()
        self._transcript.clear_activity()
        elapsed = self._transcript.end_turn()
        logger.info(
            "turn_finished",
            extra={
                "stop_reason": result.stop_reason,
                "turns": result.turns,
                "turn_elapsed": round(elapsed, 3),
            },
        )
        if self._state == "exiting":
            self._finish_exit()
            return
        if self._state == "cancelling" or result.stop_reason == "cancelled":
            self._transcript.add_notice(CANCEL_NOTICE)
        elif result.stop_reason == "max_turns":
            self._transcript.add_notice(f"已达最大轮数 {result.turns}，本轮未完成。")
        self._apply_state("idle")

    def _finish_exit(self) -> None:
        """请求退出并释放桥接与运行时；重复调用只生效一次。"""
        if self._exit_started:
            return
        self._exit_started = True
        logger.info("exit_finished")
        self.exit()
        self.close_resources()


def run_tui(
    settings: Settings, *, approval_store: ApprovalStore | None = None
) -> int:
    """组装运行时并启动终端界面；组装失败时把异常抛给调用方。"""
    app = PorryTui(settings)
    app.attach_runtime(
        build_runtime(
            settings,
            confirm_bash=app.command_approval_callback,
            should_stop=app.stop_signal,
            approval_store=approval_store if approval_store is not None else ApprovalStore(),
            on_approval_notice=app.approval_notice_callback,
        )
    )
    try:
        # 默认捕获鼠标，避免滚轮回滚到主屏历史。
        app.run(mouse=True)
    finally:
        app.close_resources()
    return 0
