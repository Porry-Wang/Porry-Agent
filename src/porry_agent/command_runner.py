"""通用命令执行器：审批、前后台进程生命周期与输出产物。"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

DEFAULT_COMMAND_TIMEOUT_SECONDS = 60.0
MAX_COMMAND_TIMEOUT_SECONDS = 600.0
MAX_COMMAND_ARGUMENTS = 128
MAX_COMMAND_ARGUMENT_CHARACTERS = 32_768
MAX_COMMAND_OUTPUT_BYTES = 4_000_000
MAX_COMMAND_INPUT_BYTES = 64 * 1024
COMMAND_PREVIEW_BYTES = 16 * 1024
DEFAULT_COMMAND_YIELD_SECONDS = 0.1
MAX_COMMAND_YIELD_SECONDS = 30.0
TERMINATION_GRACE_SECONDS = 2.0
POLL_INTERVAL_SECONDS = 0.05

ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "USERPROFILE",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TEMP",
        "TMP",
        "TMPDIR",
        "TERM",
    }
)

CommandStopReason = Literal[
    "running", "completed", "timeout", "output_limit", "stopped"
]


class CommandError(Exception):
    """命令参数、审批或进程执行失败，携带工具层需要的错误分类。"""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


@dataclass(frozen=True)
class CommandRequest:
    """一次待审批命令的不可变描述。"""

    argv: tuple[str, ...]
    cwd: str


@dataclass(frozen=True)
class CommandResult:
    """一次命令执行的确定性回执；完整输出保存在 output_path。"""

    exit_code: int | None
    duration_seconds: float
    stop_reason: CommandStopReason
    output_path: Path
    output_bytes: int
    preview: str
    session_id: str | None = None


CommandApproval = Callable[[CommandRequest], bool]
CommandStopSignal = Callable[[], bool]


@dataclass
class _CommandSession:
    session_id: str
    process: subprocess.Popen[bytes]
    output_path: Path
    started: float
    deadline: float
    state: CommandStopReason = "running"
    finished_at: float | None = None
    error: str | None = None
    terminating: bool = False


def _validate_argv(raw_argv: object) -> tuple[str, ...]:
    if not isinstance(raw_argv, list) or not raw_argv:
        raise CommandError("invalid_args", "command 必须是非空字符串数组。")
    if len(raw_argv) > MAX_COMMAND_ARGUMENTS:
        raise CommandError(
            "invalid_args", f"command 最多包含 {MAX_COMMAND_ARGUMENTS} 个参数。"
        )
    argv: list[str] = []
    total_characters = 0
    for index, value in enumerate(raw_argv):
        if not isinstance(value, str) or "\x00" in value:
            raise CommandError(
                "invalid_args", f"command[{index}] 必须是不含 NUL 的字符串。"
            )
        if index == 0 and not value:
            raise CommandError("invalid_args", "command[0] 不能是空字符串。")
        total_characters += len(value)
        argv.append(value)
    if total_characters > MAX_COMMAND_ARGUMENT_CHARACTERS:
        raise CommandError(
            "invalid_args",
            f"command 参数总长度不能超过 {MAX_COMMAND_ARGUMENT_CHARACTERS} 字符。",
        )
    return tuple(argv)


def _resolve_cwd(root: Path, raw_cwd: object) -> tuple[Path, str]:
    if not isinstance(raw_cwd, str) or not raw_cwd:
        raise CommandError("invalid_args", "cwd 必须是非空字符串。")
    relative = Path(raw_cwd)
    if relative.is_absolute():
        raise CommandError("outside_workspace", "cwd 必须是工作区相对路径。")
    try:
        path = (root / relative).resolve()
    except (OSError, RuntimeError) as exc:
        raise CommandError("invalid_args", f"无法解析 cwd：{raw_cwd}") from exc
    if not path.is_relative_to(root):
        raise CommandError("outside_workspace", f"cwd 越界：{raw_cwd} 不在工作区内。")
    if not path.exists():
        raise CommandError("not_found", f"cwd 不存在：{raw_cwd}")
    if not path.is_dir():
        raise CommandError("not_directory", f"cwd 不是目录：{raw_cwd}")
    return path, path.relative_to(root).as_posix()


def _validate_timeout_seconds(raw_timeout: object) -> float:
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
        raise CommandError("invalid_args", "timeout_seconds 必须是数字。")
    timeout = float(raw_timeout)
    if not 0 < timeout <= MAX_COMMAND_TIMEOUT_SECONDS:
        raise CommandError(
            "invalid_args",
            f"timeout_seconds 必须在 (0, {MAX_COMMAND_TIMEOUT_SECONDS}] 之间。",
        )
    return timeout


def _validate_yield_time_seconds(raw_yield: object) -> float:
    if isinstance(raw_yield, bool) or not isinstance(raw_yield, (int, float)):
        raise CommandError("invalid_args", "yield_time_seconds 必须是数字。")
    value = float(raw_yield)
    if not 0 <= value <= MAX_COMMAND_YIELD_SECONDS:
        raise CommandError(
            "invalid_args",
            f"yield_time_seconds 必须在 [0, {MAX_COMMAND_YIELD_SECONDS}] 之间。",
        )
    return value


def _validate_background_flag(raw_background: object) -> bool:
    if not isinstance(raw_background, bool):
        raise CommandError("invalid_args", "background 必须是布尔值。")
    return raw_background


def _validate_and_approve_command(
    root: Path,
    *,
    command: object,
    cwd: object,
    timeout_seconds: object,
    approve: CommandApproval | None,
) -> tuple[tuple[str, ...], Path, float]:
    argv = _validate_argv(command)
    working_directory, relative_cwd = _resolve_cwd(root, cwd)
    timeout = _validate_timeout_seconds(timeout_seconds)
    request = CommandRequest(argv=argv, cwd=relative_cwd)
    if approve is None or not approve(request):
        raise CommandError("permission_denied", "命令未获批准，未执行。")
    return argv, working_directory, timeout


def _build_command_environment() -> dict[str, str]:
    current = {key.upper(): value for key, value in os.environ.items()}
    return {key: current[key] for key in sorted(ENV_ALLOWLIST) if key in current}


def _build_popen_options() -> dict[str, object]:
    if os.name == "posix":
        return {"start_new_session": True}
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {}


def _signal_process_tree(
    process: subprocess.Popen[bytes],
    *,
    force: bool,
    timeout_seconds: float = TERMINATION_GRACE_SECONDS,
) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            # 已退出的子进程在回收前是僵尸态，macOS 此时发信号返回 EPERM；pid 被复用后
            # 进程组也可能属于别人。两种情况都不该由本进程继续发信号。
            pass
        return
    if process.poll() is not None:
        return
    if os.name == "nt":
        command = ["taskkill", "/PID", str(process.pid), "/T"]
        if force:
            command.append("/F")
        try:
            subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=max(0.01, timeout_seconds),
            )
            return
        except (OSError, subprocess.SubprocessError):
            pass
    if force:
        process.kill()
    else:
        process.terminate()


def _terminate_process_tree(
    process: subprocess.Popen[bytes], *, timeout_seconds: float | None = None
) -> None:
    """终止进程树；显式给出预算时，在优雅停止与强制停止之间分摊。"""
    if timeout_seconds is not None:
        if timeout_seconds <= 0:
            _signal_process_tree(process, force=True, timeout_seconds=0)
            return
        graceful_timeout = timeout_seconds / 2
        force_timeout = timeout_seconds - graceful_timeout
    else:
        graceful_timeout = TERMINATION_GRACE_SECONDS
        force_timeout = TERMINATION_GRACE_SECONDS
    _signal_process_tree(process, force=False, timeout_seconds=graceful_timeout)
    try:
        process.wait(timeout=graceful_timeout)
        return
    except subprocess.TimeoutExpired:
        pass
    _signal_process_tree(process, force=True, timeout_seconds=force_timeout)
    try:
        process.wait(timeout=force_timeout)
    except subprocess.TimeoutExpired:
        pass


def _create_output_path(root: Path) -> Path:
    directory = root / ".porry_agent" / "commands"
    current = root
    for part in (".porry_agent", "commands"):
        current = current / part
        try:
            is_symlink = current.is_symlink()
        except OSError as exc:
            raise CommandError("io_error", f"无法检查命令输出目录：{exc}") from exc
        if is_symlink:
            raise CommandError(
                "outside_workspace",
                f"命令输出目录不能包含符号链接：{current.relative_to(root)}。",
            )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = directory / f"{stamp}-{uuid.uuid4().hex[:8]}.log"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        resolved_directory = directory.resolve(strict=True)
    except OSError as exc:
        raise CommandError("io_error", f"无法创建命令输出目录：{exc}") from exc
    if not resolved_directory.is_relative_to(root):
        raise CommandError("outside_workspace", "命令输出目录越界：不在工作区内。")
    return path


def _spawn_command(
    argv: tuple[str, ...],
    working_directory: Path,
    output_path: Path,
    *,
    stdin: object,
) -> subprocess.Popen[bytes]:
    try:
        with output_path.open("xb") as stream:
            return subprocess.Popen(
                argv,
                cwd=working_directory,
                env=_build_command_environment(),
                stdin=stdin,
                stdout=stream,
                stderr=subprocess.STDOUT,
                bufsize=0,
                shell=False,
                **_build_popen_options(),
            )
    except OSError as exc:
        raise CommandError("io_error", f"无法启动命令：{exc}") from exc


def _get_output_file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError as exc:
        raise CommandError("io_error", f"无法检查命令输出文件：{exc}") from exc


def _truncate_output_file(path: Path) -> int:
    try:
        size = path.stat().st_size
        if size <= MAX_COMMAND_OUTPUT_BYTES:
            return size
        with path.open("r+b") as stream:
            stream.truncate(MAX_COMMAND_OUTPUT_BYTES)
        return MAX_COMMAND_OUTPUT_BYTES
    except OSError as exc:
        raise CommandError("io_error", f"无法整理命令输出文件：{exc}") from exc


def _read_output_preview(path: Path, output_bytes: int) -> str:
    if output_bytes <= 0:
        return ""
    start = max(0, output_bytes - COMMAND_PREVIEW_BYTES)
    try:
        with path.open("rb") as stream:
            stream.seek(start)
            data = stream.read(COMMAND_PREVIEW_BYTES)
    except OSError as exc:
        raise CommandError("io_error", f"无法读取命令输出预览：{exc}") from exc
    return data.decode("utf-8", errors="replace")


def _close_stdin(session: _CommandSession) -> None:
    if session.process.stdin is not None:
        try:
            session.process.stdin.close()
        except (OSError, ValueError):
            pass


class CommandSessions:
    """管理后台命令会话；监控线程统一执行超时、输出上限与停止。"""

    def __init__(self, root: Path):
        self._root = root.resolve()
        self._sessions: dict[str, _CommandSession] = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._monitor: threading.Thread | None = None
        self._closed = False

    def start_session(
        self,
        *,
        command: object,
        cwd: object = ".",
        timeout_seconds: object = DEFAULT_COMMAND_TIMEOUT_SECONDS,
        approve: CommandApproval | None = None,
    ) -> CommandResult:
        with self._lock:
            if self._closed:
                raise CommandError("session_closed", "命令会话管理器已关闭。")
        argv, working_directory, timeout = _validate_and_approve_command(
            self._root,
            command=command,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            approve=approve,
        )
        with self._lock:
            if self._closed:
                raise CommandError("session_closed", "命令会话管理器已关闭。")
            output_path = _create_output_path(self._root)
            started = time.monotonic()
            process = _spawn_command(
                argv,
                working_directory,
                output_path,
                stdin=subprocess.PIPE,
            )
            session = _CommandSession(
                session_id=output_path.stem,
                process=process,
                output_path=output_path,
                started=started,
                deadline=started + timeout,
            )
            self._sessions[session.session_id] = session
            if self._monitor is None:
                self._monitor = threading.Thread(
                    target=self._monitor_loop,
                    name="porry-command-monitor",
                    daemon=True,
                )
                self._monitor.start()
        return self._build_command_result(session)

    def write_stdin(
        self,
        *,
        session_id: object,
        chars: object = "",
        yield_time_seconds: object = DEFAULT_COMMAND_YIELD_SECONDS,
        should_stop: CommandStopSignal | None = None,
    ) -> CommandResult:
        if not isinstance(session_id, str) or not session_id:
            raise CommandError("invalid_args", "session_id 必须是非空字符串。")
        if not isinstance(chars, str):
            raise CommandError("invalid_args", "chars 必须是字符串。")
        if len(chars.encode("utf-8")) > MAX_COMMAND_INPUT_BYTES:
            raise CommandError(
                "invalid_args", f"chars 最多 {MAX_COMMAND_INPUT_BYTES} 字节。"
            )
        yield_seconds = _validate_yield_time_seconds(yield_time_seconds)
        session = self._get_session(session_id)
        self._refresh_session_state(session)
        with self._lock:
            state = session.state
            terminating = session.terminating
        if state != "running" or terminating:
            if chars:
                raise CommandError(
                    "session_closed", "命令会话正在结束或已结束，不能写入 stdin。"
                )
            return self._build_command_result(session)
        if should_stop is not None and should_stop():
            return self.stop_session(session_id=session_id)
        if chars:
            assert session.process.stdin is not None
            try:
                session.process.stdin.write(chars.encode("utf-8"))
                session.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._refresh_session_state(session)
                with self._lock:
                    current_state = session.state
                if current_state != "running":
                    raise CommandError(
                        "session_closed", "命令会话已结束，不能写入 stdin。"
                    ) from exc
                raise CommandError("io_error", f"无法写入命令 stdin：{exc}") from exc
        deadline = time.monotonic() + yield_seconds
        while True:
            if should_stop is not None and should_stop():
                return self.stop_session(session_id=session_id)
            self._refresh_session_state(session)
            with self._lock:
                state = session.state
                terminating = session.terminating
            if state != "running" or terminating:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(POLL_INTERVAL_SECONDS, remaining))
        return self._build_command_result(session)

    def stop_session(self, *, session_id: object) -> CommandResult:
        if not isinstance(session_id, str) or not session_id:
            raise CommandError("invalid_args", "session_id 必须是非空字符串。")
        session = self._get_session(session_id)
        self._refresh_session_state(session)
        with self._lock:
            should_stop = session.state == "running"
            if should_stop:
                session.state = "stopped"
        if should_stop:
            _terminate_process_tree(session.process)
            _close_stdin(session)
            with self._lock:
                session.finished_at = time.monotonic()
        return self._build_command_result(session)

    def close(self) -> None:
        """停止所有活动会话并退出监控线程；供 CLI 退出时调用。"""
        self._stop_event.set()
        with self._lock:
            self._closed = True
            sessions = list(self._sessions.values())
            self._sessions.clear()
        running_sessions: list[_CommandSession] = []
        for session in sessions:
            with self._lock:
                should_stop = session.state == "running"
                if should_stop:
                    session.state = "stopped"
                    session.finished_at = time.monotonic()
            _close_stdin(session)
            if should_stop:
                running_sessions.append(session)
        termination_deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
        for index, session in enumerate(running_sessions):
            remaining = max(0.0, termination_deadline - time.monotonic())
            budget = remaining / (len(running_sessions) - index)
            _terminate_process_tree(session.process, timeout_seconds=budget)
        monitor = self._monitor
        if monitor is not None and monitor is not threading.current_thread():
            monitor.join(timeout=POLL_INTERVAL_SECONDS)
        self._monitor = None

    def _get_session(self, session_id: str) -> _CommandSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise CommandError("not_found", f"命令会话不存在：{session_id}")
        return session

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(POLL_INTERVAL_SECONDS):
            with self._lock:
                sessions = list(self._sessions.values())
            for session in sessions:
                try:
                    self._refresh_session_state(session)
                except Exception as exc:  # 监控线程不能把异常直接丢到调用方
                    with self._lock:
                        session.error = str(exc)

    def _refresh_session_state(self, session: _CommandSession) -> None:
        with self._lock:
            if session.state != "running" or session.terminating:
                return
        exit_code = session.process.poll()
        output_bytes = _get_output_file_size(session.output_path)
        # 进程已结束
        if exit_code is not None:
            with self._lock:
                if session.state != "running" or session.terminating:
                    return
                over_limit = output_bytes > MAX_COMMAND_OUTPUT_BYTES
                if over_limit:
                    session.terminating = True
            if over_limit:
                _terminate_process_tree(session.process)
                _truncate_output_file(session.output_path)
            with self._lock:
                if session.state != "running":
                    return
                if session.terminating and not over_limit:
                    return
                session.state = "output_limit" if over_limit else "completed"
                session.finished_at = time.monotonic()
            _close_stdin(session)
            return
        # 进程还在跑
        reason: CommandStopReason | None = None
        if output_bytes > MAX_COMMAND_OUTPUT_BYTES:
            reason = "output_limit"
        elif time.monotonic() >= session.deadline:
            reason = "timeout"
        if reason is None:
            return
        with self._lock:
            if session.state != "running" or session.terminating:
                return
            session.terminating = True
        _terminate_process_tree(session.process)
        with self._lock:
            if session.state == "running":
                session.state = reason
                session.finished_at = time.monotonic()
        if reason == "output_limit":
            _truncate_output_file(session.output_path)
        _close_stdin(session)

    def _build_command_result(self, session: _CommandSession) -> CommandResult:
        self._refresh_session_state(session)
        with self._lock:
            if session.error is not None:
                raise CommandError("io_error", session.error)
            state = session.state
            finished_at = session.finished_at
        size = _get_output_file_size(session.output_path)
        output_bytes = min(size, MAX_COMMAND_OUTPUT_BYTES)
        if state == "output_limit" and size > MAX_COMMAND_OUTPUT_BYTES:
            output_bytes = _truncate_output_file(session.output_path)
        return CommandResult(
            exit_code=session.process.returncode,
            duration_seconds=(finished_at or time.monotonic()) - session.started,
            stop_reason=state,
            output_path=session.output_path,
            output_bytes=output_bytes,
            preview=_read_output_preview(session.output_path, output_bytes),
            session_id=session.session_id,
        )


def run_workspace_command(
    root: Path,
    *,
    command: object,
    cwd: object = ".",
    timeout_seconds: object = DEFAULT_COMMAND_TIMEOUT_SECONDS,
    approve: CommandApproval | None = None,
    background: object = False,
    sessions: CommandSessions | None = None,
    should_stop: CommandStopSignal | None = None,
) -> CommandResult:
    """在工作区内执行 argv 命令；后台模式由 sessions 管理生命周期。"""
    is_background = _validate_background_flag(background)
    if is_background:
        if sessions is None:
            raise CommandError("invalid_args", "后台命令需要命令会话管理器。")
        result = sessions.start_session(
            command=command,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            approve=approve,
        )
        if should_stop is not None and should_stop():
            assert result.session_id is not None
            return sessions.stop_session(session_id=result.session_id)
        return result

    resolved_root = root.resolve()
    argv, working_directory, timeout = _validate_and_approve_command(
        resolved_root,
        command=command,
        cwd=cwd,
        timeout_seconds=timeout_seconds,
        approve=approve,
    )
    output_path = _create_output_path(resolved_root)
    started = time.monotonic()
    process = _spawn_command(
        argv,
        working_directory,
        output_path,
        stdin=subprocess.DEVNULL,
    )
    deadline = started + timeout
    stop_reason: CommandStopReason = "completed"
    try:
        while process.poll() is None:
            if should_stop is not None and should_stop():
                stop_reason = "stopped"
                _terminate_process_tree(process)
                break
            if _get_output_file_size(output_path) > MAX_COMMAND_OUTPUT_BYTES:
                stop_reason = "output_limit"
                _terminate_process_tree(process)
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop_reason = "timeout"
                _terminate_process_tree(process)
                break
            time.sleep(min(POLL_INTERVAL_SECONDS, remaining))
        if stop_reason == "completed":
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                stop_reason = "timeout"
                _terminate_process_tree(process)
        if (
            stop_reason == "completed"
            and _get_output_file_size(output_path) > MAX_COMMAND_OUTPUT_BYTES
        ):
            stop_reason = "output_limit"
            _terminate_process_tree(process)
    except BaseException:
        _terminate_process_tree(process)
        raise
    finally:
        if process.poll() is None:
            _terminate_process_tree(process)

    duration = time.monotonic() - started
    output_bytes = _truncate_output_file(output_path)
    return CommandResult(
        exit_code=process.returncode,
        duration_seconds=duration,
        stop_reason=stop_reason,
        output_path=output_path,
        output_bytes=output_bytes,
        preview=_read_output_preview(output_path, output_bytes),
    )


def render_command_result(result: CommandResult, root: Path) -> str:
    """把命令回执渲染为稳定的工具观察文本。"""
    exit_code = "none" if result.exit_code is None else str(result.exit_code)
    relative_output = result.output_path.relative_to(root.resolve()).as_posix()
    header = (
        f"[run_command] status={result.stop_reason} exit_code={exit_code} "
        f"duration_seconds={result.duration_seconds:.2f} "
        f"output_path={relative_output} output_bytes={result.output_bytes} "
        "preview=tail"
    )
    if result.session_id is not None:
        header += f" session_id={result.session_id}"
    if result.stop_reason == "output_limit":
        header += " output_truncated=true"
    if not result.preview:
        return header
    return header + "\n" + result.preview.rstrip("\n")
