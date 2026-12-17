"""Bash 执行环境：shell 命令、完整环境继承、输出产物与后台任务。"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from porry_agent.cancellation import StopSignal

DEFAULT_TIMEOUT_MS = 120_000
MAX_TIMEOUT_MS = 600_000
BASH_MAX_OUTPUT_DEFAULT = 30_000
BASH_MAX_OUTPUT_UPPER_LIMIT = 150_000
MAX_TASK_OUTPUT_BYTES = 5 * 1024 * 1024 * 1024
MAX_TASK_OUTPUT_BYTES_DISPLAY = "5GB"
SIZE_WATCHDOG_INTERVAL_SECONDS = 5.0
TASK_OUTPUT_DEFAULT_TIMEOUT_MS = 30_000
TASK_OUTPUT_MAX_TIMEOUT_MS = 600_000
TASK_OUTPUT_POLL_INTERVAL_SECONDS = 0.1
DISALLOWED_AUTO_BACKGROUND_COMMANDS = ("sleep",)
TERMINATION_GRACE_SECONDS = 2.0
POLL_INTERVAL_SECONDS = 0.05

BashStatus = Literal[
    "running",
    "completed",
    "backgrounded",
    "stopped",
    "failed",
]
TaskRetrievalStatus = Literal["success", "timeout", "not_ready"]


class BashError(Exception):
    """Bash 请求校验或执行失败，携带工具层需要的错误分类。"""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


@dataclass(frozen=True)
class BashRequest:
    """一次 Bash 命令的不可变描述。"""

    command: str
    description: str = ""
    timeout_ms: int | float | None = None
    run_in_background: bool = False


@dataclass(frozen=True)
class BashResult:
    """一次 Bash 调用的确定性回执；完整输出保存在 output_path。"""

    status: BashStatus
    exit_code: int | None
    duration_seconds: float
    output_path: Path
    output_bytes: int
    preview: str
    task_id: str | None = None
    message: str | None = None


@dataclass(frozen=True)
class BashOutput:
    """TaskOutput 查询结果：检索状态与对应时刻的任务快照。"""

    retrieval_status: TaskRetrievalStatus
    result: BashResult


@dataclass
class BashTask:
    """后台 Bash 任务的运行状态；输出持续写入 output_path。"""

    task_id: str
    process: subprocess.Popen[bytes]
    output_path: Path
    started: float
    status: BashStatus = "running"
    finished_at: float | None = None
    error: str | None = None
    cwd_file: Path | None = None
    size_limit_exceeded: bool = False
    watchdog_stop: threading.Event = field(default_factory=threading.Event)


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


def _read_positive_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value > 0 else None


def _get_default_timeout_ms() -> int:
    return _read_positive_int_env("BASH_DEFAULT_TIMEOUT_MS") or DEFAULT_TIMEOUT_MS


def _get_max_timeout_ms() -> int:
    default = _get_default_timeout_ms()
    configured = _read_positive_int_env("BASH_MAX_TIMEOUT_MS")
    if configured is not None:
        return max(configured, default)
    return max(MAX_TIMEOUT_MS, default)


def _get_max_output_length() -> int:
    configured = _read_positive_int_env("BASH_MAX_OUTPUT_LENGTH")
    if configured is None:
        return BASH_MAX_OUTPUT_DEFAULT
    return min(configured, BASH_MAX_OUTPUT_UPPER_LIMIT)


def _is_executable(path: str) -> bool:
    if not path:
        return False
    candidate = path if os.sep in path else shutil.which(path)
    if not candidate:
        return False
    try:
        return os.path.isfile(candidate) and os.access(candidate, os.X_OK)
    except OSError:
        return False


def _resolve_shell() -> str:
    env_shell = os.environ.get("SHELL", "")
    shell_name = Path(env_shell).name if env_shell else ""
    if env_shell and ("bash" in shell_name or "zsh" in shell_name):
        if _is_executable(env_shell):
            return env_shell
    order = ("bash", "zsh") if "bash" in shell_name else ("zsh", "bash")
    for name in order:
        candidate = shutil.which(name)
        if candidate and _is_executable(candidate):
            return candidate
    raise BashError(
        "bash_unavailable",
        "未找到可用的 shell（bash 或 zsh），请先安装并确保它在 PATH 中。",
    )


def _create_cwd_file() -> Path:
    try:
        handle, raw_path = tempfile.mkstemp(prefix="porry-agent-cwd-")
        os.close(handle)
    except OSError as exc:
        raise BashError("io_error", f"无法创建 cwd 跟踪文件：{exc}") from exc
    return Path(raw_path)


def _remove_cwd_file(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _wrap_command(command: str, cwd_file: Path) -> str:
    quoted_command = shlex.quote(command)
    quoted_cwd = shlex.quote(str(cwd_file))
    return f"eval {quoted_command} && pwd -P >| {quoted_cwd}"


def _validate_request(request: object) -> BashRequest:
    if not isinstance(request, BashRequest):
        raise BashError("invalid_args", "request 必须是 BashRequest。")
    command = request.command
    if not isinstance(command, str) or not command.strip():
        raise BashError("invalid_args", "command 必须是非空字符串。")
    if "\x00" in command:
        raise BashError("invalid_args", "command 不能包含 NUL 字符。")
    if not isinstance(request.description, str):
        raise BashError("invalid_args", "description 必须是字符串。")
    raw_timeout = request.timeout_ms
    if raw_timeout is None:
        timeout_ms: float = _get_default_timeout_ms()
    elif isinstance(raw_timeout, bool) or not isinstance(
        raw_timeout, (int, float)
    ):
        raise BashError("invalid_args", "timeout_ms 必须是数字。")
    else:
        timeout_ms = float(raw_timeout)
        max_timeout_ms = _get_max_timeout_ms()
        if not 0 < timeout_ms <= max_timeout_ms:
            raise BashError(
                "invalid_args",
                f"timeout_ms 必须在 (0, {max_timeout_ms}] 之间。",
            )
    if not isinstance(request.run_in_background, bool):
        raise BashError("invalid_args", "run_in_background 必须是布尔值。")
    return BashRequest(
        command=command,
        description=request.description,
        timeout_ms=timeout_ms,
        run_in_background=request.run_in_background,
    )


def _validate_task_id(task_id: object) -> str:
    if not isinstance(task_id, str) or not task_id:
        raise BashError("invalid_args", "task_id 必须是非空字符串。")
    return task_id


def _validate_block(raw_block: object) -> bool:
    if not isinstance(raw_block, bool):
        raise BashError("invalid_args", "block 必须是布尔值。")
    return raw_block


def _validate_task_timeout_ms(raw_timeout: object) -> float:
    if isinstance(raw_timeout, bool) or not isinstance(
        raw_timeout, (int, float)
    ):
        raise BashError("invalid_args", "timeout 必须是数字。")
    timeout_ms = float(raw_timeout)
    if not 0 <= timeout_ms <= TASK_OUTPUT_MAX_TIMEOUT_MS:
        raise BashError(
            "invalid_args",
            f"timeout 必须在 [0, {TASK_OUTPUT_MAX_TIMEOUT_MS}] 之间。",
        )
    return timeout_ms


def _first_shell_word(command: str) -> str | None:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        for token in lexer:
            if token and any(char not in ";&|()\n" for char in token):
                return token
    except ValueError:
        pass
    stripped = command.lstrip()
    for index, char in enumerate(stripped):
        if char.isspace() or char in ";&|()":
            return stripped[:index] or None
    return stripped or None


def _should_auto_background(command: str) -> bool:
    first_word = _first_shell_word(command)
    if first_word is None:
        return True
    return first_word not in DISALLOWED_AUTO_BACKGROUND_COMMANDS


def _get_output_file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError as exc:
        raise BashError("io_error", f"无法检查 Bash 输出文件：{exc}") from exc


def _read_output_preview(path: Path, output_bytes: int) -> str:
    if output_bytes <= 0:
        return ""
    max_bytes = _get_max_output_length()
    try:
        with path.open("rb") as stream:
            data = stream.read(max_bytes)
    except OSError as exc:
        raise BashError("io_error", f"无法读取 Bash 输出预览：{exc}") from exc
    return data.decode("utf-8", errors="replace")


class Bash:
    """有状态的 Bash 执行环境：执行命令、管理后台任务与输出产物。"""

    def __init__(self, workspace_root: Path, *, should_stop: StopSignal | None = None):
        root = Path(workspace_root)
        try:
            resolved = root.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise BashError("not_found", f"无法解析工作目录：{workspace_root}") from exc
        if not resolved.is_dir():
            raise BashError("not_directory", f"工作目录不是目录：{workspace_root}")
        self._root = resolved
        self._cwd = resolved
        self._should_stop = should_stop
        self._tasks: dict[str, BashTask] = {}
        self._lock = threading.RLock()
        self._closed = False

    @property
    def cwd(self) -> Path:
        return self._cwd

    def run(self, request: BashRequest) -> BashResult:
        normalized = _validate_request(request)
        self._ensure_open()
        output_path = self._create_output_path()
        started = time.monotonic()
        cwd_file = None if normalized.run_in_background else _create_cwd_file()
        try:
            process = self._spawn(normalized.command, output_path, cwd_file=cwd_file)
        except BaseException:
            _remove_cwd_file(cwd_file)
            raise
        if normalized.run_in_background:
            task = self._register_task(process, output_path, started)
            if self._should_stop is not None and self._should_stop():
                self._refresh_task(task)
                with self._lock:
                    running = task.status == "running"
                if running:
                    return self.stop(task.task_id)
                return self._build_task_result(task)
            return self._build_task_result(task, initial=True)

        assert normalized.timeout_ms is not None
        timeout_ms = float(normalized.timeout_ms)
        deadline = started + timeout_ms / 1000.0
        stopped = False
        timed_out = False
        try:
            while process.poll() is None:
                if self._should_stop is not None and self._should_stop():
                    stopped = True
                    _terminate_process_tree(process)
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if _should_auto_background(normalized.command):
                        task = self._register_task(
                            process,
                            output_path,
                            started,
                            cwd_file=cwd_file,
                        )
                        cwd_file = None
                        return self._build_task_result(task, initial=True)
                    timed_out = True
                    _terminate_process_tree(process)
                    break
                time.sleep(min(POLL_INTERVAL_SECONDS, remaining))
        except BaseException:
            _remove_cwd_file(cwd_file)
            _terminate_process_tree(process)
            raise
        try:
            process.wait(timeout=POLL_INTERVAL_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        if not stopped and not timed_out and process.returncode == 0:
            self._update_cwd_from_file(cwd_file)
        _remove_cwd_file(cwd_file)
        status: BashStatus
        if stopped:
            status = "stopped"
        elif timed_out:
            status = "failed"
        else:
            status = "completed"
        return self._build_result(
            status=status,
            process=process,
            output_path=output_path,
            started=started,
            message=(
                f"命令执行超时（超过 {timeout_ms:g} 毫秒），已终止。"
                if timed_out
                else None
            ),
        )

    def output(
        self,
        task_id: object,
        *,
        block: object = True,
        timeout_ms: object = TASK_OUTPUT_DEFAULT_TIMEOUT_MS,
    ) -> BashOutput:
        self._ensure_open()
        validated_task_id = _validate_task_id(task_id)
        should_block = _validate_block(block)
        timeout = _validate_task_timeout_ms(timeout_ms)
        task = self._get_task(validated_task_id)
        if not should_block:
            self._refresh_task(task)
            with self._lock:
                running = task.status == "running"
            retrieval_status: TaskRetrievalStatus = (
                "not_ready" if running else "success"
            )
            return BashOutput(retrieval_status, self._build_task_result(task))

        deadline = time.monotonic() + timeout / 1000.0
        while True:
            self._refresh_task(task)
            with self._lock:
                running = task.status == "running"
            if not running:
                return BashOutput("success", self._build_task_result(task))
            if self._should_stop is not None and self._should_stop():
                with self._lock:
                    still_running = task.status == "running"
                if still_running:
                    try:
                        self.stop(task.task_id)
                    except BashError as exc:
                        if exc.error_type != "not_running":
                            raise
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._refresh_task(task)
                with self._lock:
                    running = task.status == "running"
                retrieval_status = "timeout" if running else "success"
                return BashOutput(
                    retrieval_status, self._build_task_result(task)
                )
            time.sleep(min(TASK_OUTPUT_POLL_INTERVAL_SECONDS, remaining))

    def stop(self, task_id: object) -> BashResult:
        self._ensure_open()
        task = self._get_task(_validate_task_id(task_id))
        self._refresh_task(task)
        with self._lock:
            if task.status != "running":
                status = task.status
                stopped_task_id = task.task_id
            else:
                task.status = "stopped"
                task.finished_at = time.monotonic()
                status = None
                stopped_task_id = task.task_id
        if status is not None:
            raise BashError(
                "not_running",
                f"后台任务不在运行中：{stopped_task_id}（当前状态：{status}）。",
            )
        task.watchdog_stop.set()
        _terminate_process_tree(task.process)
        self._discard_task_cwd(task)
        return self._build_task_result(task)

    def close(self) -> None:
        """停止所有后台任务并拒绝新的命令；重复调用只生效一次。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            tasks = list(self._tasks.values())
            self._tasks.clear()
            for task in tasks:
                task.watchdog_stop.set()

        running: list[BashTask] = []
        for task in tasks:
            self._refresh_task(task)
            with self._lock:
                if task.status == "running":
                    task.status = "stopped"
                    task.finished_at = time.monotonic()
                    running.append(task)
        deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
        for index, task in enumerate(running):
            remaining = max(0.0, deadline - time.monotonic())
            budget = remaining / (len(running) - index)
            _terminate_process_tree(task.process, timeout_seconds=budget)
        for task in tasks:
            task.watchdog_stop.set()
            self._discard_task_cwd(task)

    def _ensure_open(self) -> None:
        with self._lock:
            if self._closed:
                raise BashError("bash_closed", "Bash 执行环境已关闭。")

    def _create_output_path(self) -> Path:
        directory = self._root / ".porry_agent" / "bash"
        current = self._root
        for part in (".porry_agent", "bash"):
            current = current / part
            try:
                is_symlink = current.is_symlink()
            except OSError as exc:
                raise BashError("io_error", f"无法检查 Bash 输出目录：{exc}") from exc
            if is_symlink:
                raise BashError(
                    "outside_workspace",
                    f"Bash 输出目录不能包含符号链接：{current.relative_to(self._root)}。",
                )
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = directory / f"{stamp}-{uuid.uuid4().hex[:8]}.log"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            resolved_directory = directory.resolve(strict=True)
        except OSError as exc:
            raise BashError("io_error", f"无法创建 Bash 输出目录：{exc}") from exc
        if not resolved_directory.is_relative_to(self._root):
            raise BashError("outside_workspace", "Bash 输出目录越界：不在工作区内。")
        return path

    def _spawn(
        self,
        command: str,
        output_path: Path,
        *,
        cwd_file: Path | None = None,
    ) -> subprocess.Popen[bytes]:
        executable = _resolve_shell()
        shell_command = (
            _wrap_command(command, cwd_file) if cwd_file is not None else command
        )
        env = os.environ.copy()
        env["SHELL"] = executable
        env["GIT_EDITOR"] = "true"
        cwd = self._current_cwd()
        try:
            with output_path.open("xb") as stream:
                return subprocess.Popen(
                    [executable, "-lc", shell_command],
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                    shell=False,
                    **_build_popen_options(),
                )
        except OSError as exc:
            raise BashError("io_error", f"无法启动 shell：{exc}") from exc

    def _current_cwd(self) -> Path:
        with self._lock:
            if not self._cwd.is_dir():
                self._cwd = self._root
            return self._cwd

    def _update_cwd_from_file(self, cwd_file: Path | None) -> None:
        if cwd_file is None:
            return
        try:
            raw_cwd = cwd_file.read_text(encoding="utf-8").strip()
        except OSError:
            return
        if not raw_cwd:
            return
        try:
            resolved = Path(raw_cwd).resolve(strict=True)
        except (OSError, RuntimeError):
            return
        if not resolved.is_dir():
            return
        with self._lock:
            self._cwd = resolved

    def _discard_task_cwd(self, task: BashTask) -> None:
        with self._lock:
            cwd_file = task.cwd_file
            task.cwd_file = None
        _remove_cwd_file(cwd_file)

    def _register_task(
        self,
        process: subprocess.Popen[bytes],
        output_path: Path,
        started: float,
        *,
        cwd_file: Path | None = None,
    ) -> BashTask:
        task = BashTask(
            task_id=uuid.uuid4().hex[:12],
            process=process,
            output_path=output_path,
            started=started,
            cwd_file=cwd_file,
        )
        with self._lock:
            if self._closed:
                closed = True
            else:
                self._tasks[task.task_id] = task
                closed = False
        if closed:
            _terminate_process_tree(process)
            raise BashError("bash_closed", "Bash 执行环境已关闭。")
        thread = threading.Thread(
            target=self._watch_output_size,
            args=(task,),
            name=f"porry-bash-watchdog-{task.task_id}",
            daemon=True,
        )
        thread.start()
        return task

    def _watch_output_size(self, task: BashTask) -> None:
        while not task.watchdog_stop.wait(SIZE_WATCHDOG_INTERVAL_SECONDS):
            with self._lock:
                if self._closed or task.status != "running":
                    return
            try:
                size = task.output_path.stat().st_size
            except OSError:
                continue
            if size <= MAX_TASK_OUTPUT_BYTES:
                continue
            with self._lock:
                if self._closed or task.status != "running":
                    return
                if task.process.poll() is not None:
                    return
                task.size_limit_exceeded = True
            _signal_process_tree(task.process, force=True)
            return

    def _get_task(self, task_id: str) -> BashTask:
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise BashError("not_found", f"后台任务不存在：{task_id}")
        return task

    def _refresh_task(self, task: BashTask) -> None:
        cwd_file = None
        with self._lock:
            if task.status != "running":
                task.watchdog_stop.set()
                return
            try:
                exit_code = task.process.poll()
            except OSError as exc:
                task.status = "failed"
                task.error = str(exc)
                task.finished_at = time.monotonic()
                cwd_file = task.cwd_file
                task.cwd_file = None
                task.watchdog_stop.set()
            else:
                if exit_code is None:
                    return
                if task.size_limit_exceeded:
                    task.status = "failed"
                elif exit_code == 0:
                    task.status = "completed"
                else:
                    task.status = "failed"
                task.finished_at = time.monotonic()
                cwd_file = task.cwd_file
                task.cwd_file = None
                task.watchdog_stop.set()
        _remove_cwd_file(cwd_file)

    def _build_task_result(
        self, task: BashTask, *, initial: bool = False
    ) -> BashResult:
        self._refresh_task(task)
        with self._lock:
            if task.error is not None:
                raise BashError("io_error", task.error)
            status: BashStatus = "backgrounded" if initial else task.status
            finished_at = task.finished_at
            size_limit_exceeded = task.size_limit_exceeded
        return self._build_result(
            status=status,
            process=task.process,
            output_path=task.output_path,
            started=task.started,
            finished_at=finished_at,
            task_id=task.task_id,
            size_limit_exceeded=size_limit_exceeded,
        )

    def _build_result(
        self,
        *,
        status: BashStatus,
        process: subprocess.Popen[bytes],
        output_path: Path,
        started: float,
        finished_at: float | None = None,
        task_id: str | None = None,
        size_limit_exceeded: bool = False,
        message: str | None = None,
    ) -> BashResult:
        output_bytes = _get_output_file_size(output_path)
        exit_code = (
            None
            if status in ("running", "backgrounded")
            else process.returncode
        )
        if message is None and size_limit_exceeded:
            message = (
                f"后台命令输出超过 {MAX_TASK_OUTPUT_BYTES_DISPLAY}，已强制终止。"
            )
        return BashResult(
            status=status,
            exit_code=exit_code,
            duration_seconds=(finished_at or time.monotonic()) - started,
            output_path=output_path,
            output_bytes=output_bytes,
            preview=_read_output_preview(output_path, output_bytes),
            task_id=task_id,
            message=message,
        )
