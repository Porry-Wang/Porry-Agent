"""通用命令执行器：审批、进程生命周期、超时与输出产物。"""

from __future__ import annotations

import os
import signal
import subprocess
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
MAX_COMMAND_OUTPUT_BYTES = 10 * 1024 * 1024
COMMAND_PREVIEW_BYTES = 16 * 1024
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
    stop_reason: Literal["completed", "timeout", "output_limit"]
    output_path: Path
    output_bytes: int
    preview: str


CommandApproval = Callable[[CommandRequest], bool]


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


def _validate_timeout(raw_timeout: object) -> float:
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
        raise CommandError("invalid_args", "timeout_seconds 必须是数字。")
    timeout = float(raw_timeout)
    if not 0 < timeout <= MAX_COMMAND_TIMEOUT_SECONDS:
        raise CommandError(
            "invalid_args",
            f"timeout_seconds 必须在 (0, {MAX_COMMAND_TIMEOUT_SECONDS}] 之间。",
        )
    return timeout


def _command_environment() -> dict[str, str]:
    current = {key.upper(): value for key, value in os.environ.items()}
    return {key: current[key] for key in sorted(ENV_ALLOWLIST) if key in current}


def _signal_process_group(process: subprocess.Popen[bytes], *, force: bool) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except ProcessLookupError:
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
                timeout=TERMINATION_GRACE_SECONDS,
            )
            return
        except (OSError, subprocess.SubprocessError):
            pass
    if force:
        process.kill()
    else:
        process.terminate()


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    _signal_process_group(process, force=False)
    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_process_group(process, force=True)
        try:
            process.wait(timeout=TERMINATION_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            pass


def _create_output_path(root: Path) -> Path:
    directory = root / ".porry_agent" / "commands"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = directory / f"{stamp}-{uuid.uuid4().hex[:8]}.log"
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CommandError("io_error", f"无法创建命令输出目录：{exc}") from exc
    return path


def _truncate_output(path: Path) -> int:
    try:
        size = path.stat().st_size
        if size <= MAX_COMMAND_OUTPUT_BYTES:
            return size
        with path.open("r+b") as stream:
            stream.truncate(MAX_COMMAND_OUTPUT_BYTES)
        return MAX_COMMAND_OUTPUT_BYTES
    except OSError as exc:
        raise CommandError("io_error", f"无法整理命令输出文件：{exc}") from exc


def _read_preview(path: Path, output_bytes: int) -> str:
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


def run_workspace_command(
    root: Path,
    *,
    command: object,
    cwd: object = ".",
    timeout_seconds: object = DEFAULT_COMMAND_TIMEOUT_SECONDS,
    approve: CommandApproval | None = None,
) -> CommandResult:
    """在工作区内执行一个 argv 命令，并把完整输出写入工作区产物文件。"""
    resolved_root = root.resolve()
    argv = _validate_argv(command)
    working_directory, relative_cwd = _resolve_cwd(resolved_root, cwd)
    timeout = _validate_timeout(timeout_seconds)
    request = CommandRequest(argv=argv, cwd=relative_cwd)
    if approve is None or not approve(request):
        raise CommandError("permission_denied", "命令未获批准，未执行。")

    output_path = _create_output_path(resolved_root)
    popen_options: dict[str, object] = {}
    if os.name == "posix":
        popen_options["start_new_session"] = True
    elif os.name == "nt":
        popen_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    started = time.monotonic()
    try:
        stream = output_path.open("xb")
    except OSError as exc:
        raise CommandError("io_error", f"无法创建命令输出文件：{exc}") from exc

    try:
        with stream:
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=working_directory,
                    env=_command_environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                    shell=False,
                    **popen_options,
                )
            except OSError as exc:
                raise CommandError("io_error", f"无法启动命令：{exc}") from exc

            deadline = started + timeout
            stop_reason: Literal["completed", "timeout", "output_limit"] = "completed"
            try:
                while process.poll() is None:
                    try:
                        output_size = output_path.stat().st_size
                    except OSError as exc:
                        raise CommandError(
                            "io_error", f"无法检查命令输出文件：{exc}"
                        ) from exc
                    if output_size > MAX_COMMAND_OUTPUT_BYTES:
                        stop_reason = "output_limit"
                        _terminate_process_group(process)
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        stop_reason = "timeout"
                        _terminate_process_group(process)
                        break
                    time.sleep(min(POLL_INTERVAL_SECONDS, remaining))
                if stop_reason == "completed":
                    try:
                        process.wait(timeout=max(0.0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        stop_reason = "timeout"
                        _terminate_process_group(process)
                if stop_reason == "completed":
                    try:
                        if output_path.stat().st_size > MAX_COMMAND_OUTPUT_BYTES:
                            stop_reason = "output_limit"
                    except OSError as exc:
                        raise CommandError(
                            "io_error", f"无法检查命令输出文件：{exc}"
                        ) from exc
            except BaseException:
                _terminate_process_group(process)
                raise
    finally:
        if "process" in locals() and process.poll() is None:
            _terminate_process_group(process)

    duration = time.monotonic() - started
    output_bytes = _truncate_output(output_path)
    return CommandResult(
        exit_code=process.returncode,
        duration_seconds=duration,
        stop_reason=stop_reason,
        output_path=output_path,
        output_bytes=output_bytes,
        preview=_read_preview(output_path, output_bytes),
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
    if result.stop_reason == "output_limit":
        header += " output_truncated=true"
    if not result.preview:
        return header
    return header + "\n" + result.preview.rstrip("\n")
