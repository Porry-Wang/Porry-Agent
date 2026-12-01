"""进程级受限 pytest 执行器；不是操作系统安全沙箱。"""

from __future__ import annotations

import fnmatch
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DEFAULT_TEST_TIMEOUT_SECONDS = 60.0
MAX_TEST_OUTPUT_BYTES = 64 * 1024
TERMINATION_GRACE_SECONDS = 2.0
READ_CHUNK_BYTES = 64 * 1024

EXCLUDED_TEST_PATH_PARTS = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__"}
)
ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "HOME",
        "USERPROFILE",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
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


class TestRunError(Exception):
    """测试路径或子进程执行失败，携带工具层需要的错误分类。"""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


@dataclass(frozen=True)
class TestRunResult:
    exit_code: int | None
    output: str
    duration_seconds: float
    stop_reason: Literal["completed", "timeout", "output_limit"]


def _resolve_test_path(root: Path, raw_path: object) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise TestRunError("invalid_args", "path 必须是非空字符串。")
    relative = Path(raw_path)
    if relative.is_absolute():
        raise TestRunError("outside_workspace", "测试路径必须是工作区相对路径。")
    try:
        path = (root / relative).resolve()
    except (OSError, RuntimeError) as exc:
        raise TestRunError("invalid_args", f"无法解析测试路径：{raw_path}") from exc
    if not path.is_relative_to(root):
        raise TestRunError(
            "outside_workspace", f"测试路径越界：{raw_path} 不在工作区内。"
        )
    if not path.exists():
        raise TestRunError("not_found", f"测试路径不存在：{raw_path}")
    relative_parts = path.relative_to(root).parts
    if any(part in EXCLUDED_TEST_PATH_PARTS for part in relative_parts):
        raise TestRunError(
            "invalid_args", f"测试路径不能位于依赖或缓存目录：{raw_path}"
        )
    if path.is_dir():
        return path
    if not path.is_file():
        raise TestRunError("invalid_args", f"测试路径不是文件或目录：{raw_path}")
    is_test_file = path.suffix == ".py" and (
        fnmatch.fnmatchcase(path.name, "test_*.py")
        or fnmatch.fnmatchcase(path.name, "*_test.py")
    )
    if not is_test_file:
        raise TestRunError(
            "invalid_args", "测试文件必须命名为 test_*.py 或 *_test.py。"
        )
    return path


def _test_environment() -> dict[str, str]:
    current = {key.upper(): value for key, value in os.environ.items()}
    environment = {
        key: current[key] for key in sorted(ENV_ALLOWLIST) if key in current
    }
    environment.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONNOUSERSITE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
    )
    return environment


def _pytest_command(root: Path, path: Path) -> list[str]:
    relative = "." if path == root else path.relative_to(root).as_posix()
    return [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--strict-markers",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "--",
        relative,
    ]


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


def _pump_output(stream: object, chunks: queue.Queue) -> None:
    """后台线程阻塞读管道，跨平台一致；EOF 用 None 哨兵标记。"""
    try:
        while True:
            chunk = stream.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            chunks.put(chunk)
    except OSError as exc:
        chunks.put(exc)
    except ValueError:
        pass
    finally:
        chunks.put(None)


def _drain_chunks(output: bytearray, chunks: queue.Queue) -> None:
    while True:
        try:
            chunk = chunks.get_nowait()
        except queue.Empty:
            return
        if chunk is None or isinstance(chunk, OSError):
            return
        room = MAX_TEST_OUTPUT_BYTES - len(output)
        if room <= 0:
            return
        output.extend(chunk[:room])


def _stop_and_collect(
    process: subprocess.Popen[bytes],
    output: bytearray,
    stop_reason: Literal["timeout", "output_limit"],
    chunks: queue.Queue,
    reader: threading.Thread,
) -> tuple[bytes, Literal["timeout", "output_limit"]]:
    _terminate_process_group(process)
    reader.join(timeout=TERMINATION_GRACE_SECONDS)
    _drain_chunks(output, chunks)
    return bytes(output), stop_reason


def _collect_output(
    process: subprocess.Popen[bytes], timeout_seconds: float
) -> tuple[bytes, Literal["completed", "timeout", "output_limit"]]:
    if process.stdout is None:
        raise TestRunError("io_error", "pytest 子进程没有可读取的标准输出。")
    output = bytearray()
    deadline = time.monotonic() + timeout_seconds
    chunks: queue.Queue = queue.Queue()
    reader = threading.Thread(
        target=_pump_output, args=(process.stdout, chunks), daemon=True
    )
    reader.start()
    reached_eof = False
    while not reached_eof:
        if process.poll() is not None:
            wait_seconds = 0.05
        else:
            wait_seconds = deadline - time.monotonic()
            if wait_seconds <= 0:
                return _stop_and_collect(process, output, "timeout", chunks, reader)
        try:
            chunk = chunks.get(timeout=wait_seconds)
        except queue.Empty:
            if process.poll() is not None:
                break
            return _stop_and_collect(process, output, "timeout", chunks, reader)
        if chunk is None:
            reached_eof = True
            break
        if isinstance(chunk, OSError):
            raise TestRunError(
                "io_error", f"无法读取 pytest 输出：{chunk}"
            ) from chunk
        room = MAX_TEST_OUTPUT_BYTES - len(output)
        output.extend(chunk[:room])
        if len(chunk) > room:
            return _stop_and_collect(process, output, "output_limit", chunks, reader)

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return _stop_and_collect(process, output, "timeout", chunks, reader)
    try:
        process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        return _stop_and_collect(process, output, "timeout", chunks, reader)
    return bytes(output), "completed"


def _decode_output(output: bytes) -> str:
    text = output.decode("utf-8", errors="replace")
    if len(text.encode("utf-8")) <= MAX_TEST_OUTPUT_BYTES:
        return text
    return text.encode("utf-8")[:MAX_TEST_OUTPUT_BYTES].decode(
        "utf-8", errors="ignore"
    )


def run_pytest(root: Path, raw_path: object = ".") -> TestRunResult:
    """在固定工作目录运行一个 pytest 路径，限制超时、输出和环境。"""
    resolved_root = root.resolve()
    path = _resolve_test_path(resolved_root, raw_path)
    command = _pytest_command(resolved_root, path)
    popen_options: dict[str, object] = {}
    if os.name == "posix":
        popen_options["start_new_session"] = True
    elif os.name == "nt":
        popen_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command,
            cwd=resolved_root,
            env=_test_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            shell=False,
            **popen_options,
        )
    except OSError as exc:
        raise TestRunError("io_error", f"无法启动 pytest：{exc}") from exc
    try:
        output, stop_reason = _collect_output(
            process, DEFAULT_TEST_TIMEOUT_SECONDS
        )
    except BaseException:
        _terminate_process_group(process)
        try:
            process.wait(timeout=TERMINATION_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            _signal_process_group(process, force=True)
        raise
    duration = time.monotonic() - started
    return TestRunResult(
        exit_code=process.returncode,
        output=_decode_output(output),
        duration_seconds=duration,
        stop_reason=stop_reason,
    )


def render_test_result(result: TestRunResult) -> str:
    """把测试回执渲染为稳定的工具观察文本。"""
    exit_code = "none" if result.exit_code is None else str(result.exit_code)
    header = (
        f"[run_tests] status={result.stop_reason} exit_code={exit_code} "
        f"duration_seconds={result.duration_seconds:.2f}"
    )
    if result.stop_reason == "output_limit":
        header += " output_truncated=true"
    if not result.output:
        return header
    return header + "\n" + result.output.rstrip("\n")
