import os
import subprocess
import sys
import time

import pytest

from porry_agent import command_runner
from porry_agent.command_runner import (
    MAX_COMMAND_INPUT_BYTES,
    TERMINATION_GRACE_SECONDS,
    CommandError,
    CommandSessions,
    run_workspace_command,
)


@pytest.fixture()
def sessions(tmp_path):
    manager = CommandSessions(tmp_path)
    yield manager
    manager.close()


def start_sleep(sessions, *, timeout_seconds=5):
    return sessions.start_session(
        command=[
            sys.executable,
            "-u",
            "-c",
            "import time; print('started', flush=True); time.sleep(30)",
        ],
        timeout_seconds=timeout_seconds,
        approve=lambda request: True,
    )


def poll_until_finished(sessions, session_id, *, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = sessions.write_stdin(session_id=session_id, yield_time_seconds=0.01)
        if result.stop_reason != "running":
            return result
    raise AssertionError("命令会话在预期时间内没有结束。")


def test_background_start_returns_session_and_output_path(sessions, tmp_path):
    result = start_sleep(sessions)

    assert result.session_id is not None
    assert result.stop_reason == "running"
    assert result.exit_code is None
    assert result.output_path.is_relative_to(tmp_path)
    assert result.output_path.is_file()


@pytest.mark.parametrize("component", [".porry_agent", "commands"])
@pytest.mark.parametrize("background", [False, True])
def test_command_rejects_symlinked_output_directory(
    sessions, tmp_path, tmp_path_factory, component, background
):
    outside = tmp_path_factory.mktemp("command-output")
    state_directory = tmp_path / ".porry_agent"
    if component == ".porry_agent":
        state_directory.symlink_to(outside, target_is_directory=True)
    else:
        state_directory.mkdir()
        (state_directory / "commands").symlink_to(outside, target_is_directory=True)
    marker = tmp_path / "executed"
    command = [
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('x')",
    ]

    with pytest.raises(CommandError, match="符号链接") as raised:
        if background:
            sessions.start_session(command=command, approve=lambda request: True)
        else:
            run_workspace_command(
                tmp_path, command=command, approve=lambda request: True
            )

    assert raised.value.error_type == "outside_workspace"
    assert not marker.exists()
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("component", [".porry_agent", "commands"])
@pytest.mark.parametrize("background", [False, True])
def test_command_rejects_dangling_output_directory_symlink(
    sessions, tmp_path, tmp_path_factory, component, background
):
    outside = tmp_path_factory.mktemp("command-output")
    missing = outside / "missing"
    state_directory = tmp_path / ".porry_agent"
    if component == ".porry_agent":
        state_directory.symlink_to(missing, target_is_directory=True)
    else:
        state_directory.mkdir()
        (state_directory / "commands").symlink_to(missing, target_is_directory=True)

    with pytest.raises(CommandError, match="符号链接") as raised:
        if background:
            sessions.start_session(
                command=[sys.executable, "-c", "print('unexpected')"],
                approve=lambda request: True,
            )
        else:
            run_workspace_command(
                tmp_path,
                command=[sys.executable, "-c", "print('unexpected')"],
                approve=lambda request: True,
            )

    assert raised.value.error_type == "outside_workspace"
    assert not missing.exists()
    assert list(outside.iterdir()) == []


def test_background_stdin_round_trip(sessions):
    started = sessions.start_session(
        command=[
            sys.executable,
            "-u",
            "-c",
            "import sys; print('ready', flush=True); "
            "print('echo=' + sys.stdin.readline().strip(), flush=True)",
        ],
        approve=lambda request: True,
    )
    assert started.session_id is not None

    written = sessions.write_stdin(
        session_id=started.session_id,
        chars="hello\n",
        yield_time_seconds=0.1,
    )
    completed = poll_until_finished(sessions, started.session_id)

    assert written.session_id == started.session_id
    assert completed.stop_reason == "completed"
    assert completed.exit_code == 0
    assert "ready" in completed.preview
    assert "echo=hello" in completed.preview


def test_background_stop_is_idempotent(sessions):
    started = start_sleep(sessions)
    assert started.session_id is not None
    process = sessions._sessions[started.session_id].process

    stopped = sessions.stop_session(session_id=started.session_id)
    repeated = sessions.stop_session(session_id=started.session_id)

    assert stopped.stop_reason == "stopped"
    assert repeated.stop_reason == "stopped"
    assert process.poll() is not None
    assert process.stdin is not None and process.stdin.closed


def test_foreground_cancellation_stops_process_and_keeps_output(tmp_path):
    marker = tmp_path / "started"
    command = [
        sys.executable,
        "-u",
        "-c",
        "import time; from pathlib import Path; "
        f"print('started', flush=True); Path({str(marker)!r}).write_text('x'); "
        "time.sleep(30)",
    ]
    started_at = time.monotonic()

    result = run_workspace_command(
        tmp_path,
        command=command,
        approve=lambda request: True,
        should_stop=marker.exists,
    )

    elapsed = time.monotonic() - started_at
    assert result.stop_reason == "stopped"
    assert result.exit_code is not None
    assert "started" in result.preview
    assert elapsed < 3


def test_write_stdin_cancellation_interrupts_wait_and_stops_session(sessions):
    started = start_sleep(sessions)
    assert started.session_id is not None
    process = sessions._sessions[started.session_id].process
    stop_at = time.monotonic() + 0.1
    started_at = time.monotonic()

    result = sessions.write_stdin(
        session_id=started.session_id,
        yield_time_seconds=30,
        should_stop=lambda: time.monotonic() >= stop_at,
    )

    assert result.stop_reason == "stopped"
    assert process.poll() is not None
    assert time.monotonic() - started_at < 3


def test_write_stdin_cancellation_skips_pending_input(sessions):
    started = sessions.start_session(
        command=[
            sys.executable,
            "-u",
            "-c",
            "import sys; print('echo=' + sys.stdin.readline().strip(), flush=True)",
        ],
        approve=lambda request: True,
    )
    assert started.session_id is not None

    result = sessions.write_stdin(
        session_id=started.session_id,
        chars="must-not-be-written\n",
        should_stop=lambda: True,
    )

    assert result.stop_reason == "stopped"
    assert "must-not-be-written" not in result.preview


@pytest.mark.skipif(os.name != "posix", reason="SIGTERM 忽略行为仅适用于 POSIX")
def test_close_shares_termination_budget_across_sessions(tmp_path):
    manager = CommandSessions(tmp_path)
    try:
        command = [
            sys.executable,
            "-u",
            "-c",
            "import signal, time; from pathlib import Path; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"Path({str(tmp_path / 'ready')!r}).write_text('x'); time.sleep(30)",
        ]
        started = [
            manager.start_session(command=command, approve=lambda request: True)
            for _ in range(2)
        ]
        ready = tmp_path / "ready"
        deadline = time.monotonic() + 3
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists()
        processes = [manager._sessions[item.session_id].process for item in started]
        started_at = time.monotonic()

        manager.close()

        assert time.monotonic() - started_at < TERMINATION_GRACE_SECONDS + 1.5
        assert all(process.poll() is not None for process in processes)
    finally:
        manager.close()


def test_background_timeout_returns_partial_output(sessions):
    started = sessions.start_session(
        command=[
            sys.executable,
            "-u",
            "-c",
            "import time; print('before-timeout', flush=True); time.sleep(30)",
        ],
        timeout_seconds=0.1,
        approve=lambda request: True,
    )
    assert started.session_id is not None

    result = poll_until_finished(sessions, started.session_id)

    assert result.stop_reason == "timeout"
    assert "before-timeout" in result.preview


def test_monitor_enforces_timeout_without_polling(sessions):
    started = sessions.start_session(
        command=[
            sys.executable,
            "-u",
            "-c",
            "import time; print('started', flush=True); time.sleep(30)",
        ],
        timeout_seconds=0.2,
        approve=lambda request: True,
    )
    assert started.session_id is not None
    process = sessions._sessions[started.session_id].process
    deadline = time.monotonic() + 3

    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.01)

    assert process.poll() is not None
    result = poll_until_finished(sessions, started.session_id)
    assert result.stop_reason == "timeout"


def test_background_output_limit_truncates_artifact(sessions, monkeypatch):
    monkeypatch.setattr("porry_agent.command_runner.MAX_COMMAND_OUTPUT_BYTES", 1024)
    started = sessions.start_session(
        command=[
            sys.executable,
            "-u",
            "-c",
            "import time; print('x' * 10000, flush=True); time.sleep(30)",
        ],
        approve=lambda request: True,
    )
    assert started.session_id is not None

    result = poll_until_finished(sessions, started.session_id)

    assert result.stop_reason == "output_limit"
    assert result.output_bytes == 1024
    assert result.output_path.stat().st_size == 1024
    assert len(result.preview.encode("utf-8")) <= 16 * 1024


def test_completed_background_output_limit_is_reported(sessions, monkeypatch):
    monkeypatch.setattr("porry_agent.command_runner.MAX_COMMAND_OUTPUT_BYTES", 1024)
    started = sessions.start_session(
        command=[sys.executable, "-c", "print('x' * 10000)"],
        approve=lambda request: True,
    )
    assert started.session_id is not None

    result = poll_until_finished(sessions, started.session_id)

    assert result.stop_reason == "output_limit"
    assert result.output_path.stat().st_size == 1024


def test_unknown_session_is_rejected(sessions):
    with pytest.raises(CommandError) as polled:
        sessions.write_stdin(session_id="missing")
    with pytest.raises(CommandError) as stopped:
        sessions.stop_session(session_id="missing")

    assert polled.value.error_type == "not_found"
    assert stopped.value.error_type == "not_found"


def test_finished_session_rejects_nonempty_stdin(sessions):
    started = sessions.start_session(
        command=[sys.executable, "-c", "print('done')"],
        approve=lambda request: True,
    )
    assert started.session_id is not None
    process = sessions._sessions[started.session_id].process
    completed = poll_until_finished(sessions, started.session_id)
    assert completed.stop_reason == "completed"
    assert process.stdin is not None and process.stdin.closed

    with pytest.raises(CommandError) as raised:
        sessions.write_stdin(session_id=started.session_id, chars="late")

    assert raised.value.error_type == "session_closed"
    repeated = sessions.write_stdin(session_id=started.session_id)
    assert repeated.stop_reason == "completed"


def test_stdin_limit_counts_utf8_bytes(sessions):
    started = start_sleep(sessions)
    assert started.session_id is not None

    with pytest.raises(CommandError) as raised:
        sessions.write_stdin(
            session_id=started.session_id,
            chars="é" * (MAX_COMMAND_INPUT_BYTES // 2 + 1),
        )

    assert raised.value.error_type == "invalid_args"
    assert "字节" in str(raised.value)


def test_close_stops_active_process_and_rejects_new_sessions(sessions):
    started = start_sleep(sessions)
    assert started.session_id is not None
    process = sessions._sessions[started.session_id].process

    sessions.close()
    sessions.close()

    assert process.poll() is not None
    with pytest.raises(CommandError) as raised:
        start_sleep(sessions)
    assert raised.value.error_type == "session_closed"


def test_terminate_process_tree_tolerates_exited_process_group(tmp_path):
    """子进程退出未回收时 macOS 的进程组信号返回 EPERM，终止路径应静默完成并回收。"""
    if os.name != "posix":
        pytest.skip("进程组信号仅存在于 POSIX 路径")
    marker = tmp_path / "exited"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import os; from pathlib import Path; "
            f"Path({str(marker)!r}).write_text('x'); os._exit(0)",
        ],
        start_new_session=True,
    )
    deadline = time.monotonic() + 5
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert marker.exists()
    time.sleep(0.2)

    command_runner._terminate_process_tree(process)

    assert process.returncode is not None
