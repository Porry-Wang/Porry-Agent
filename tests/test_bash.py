import shlex
import time

import pytest

from porry_agent.bash import (
    DEFAULT_TIMEOUT_MS,
    MAX_TIMEOUT_MS,
    OUTPUT_PREVIEW_BYTES,
    Bash,
    BashError,
    BashRequest,
)


@pytest.fixture()
def bash(tmp_path):
    instance = Bash(tmp_path)
    yield instance
    instance.close()


def wait_for_output(bash, task_id, needle, *, timeout=3):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = bash.output(task_id, wait_ms=50)
        if needle in last.preview:
            return last
    raise AssertionError(f"后台任务输出中没有出现 {needle!r}：{last!r}")


def wait_for_task_status(bash, task_id, statuses, *, timeout=3):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = bash.output(task_id, wait_ms=50)
        if last.status in statuses:
            return last
    raise AssertionError(f"后台任务没有进入状态 {statuses!r}：{last!r}")


def test_bash_runs_pipeline_through_login_shell(bash, tmp_path):
    result = bash.run(
        BashRequest(command="printf 'alpha\\nbeta\\n' | tr a-z A-Z")
    )

    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.task_id is None
    assert result.preview.rstrip("\n") == "ALPHA\nBETA"
    assert result.output_path.is_relative_to(tmp_path)
    assert result.output_path.parent.name == "bash"
    assert result.output_bytes == result.output_path.stat().st_size


def test_bash_supports_redirects_variables_and_chaining(bash, tmp_path):
    result = bash.run(
        BashRequest(
            command=(
                "message=hello && "
                "printf '%s' \"$message\" > result.txt && "
                "cat result.txt"
            )
        )
    )

    assert result.exit_code == 0
    assert (tmp_path / "result.txt").read_text() == "hello"
    assert result.preview == "hello"


def test_bash_executes_bash_specific_syntax(bash):
    result = bash.run(
        BashRequest(command="[[ 'alpha' == a* ]] && printf matched")
    )

    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.preview == "matched"


def test_bash_merges_stderr_and_reports_nonzero_exit(bash):
    result = bash.run(
        BashRequest(command="printf 'out\\n'; printf 'err\\n' >&2; exit 7")
    )

    assert result.status == "completed"
    assert result.exit_code == 7
    assert "out" in result.preview
    assert "err" in result.preview


def test_bash_inherits_host_environment(bash, monkeypatch):
    monkeypatch.setenv("PORRY_BASH_ENV_TEST", "inherited-value")

    result = bash.run(
        BashRequest(command="printf '%s' \"$PORRY_BASH_ENV_TEST\"")
    )

    assert result.exit_code == 0
    assert result.preview == "inherited-value"


def test_bash_loads_user_login_profile(bash, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bash_profile").write_text(
        "export PORRY_BASH_PROFILE_TEST='from-profile'\n"
    )
    monkeypatch.setenv("HOME", str(home))

    result = bash.run(
        BashRequest(command="printf '%s' \"$PORRY_BASH_PROFILE_TEST\"")
    )

    assert result.exit_code == 0
    assert result.preview == "from-profile"


def test_bash_keeps_full_output_and_returns_tail_preview(bash):
    result = bash.run(
        BashRequest(command="yes x | head -n 20000")
    )

    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.output_bytes > OUTPUT_PREVIEW_BYTES
    assert result.output_path.stat().st_size == result.output_bytes
    assert len(result.preview.encode("utf-8")) <= OUTPUT_PREVIEW_BYTES
    assert "x" in result.preview


def test_bash_foreground_cancellation_stops_process_tree(tmp_path):
    marker = tmp_path / "started"
    command = (
        "printf 'started\\n'; "
        f"touch {shlex.quote(str(marker))}; "
        "sleep 30"
    )
    instance = Bash(tmp_path, should_stop=marker.exists)
    started_at = time.monotonic()
    try:
        result = instance.run(BashRequest(command=command))
    finally:
        instance.close()

    elapsed = time.monotonic() - started_at
    assert result.status == "stopped"
    assert result.exit_code is not None
    assert "started" in result.preview
    assert elapsed < 3


def test_bash_foreground_timeout_moves_command_to_background(bash):
    result = bash.run(
        BashRequest(command="printf 'before\\n'; sleep 30", timeout_ms=100)
    )

    assert result.status == "backgrounded"
    assert result.task_id is not None
    assert result.exit_code is None
    assert "before" in result.preview

    stopped = bash.stop(result.task_id)
    assert stopped.status == "stopped"
    assert stopped.task_id == result.task_id


def test_bash_background_task_can_be_polled_and_stopped(bash):
    started = bash.run(
        BashRequest(
            command="printf 'bg-ready\\n'; sleep 30",
            run_in_background=True,
        )
    )

    assert started.status == "backgrounded"
    assert started.task_id is not None
    assert started.exit_code is None
    assert started.output_path.is_file()

    running = wait_for_output(bash, started.task_id, "bg-ready")
    assert running.status == "running"
    assert running.task_id == started.task_id

    stopped = bash.stop(started.task_id)
    repeated = bash.stop(started.task_id)
    assert stopped.status == "stopped"
    assert repeated.status == "stopped"
    assert bash._tasks[started.task_id].process.poll() is not None


def test_bash_background_task_completion_is_reported(bash):
    started = bash.run(
        BashRequest(command="printf 'done\\n'", run_in_background=True)
    )
    assert started.task_id is not None

    completed = wait_for_task_status(
        bash, started.task_id, {"completed", "stopped", "failed"}
    )

    assert completed.status == "completed"
    assert completed.exit_code == 0
    assert "done" in completed.preview
    assert completed.task_id == started.task_id


def test_bash_close_stops_tasks_and_rejects_new_runs(tmp_path):
    instance = Bash(tmp_path)
    try:
        started = instance.run(
            BashRequest(command="sleep 30", run_in_background=True)
        )
        assert started.task_id is not None
        process = instance._tasks[started.task_id].process

        instance.close()
        instance.close()

        assert process.poll() is not None
        with pytest.raises(BashError) as raised:
            instance.run(BashRequest(command="echo late"))
        assert raised.value.error_type == "bash_closed"
    finally:
        instance.close()


@pytest.mark.parametrize("component", [".porry_agent", "bash"])
def test_bash_rejects_symlinked_output_directory(
    bash, tmp_path, tmp_path_factory, component
):
    outside = tmp_path_factory.mktemp("bash-output")
    state_directory = tmp_path / ".porry_agent"
    if component == ".porry_agent":
        state_directory.symlink_to(outside, target_is_directory=True)
    else:
        state_directory.mkdir()
        (state_directory / "bash").symlink_to(outside, target_is_directory=True)
    marker = tmp_path / "executed"

    with pytest.raises(BashError, match="符号链接") as raised:
        bash.run(
            BashRequest(
                command=f"touch {shlex.quote(str(marker))}",
                run_in_background=True,
            )
        )

    assert raised.value.error_type == "outside_workspace"
    assert not marker.exists()
    assert list(outside.iterdir()) == []


def test_bash_reports_missing_executable(bash, monkeypatch):
    monkeypatch.setattr("porry_agent.bash.shutil.which", lambda _: None)

    with pytest.raises(BashError, match="bash") as raised:
        bash.run(BashRequest(command="echo hi"))

    assert raised.value.error_type == "bash_unavailable"


@pytest.mark.parametrize(
    "request_args",
    [
        {"command": ""},
        {"command": "   "},
        {"command": "echo\x00bad"},
        {"command": "echo", "timeout_ms": 0},
        {"command": "echo", "timeout_ms": MAX_TIMEOUT_MS + 1},
        {"command": "echo", "timeout_ms": True},
        {"command": "echo", "run_in_background": "yes"},
    ],
)
def test_bash_rejects_invalid_requests(bash, request_args):
    with pytest.raises(BashError) as raised:
        bash.run(BashRequest(**request_args))

    assert raised.value.error_type == "invalid_args"


def test_bash_default_timeout_is_two_minutes():
    assert DEFAULT_TIMEOUT_MS == 120_000
    assert MAX_TIMEOUT_MS == 600_000


def test_bash_rejects_unknown_task(bash):
    with pytest.raises(BashError) as output_error:
        bash.output("missing")
    with pytest.raises(BashError) as stop_error:
        bash.stop("missing")

    assert output_error.value.error_type == "not_found"
    assert stop_error.value.error_type == "not_found"
