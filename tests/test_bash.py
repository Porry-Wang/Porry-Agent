import shlex
import shutil
import time

import pytest

from porry_agent.bash import (
    BASH_MAX_OUTPUT_DEFAULT,
    BASH_MAX_OUTPUT_UPPER_LIMIT,
    DEFAULT_TIMEOUT_MS,
    MAX_TASK_OUTPUT_BYTES,
    MAX_TIMEOUT_MS,
    SIZE_WATCHDOG_INTERVAL_SECONDS,
    TASK_OUTPUT_DEFAULT_TIMEOUT_MS,
    TASK_OUTPUT_MAX_TIMEOUT_MS,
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
        last = bash.output(task_id, block=False).result
        if needle in last.preview:
            return last
        time.sleep(0.01)
    raise AssertionError(f"后台任务输出中没有出现 {needle!r}：{last!r}")


def wait_for_task_status(bash, task_id, statuses, *, timeout=3):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = bash.output(task_id, block=False).result
        if last.status in statuses:
            return last
        time.sleep(0.01)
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


def test_bash_sets_shell_and_git_editor_environment(
    bash, tmp_path, monkeypatch
):
    bash_path = shutil.which("bash")
    if bash_path is None:
        pytest.skip("需要 bash")
    home = tmp_path / "empty-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SHELL", bash_path)

    result = bash.run(
        BashRequest(
            command=(
                "printf '%s\\n%s\\n%s' \"$SHELL\" \"$GIT_EDITOR\" "
                "\"$PORRY_BASH_ENV_TEST\""
            )
        )
    )

    assert result.exit_code == 0
    assert result.preview == f"{bash_path}\ntrue\n"


def test_bash_loads_user_login_profile(bash, tmp_path, monkeypatch):
    bash_path = shutil.which("bash")
    if bash_path is None:
        pytest.skip("需要 bash")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bash_profile").write_text(
        "export PORRY_BASH_PROFILE_TEST='from-profile'\n"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SHELL", bash_path)

    result = bash.run(
        BashRequest(command="printf '%s' \"$PORRY_BASH_PROFILE_TEST\"")
    )

    assert result.exit_code == 0
    assert result.preview == "from-profile"


def test_bash_selects_zsh_from_shell_environment(bash, tmp_path, monkeypatch):
    zsh_path = shutil.which("zsh")
    if zsh_path is None:
        pytest.skip("需要 zsh")
    home = tmp_path / "zsh-home"
    home.mkdir()
    (home / ".zprofile").write_text(
        "export PORRY_ZSH_PROFILE_TEST='from-zsh-profile'\n"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SHELL", zsh_path)

    result = bash.run(
        BashRequest(
            command=(
                "printf '%s|%s' \"${ZSH_VERSION:+zsh}\" "
                "\"$PORRY_ZSH_PROFILE_TEST\""
            )
        )
    )

    assert result.exit_code == 0
    assert result.preview == "zsh|from-zsh-profile"


def test_bash_persists_physical_cwd_between_commands(bash, tmp_path):
    target = tmp_path / "sub"
    target.mkdir()

    changed = bash.run(
        BashRequest(command=f"cd {shlex.quote(str(target))}")
    )
    assert changed.exit_code == 0
    assert bash.cwd == target.resolve()

    checked = bash.run(BashRequest(command="pwd -P"))
    assert checked.exit_code == 0
    assert checked.preview.strip() == str(target.resolve())


def test_bash_persists_cwd_outside_workspace(
    bash, tmp_path, tmp_path_factory
):
    outside = tmp_path_factory.mktemp("outside-workspace")

    changed = bash.run(
        BashRequest(command=f"cd {shlex.quote(str(outside))}")
    )
    assert changed.exit_code == 0
    assert bash.cwd == outside.resolve()

    checked = bash.run(BashRequest(command="pwd -P"))
    assert checked.preview.strip() == str(outside.resolve())


def test_bash_failed_command_does_not_persist_cwd(bash, tmp_path):
    target = tmp_path / "sub"
    target.mkdir()

    result = bash.run(
        BashRequest(command=f"cd {shlex.quote(str(target))}; exit 3")
    )

    assert result.exit_code == 3
    assert bash.cwd == tmp_path.resolve()


def test_bash_background_command_does_not_persist_cwd(bash, tmp_path):
    target = tmp_path / "sub"
    target.mkdir()

    started = bash.run(
        BashRequest(
            command=f"cd {shlex.quote(str(target))}",
            run_in_background=True,
        )
    )
    assert started.task_id is not None
    wait_for_task_status(bash, started.task_id, {"completed", "failed", "stopped"})
    assert bash.cwd == tmp_path.resolve()


def test_bash_timeout_background_does_not_persist_cwd(bash, tmp_path):
    target = tmp_path / "sub"
    target.mkdir()

    result = bash.run(
        BashRequest(
            command=f"cd {shlex.quote(str(target))}; sleep 30",
            timeout_ms=100,
        )
    )
    assert result.status == "backgrounded"
    assert result.task_id is not None
    bash.stop(result.task_id)

    assert bash.cwd == tmp_path.resolve()


def test_bash_recovers_when_cwd_directory_disappears(bash, tmp_path):
    target = tmp_path / "ephemeral"
    target.mkdir()
    changed = bash.run(
        BashRequest(command=f"cd {shlex.quote(str(target))}")
    )
    assert changed.exit_code == 0
    assert bash.cwd == target.resolve()

    target.rmdir()

    result = bash.run(BashRequest(command="pwd -P"))

    assert result.exit_code == 0
    assert result.preview.strip() == str(tmp_path.resolve())
    assert bash.cwd == tmp_path.resolve()


def test_bash_reads_timeout_limits_from_environment(bash, monkeypatch):
    monkeypatch.setenv("BASH_DEFAULT_TIMEOUT_MS", "1234")
    monkeypatch.setenv("BASH_MAX_TIMEOUT_MS", "2345")

    with pytest.raises(BashError) as raised:
        bash.run(BashRequest(command="echo hi", timeout_ms=2346))
    assert raised.value.error_type == "invalid_args"

    result = bash.run(BashRequest(command="echo hi", timeout_ms=2345))
    assert result.exit_code == 0


def test_bash_default_timeout_comes_from_environment(bash, monkeypatch):
    monkeypatch.setenv("BASH_DEFAULT_TIMEOUT_MS", "100")

    result = bash.run(
        BashRequest(command="printf 'waiting\\n'; sleep 30")
    )
    try:
        assert result.status == "backgrounded"
        assert result.task_id is not None
    finally:
        if result.task_id is not None:
            bash.stop(result.task_id)


def test_bash_max_timeout_is_at_least_default(bash, monkeypatch):
    monkeypatch.setenv("BASH_DEFAULT_TIMEOUT_MS", "700000")
    monkeypatch.setenv("BASH_MAX_TIMEOUT_MS", "600000")

    result = bash.run(BashRequest(command="echo ok", timeout_ms=650000))

    assert result.exit_code == 0
    assert result.preview.strip() == "ok"


def test_bash_keeps_full_output_and_returns_head_preview(bash):
    result = bash.run(
        BashRequest(
            command="printf 'FIRST\\n'; yes x | head -n 20000; printf 'TAIL\\n'"
        )
    )

    assert result.status == "completed"
    assert result.exit_code == 0
    assert result.output_bytes > BASH_MAX_OUTPUT_DEFAULT
    assert result.output_path.stat().st_size == result.output_bytes
    assert len(result.preview.encode("utf-8")) <= BASH_MAX_OUTPUT_DEFAULT
    assert result.preview.startswith("FIRST\n")
    assert "TAIL" not in result.preview


def test_bash_reads_max_output_length_from_environment(bash, monkeypatch):
    monkeypatch.setenv("BASH_MAX_OUTPUT_LENGTH", "100")

    result = bash.run(
        BashRequest(command="yes A | tr -d '\\n' | head -c 200")
    )

    assert result.exit_code == 0
    assert result.output_bytes == 200
    assert result.preview == "A" * 100


def test_bash_caps_max_output_length_at_upper_limit(bash, monkeypatch):
    monkeypatch.setenv(
        "BASH_MAX_OUTPUT_LENGTH", str(BASH_MAX_OUTPUT_UPPER_LIMIT + 1)
    )

    result = bash.run(
        BashRequest(command="yes A | tr -d '\\n' | head -c 160000")
    )

    assert result.exit_code == 0
    assert result.output_bytes == 160_000
    assert len(result.preview) == BASH_MAX_OUTPUT_UPPER_LIMIT


@pytest.mark.parametrize("raw_value", ["invalid", "0", "-5"])
def test_bash_invalid_max_output_length_falls_back_to_default(
    bash, monkeypatch, raw_value
):
    monkeypatch.setenv("BASH_MAX_OUTPUT_LENGTH", raw_value)

    result = bash.run(
        BashRequest(command="yes A | tr -d '\\n' | head -c 40000")
    )

    assert result.exit_code == 0
    assert result.output_bytes == 40_000
    assert len(result.preview) == BASH_MAX_OUTPUT_DEFAULT


def test_bash_output_limits_use_cc_defaults():
    assert BASH_MAX_OUTPUT_DEFAULT == 30_000
    assert BASH_MAX_OUTPUT_UPPER_LIMIT == 150_000
    assert MAX_TASK_OUTPUT_BYTES == 5 * 1024 * 1024 * 1024
    assert SIZE_WATCHDOG_INTERVAL_SECONDS == 5.0


def test_bash_background_output_watchdog_kills_on_disk_cap(tmp_path, monkeypatch):
    monkeypatch.setattr("porry_agent.bash.MAX_TASK_OUTPUT_BYTES", 10_000)
    monkeypatch.setattr(
        "porry_agent.bash.SIZE_WATCHDOG_INTERVAL_SECONDS", 0.05
    )
    instance = Bash(tmp_path)
    try:
        started = instance.run(
            BashRequest(
                command="yes x | head -c 100000; sleep 30",
                run_in_background=True,
            )
        )
        assert started.task_id is not None

        completed = wait_for_task_status(
            instance, started.task_id, {"failed", "completed", "stopped"}
        )

        assert completed.status == "failed"
        assert completed.message is not None
        assert "5GB" in completed.message
        assert completed.output_bytes > 10_000
        assert instance._tasks[started.task_id].process.poll() is not None
    finally:
        instance.close()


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


def test_bash_sleep_timeout_is_terminated_not_auto_backgrounded(bash):
    result = bash.run(BashRequest(command="sleep 30", timeout_ms=100))

    assert result.status == "failed"
    assert result.task_id is None
    assert result.exit_code is not None
    assert result.exit_code != 0
    assert result.message is not None
    assert "超时" in result.message


def test_bash_explicit_background_sleep_is_allowed(bash):
    started = bash.run(
        BashRequest(command="sleep 30", run_in_background=True)
    )

    assert started.status == "backgrounded"
    assert started.task_id is not None
    bash.stop(started.task_id)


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
    with pytest.raises(BashError) as repeated:
        bash.stop(started.task_id)
    assert stopped.status == "stopped"
    assert repeated.value.error_type == "not_running"
    assert bash._tasks[started.task_id].process.poll() is not None


def test_bash_output_non_blocking_reports_running_and_completed(bash):
    started = bash.run(
        BashRequest(command="sleep 30", run_in_background=True)
    )
    assert started.task_id is not None

    running = bash.output(started.task_id, block=False)
    assert running.retrieval_status == "not_ready"
    assert running.result.status == "running"

    bash.stop(started.task_id)
    completed = bash.output(started.task_id, block=False)
    assert completed.retrieval_status == "success"
    assert completed.result.status == "stopped"


def test_bash_output_block_waits_for_completion(bash):
    started = bash.run(
        BashRequest(
            command="sleep 0.2; printf 'late\\n'",
            run_in_background=True,
        )
    )
    assert started.task_id is not None

    retrieved = bash.output(started.task_id, block=True, timeout_ms=3000)

    assert retrieved.retrieval_status == "success"
    assert retrieved.result.status == "completed"
    assert "late" in retrieved.result.preview


def test_bash_output_block_times_out_while_task_running(bash):
    started = bash.run(
        BashRequest(command="sleep 30", run_in_background=True)
    )
    assert started.task_id is not None
    started_at = time.monotonic()

    retrieved = bash.output(started.task_id, block=True, timeout_ms=100)

    elapsed = time.monotonic() - started_at
    assert retrieved.retrieval_status == "timeout"
    assert retrieved.result.status == "running"
    assert elapsed < 2
    bash.stop(started.task_id)


def test_bash_background_nonzero_exit_marks_failed(bash):
    started = bash.run(
        BashRequest(
            command="printf 'bad\\n'; exit 5",
            run_in_background=True,
        )
    )
    assert started.task_id is not None

    retrieved = bash.output(started.task_id, block=True, timeout_ms=3000)

    assert retrieved.retrieval_status == "success"
    assert retrieved.result.status == "failed"
    assert retrieved.result.exit_code == 5
    assert "bad" in retrieved.result.preview


def test_bash_stop_completed_task_reports_not_running(bash):
    started = bash.run(
        BashRequest(command="printf 'done\\n'", run_in_background=True)
    )
    assert started.task_id is not None
    wait_for_task_status(bash, started.task_id, {"completed"})

    with pytest.raises(BashError) as raised:
        bash.stop(started.task_id)

    assert raised.value.error_type == "not_running"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_ms": -1},
        {"timeout_ms": TASK_OUTPUT_MAX_TIMEOUT_MS + 1},
        {"timeout_ms": True},
        {"timeout_ms": "10"},
        {"block": "yes"},
    ],
)
def test_bash_output_rejects_invalid_options(bash, kwargs):
    started = bash.run(
        BashRequest(command="sleep 30", run_in_background=True)
    )
    assert started.task_id is not None
    try:
        with pytest.raises(BashError) as raised:
            bash.output(started.task_id, **kwargs)
        assert raised.value.error_type == "invalid_args"
    finally:
        bash.stop(started.task_id)


def test_task_output_defaults_match_values():
    assert TASK_OUTPUT_DEFAULT_TIMEOUT_MS == 30_000
    assert TASK_OUTPUT_MAX_TIMEOUT_MS == 600_000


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
    monkeypatch.delenv("SHELL", raising=False)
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
