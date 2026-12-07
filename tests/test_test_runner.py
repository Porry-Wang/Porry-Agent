import os
import time
import types
from pathlib import Path

import pytest

import porry_agent.test_runner as runner_module
from porry_agent.test_runner import (
    TestRunError as PytestRunError,
    TestRunResult as PytestRunResult,
    run_pytest,
)


def write_test(root: Path, source: str, relative: str = "test_sample.py") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def test_run_pytest_completes_successfully(tmp_path):
    write_test(tmp_path, "def test_ok():\n    assert True\n")

    result = run_pytest(tmp_path)

    assert result.stop_reason == "completed"
    assert result.exit_code == 0
    assert "1 passed" in result.output
    assert result.duration_seconds >= 0


def test_run_pytest_reports_test_failure_as_completed(tmp_path):
    write_test(tmp_path, "def test_bad():\n    assert False\n")

    result = run_pytest(tmp_path, "test_sample.py")

    assert result.stop_reason == "completed"
    assert result.exit_code == 1
    assert "1 failed" in result.output


@pytest.mark.parametrize("raw_path", [None, "", 1])
def test_run_pytest_rejects_invalid_path_type(tmp_path, raw_path):
    with pytest.raises(PytestRunError) as exc_info:
        run_pytest(tmp_path, raw_path)

    assert exc_info.value.error_type == "invalid_args"


@pytest.mark.parametrize("raw_path", ["/tmp", "../outside"])
def test_run_pytest_rejects_paths_outside_workspace(tmp_path, raw_path):
    with pytest.raises(PytestRunError) as exc_info:
        run_pytest(tmp_path, raw_path)

    assert exc_info.value.error_type == "outside_workspace"


def test_run_pytest_rejects_missing_path(tmp_path):
    with pytest.raises(PytestRunError) as exc_info:
        run_pytest(tmp_path, "missing")

    assert exc_info.value.error_type == "not_found"


def test_run_pytest_rejects_non_test_file(tmp_path):
    (tmp_path / "helper.py").write_text("pass\n", encoding="utf-8")

    with pytest.raises(PytestRunError) as exc_info:
        run_pytest(tmp_path, "helper.py")

    assert exc_info.value.error_type == "invalid_args"


def test_run_pytest_rejects_dependency_directory(tmp_path):
    write_test(tmp_path, "def test_ok():\n    pass\n", ".venv/test_sample.py")

    with pytest.raises(PytestRunError) as exc_info:
        run_pytest(tmp_path, ".venv")

    assert exc_info.value.error_type == "invalid_args"


def test_run_pytest_rejects_symlink_escape(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside.write_text("def test_ok():\n    pass\n", encoding="utf-8")
    (tmp_path / "link.py").symlink_to(outside)

    try:
        with pytest.raises(PytestRunError) as exc_info:
            run_pytest(tmp_path, "link.py")
        assert exc_info.value.error_type == "outside_workspace"
    finally:
        outside.unlink(missing_ok=True)


def test_run_pytest_uses_minimal_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "--definitely-invalid")
    monkeypatch.setenv("PYTEST_PLUGINS", "does_not_exist")
    monkeypatch.setenv("PYTHONPATH", "/does/not/exist")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("PORRY_AGENT_SECRET_TEST_VALUE", "do-not-inherit")
    write_test(
        tmp_path,
        "import os\n"
        "def test_clean_environment():\n"
        "    assert 'PYTEST_ADDOPTS' not in os.environ\n"
        "    assert 'PYTEST_PLUGINS' not in os.environ\n"
        "    assert 'PYTHONPATH' not in os.environ\n"
        "    assert 'http_proxy' not in os.environ\n"
        "    assert 'PORRY_AGENT_SECRET_TEST_VALUE' not in os.environ\n"
        "    assert os.environ['PYTHONNOUSERSITE'] == '1'\n"
        "    assert 'PYTEST_DISABLE_PLUGIN_AUTOLOAD' not in os.environ\n",
    )

    result = run_pytest(tmp_path)

    assert result.exit_code == 0
    assert "1 passed" in result.output


def test_run_pytest_honors_project_addopts_and_markers(tmp_path):
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\n"
        "addopts = -m configured\n"
        "markers = configured: selected by project configuration\n",
        encoding="utf-8",
    )
    write_test(
        tmp_path,
        "import pytest\n"
        "@pytest.mark.configured\n"
        "def test_selected():\n"
        "    pass\n"
        "def test_not_selected():\n"
        "    pass\n",
    )

    result = run_pytest(tmp_path, "test_sample.py")

    assert result.exit_code == 0
    assert "1 passed" in result.output
    assert "1 deselected" in result.output


def test_run_pytest_disables_cache_provider(tmp_path):
    write_test(tmp_path, "def test_ok():\n    pass\n")

    result = run_pytest(tmp_path)

    assert result.exit_code == 0
    assert not (tmp_path / ".pytest_cache").exists()


def test_run_pytest_treats_dash_prefixed_directory_as_path(tmp_path):
    write_test(tmp_path, "def test_ok():\n    pass\n", "--tests/test_sample.py")

    result = run_pytest(tmp_path, "--tests")

    assert result.exit_code == 0
    assert "1 passed" in result.output


def test_run_pytest_times_out_and_kills_process_group(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "DEFAULT_TEST_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(runner_module, "TERMINATION_GRACE_SECONDS", 0.05)
    child_code = (
        "import time; from pathlib import Path; "
        "time.sleep(0.6); Path('escaped.marker').write_text('alive')"
    )
    write_test(
        tmp_path,
        "import subprocess, sys, time\n"
        "def test_spawn_child():\n"
        f"    subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
        "    time.sleep(5)\n",
    )

    result = run_pytest(tmp_path)
    time.sleep(0.8)

    assert result.stop_reason == "timeout"
    assert result.duration_seconds < 2
    assert not (tmp_path / "escaped.marker").exists()


def test_run_pytest_limits_output_without_deadlock(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "MAX_TEST_OUTPUT_BYTES", 2048)
    write_test(
        tmp_path,
        "def test_large_output():\n"
        "    print('x' * 200000)\n"
        "    assert False\n",
    )

    result = run_pytest(tmp_path)

    assert result.stop_reason == "output_limit"
    assert len(result.output.encode("utf-8")) <= 2048
    assert result.duration_seconds < 5


def test_run_pytest_reassembles_multi_chunk_output(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "MAX_TEST_OUTPUT_BYTES", 300_000)
    write_test(
        tmp_path,
        "def test_stream_output():\n"
        "    for index in range(300):\n"
        "        print(f'line-{index:03d}-' + 'y' * 400)\n"
        "    assert False\n",
    )

    result = run_pytest(tmp_path)

    assert result.stop_reason == "completed"
    assert result.exit_code == 1
    assert "line-000-" in result.output
    assert "line-299-" in result.output
    assert "1 failed" in result.output


def test_nt_termination_routes_to_taskkill(monkeypatch):
    monkeypatch.setattr(
        runner_module, "os", types.SimpleNamespace(name="nt")
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)

    monkeypatch.setattr(runner_module.subprocess, "run", fake_run)

    class FakeProcess:
        pid = 4321

        def poll(self):
            return None

    runner_module._signal_process_group(FakeProcess(), force=True)

    assert calls == [["taskkill", "/PID", "4321", "/T", "/F"]]


def test_decode_output_bounds_invalid_utf8(monkeypatch):
    monkeypatch.setattr(runner_module, "MAX_TEST_OUTPUT_BYTES", 1024)

    output = runner_module._decode_output(b"\xff" * 2048)

    assert len(output.encode("utf-8")) <= 1024


def test_run_pytest_maps_spawn_error(tmp_path, monkeypatch):
    def fail_to_start(*args, **kwargs):
        raise OSError("cannot start")

    monkeypatch.setattr(runner_module.subprocess, "Popen", fail_to_start)

    with pytest.raises(PytestRunError) as exc_info:
        run_pytest(tmp_path)

    assert exc_info.value.error_type == "io_error"
    assert "cannot start" in str(exc_info.value)


def test_render_test_result_includes_completion_status():
    result = PytestRunResult(
        exit_code=0,
        output="1 passed\n",
        duration_seconds=0.25,
        stop_reason="completed",
    )

    assert runner_module.render_test_result(result) == (
        "[run_tests] status=completed exit_code=0 duration_seconds=0.25\n1 passed"
    )


def test_render_test_result_marks_output_limit():
    result = PytestRunResult(
        exit_code=None,
        output="partial",
        duration_seconds=1.0,
        stop_reason="output_limit",
    )

    rendered = runner_module.render_test_result(result)

    assert "status=output_limit" in rendered
    assert "output_truncated=true" in rendered
    assert "partial" in rendered


def test_test_environment_drops_vendor_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-real")
    monkeypatch.setenv("OPENLUX_API_KEY", "not-real")

    environment = runner_module._test_environment()

    assert "OPENAI_API_KEY" not in environment
    assert "OPENLUX_API_KEY" not in environment
    assert os.environ["OPENAI_API_KEY"] == "not-real"
