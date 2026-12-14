from pathlib import Path

import pytest

from porryagent_app.__main__ import main


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """隔离工作目录与环境变量，避免读到项目 .env 或外部配置。"""
    monkeypatch.chdir(tmp_path)
    for name in ("MODEL", "VENDOR", "MAX_TURNS", "WORKSPACE_ROOT", "COMMAND_APPROVAL"):
        monkeypatch.delenv(f"PORRY_AGENT_{name}", raising=False)


def _stub_run_tui(monkeypatch):
    """把界面启动换成记录调用的桩，返回记录列表。"""
    calls: list[object] = []
    monkeypatch.setattr(
        "porryagent_app.tui.run_tui", lambda settings: calls.append(settings) or 0
    )
    return calls


def test_default_model_starts_tui(monkeypatch, tmp_path):
    calls = _stub_run_tui(monkeypatch)

    assert main([]) == 0
    assert len(calls) == 1
    assert calls[0].model == "mock"
    assert calls[0].resolved_workspace_root == tmp_path.resolve()


def test_model_option_reaches_tui(monkeypatch):
    calls = _stub_run_tui(monkeypatch)

    assert main(["--model", "openlux:qwen3.8-flash"]) == 0
    assert calls[0].model == "openlux:qwen3.8-flash"


def test_tui_enables_default_file_logging(monkeypatch):
    calls = _stub_run_tui(monkeypatch)
    logging_calls: list[tuple[str, dict[str, object]]] = []

    def fake_setup_logging(level: str, **kwargs: object) -> None:
        logging_calls.append((level, kwargs))

    monkeypatch.setattr("porryagent_app.__main__.setup_logging", fake_setup_logging)

    assert main([]) == 0
    assert len(calls) == 1
    assert logging_calls == [
        (
            "INFO",
            {
                "stream": None,
                "log_path": Path.home() / ".porryagent" / "logs" / "tui.jsonl",
            },
        )
    ]


def test_invalid_env_value_reports_config_error(monkeypatch, capsys):
    calls = _stub_run_tui(monkeypatch)
    monkeypatch.setenv("PORRY_AGENT_MAX_TURNS", "0")
    monkeypatch.setattr(
        "porryagent_app.__main__.setup_logging",
        lambda *args, **kwargs: pytest.fail("无效配置不应初始化日志"),
    )

    assert main([]) == 1
    err = capsys.readouterr().err
    assert "启动失败" in err
    assert "PORRY_AGENT_MAX_TURNS" in err
    assert calls == []


def test_unknown_vendor_fails_with_context(capsys):
    assert main(["--model", "nope:m"]) == 1
    err = capsys.readouterr().err
    assert "启动失败" in err
    assert "未知厂商" in err
    assert "默认厂商：未设置" in err
    assert "工作目录：" in err


def test_empty_model_fails(capsys):
    assert main(["--model", ""]) == 1
    assert "启动失败" in capsys.readouterr().err
