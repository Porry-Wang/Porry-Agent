from __future__ import annotations

import logging
import subprocess
from types import SimpleNamespace

import pytest

from porryagent_app import clipboard


@pytest.fixture(autouse=True)
def clear_ssh_environment(monkeypatch):
    for name in ("SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT"):
        monkeypatch.delenv(name, raising=False)


def _which_only(*available: str):
    def which(command: str) -> str | None:
        return f"/usr/bin/{command}" if command in available else None

    return which


def test_macos_uses_pbcopy_via_stdin(monkeypatch):
    monkeypatch.setattr(clipboard.sys, "platform", "darwin")
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("pbcopy"))
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)
    text = "第一行\n第二行"

    assert clipboard.copy_to_system_clipboard(text) is True
    argv, kwargs = calls[0]
    assert argv == ["pbcopy"]
    assert kwargs["input"] == text
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["shell"] is False
    assert text not in " ".join(argv)


def test_windows_uses_powershell_set_clipboard_with_utf8(monkeypatch):
    monkeypatch.setattr(clipboard.sys, "platform", "win32")
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("powershell"))
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    assert clipboard.copy_to_system_clipboard("中文") is True
    argv, kwargs = calls[0]
    assert argv[0] == "powershell"
    assert "Set-Clipboard" in argv[-1]
    assert "UTF8" in argv[-1]
    assert kwargs["input"] == "中文"
    assert kwargs["shell"] is False


def test_ssh_session_skips_system_clipboard(monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "127.0.0.1 1234 127.0.0.1 22")
    monkeypatch.setattr(
        clipboard.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("SSH 会话不应调用系统剪贴板"),
    )

    assert clipboard.copy_to_system_clipboard("内容") is False


def test_linux_falls_through_failed_backend_to_next(monkeypatch):
    monkeypatch.setattr(clipboard.sys, "platform", "linux")
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("wl-copy", "xclip"))
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1 if argv[0] == "wl-copy" else 0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    assert clipboard.copy_to_system_clipboard("内容") is True
    assert calls == [
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
    ]


def test_timeout_falls_through_and_does_not_log_text(monkeypatch, caplog):
    secret = "sk-test-secret-123456"
    monkeypatch.setattr(clipboard.sys, "platform", "linux")
    monkeypatch.setattr(clipboard.shutil, "which", _which_only("xclip", "xsel"))
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        if argv[0] == "xclip":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(clipboard.subprocess, "run", fake_run)

    with caplog.at_level(logging.WARNING):
        assert clipboard.copy_to_system_clipboard(secret) is True

    assert calls == [
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
    ]
    assert "clipboard_backend_failed" in caplog.text
    records = [r for r in caplog.records if r.getMessage() == "clipboard_backend_failed"]
    assert records
    assert records[0].backend == "xclip"
    assert secret not in caplog.text


def test_no_available_backend_returns_false(monkeypatch):
    monkeypatch.setattr(clipboard.sys, "platform", "linux")
    monkeypatch.setattr(clipboard.shutil, "which", lambda command: None)
    monkeypatch.setattr(
        clipboard.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("没有后端时不应执行子进程"),
    )

    assert clipboard.copy_to_system_clipboard("内容") is False
