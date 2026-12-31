import json
import logging

import pytest

import porry_agent.logging_setup as logging_setup
from porry_agent.logging_setup import setup_logging


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    httpx2 = logging.getLogger("httpx2")
    handlers, level, h_level = root.handlers[:], root.level, httpx2.level
    yield
    for handler in root.handlers[:]:
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)
    httpx2.setLevel(h_level)


def test_httpx2_pinned_to_warning_at_info(restore_logging):
    setup_logging("INFO")
    assert logging.getLogger().level == logging.INFO
    assert logging.getLogger("httpx2").level == logging.WARNING


def test_httpx2_follows_debug(restore_logging):
    setup_logging("DEBUG")
    assert logging.getLogger().level == logging.DEBUG
    assert logging.getLogger("httpx2").level == logging.DEBUG


def test_file_logging_writes_redacted_json_and_exception(
    restore_logging, monkeypatch, tmp_path
):
    secret = "sk-test-123456789abcdef"
    monkeypatch.setenv("OPENLUX_API_KEY", secret)
    log_path = tmp_path / "logs" / "tui.jsonl"

    assert setup_logging("INFO", stream=None, log_path=log_path) == log_path
    logger = logging.getLogger("porryagent.test")
    logger.info("Authorization: Bearer %s", secret)
    try:
        raise RuntimeError(f"token={secret}")
    except RuntimeError:
        logger.exception("turn failed")
    for handler in logging.getLogger().handlers:
        handler.flush()

    content = log_path.read_text(encoding="utf-8")
    assert secret not in content
    assert "[已脱敏]" in content
    records = [json.loads(line) for line in content.splitlines()]
    assert records[0]["message"] == "Authorization: [已脱敏]"
    assert records[1]["level"] == "ERROR"
    assert "RuntimeError" in records[1]["exc"]
    assert secret not in records[1]["exc"]


def test_none_stream_without_file_keeps_null_handler(restore_logging):
    assert setup_logging("INFO", stream=None) is None
    assert len(logging.getLogger().handlers) == 1
    assert isinstance(logging.getLogger().handlers[0], logging.NullHandler)


def test_file_open_failure_falls_back_to_null_handler(restore_logging, tmp_path):
    assert setup_logging("INFO", stream=None, log_path=tmp_path) is None
    assert len(logging.getLogger().handlers) == 1
    assert isinstance(logging.getLogger().handlers[0], logging.NullHandler)


def test_file_logging_rotates_at_size_limit(restore_logging, monkeypatch, tmp_path):
    monkeypatch.setattr(logging_setup, "LOG_FILE_MAX_BYTES", 300)
    log_path = tmp_path / "tui.jsonl"
    setup_logging("INFO", stream=None, log_path=log_path)
    logger = logging.getLogger("porryagent.test")

    for index in range(10):
        logger.info("rotation event %s %s", index, "x" * 80)
    for handler in logging.getLogger().handlers:
        handler.flush()

    assert log_path.is_file()
    assert (tmp_path / "tui.jsonl.1").is_file()
    assert log_path.stat().st_size <= 300


def test_log_redaction_uses_core_rules(restore_logging, tmp_path):
    """日志侧不再自带正则：没有进程内敏感值时，结果必须与核心库完全一致。"""
    log_path = tmp_path / "tui.jsonl"
    setup_logging("INFO", stream=None, log_path=log_path)
    logger = logging.getLogger("porryagent.test")

    logger.info("env MY_TOKEN=abc123456 pwd=hunter2hunter2")
    logger.info("run tool --password hunter2hunter2")
    for handler in logging.getLogger().handlers:
        handler.flush()

    content = log_path.read_text(encoding="utf-8")
    assert "abc123456" not in content
    assert "hunter2hunter2" not in content
    assert logging_setup._redact_text("MY_TOKEN=abc123456", ()) == "MY_TOKEN=[已脱敏]"


def test_log_redacts_process_secret_value_without_pattern(
    restore_logging, monkeypatch, tmp_path
):
    """值级脱敏仍独立生效：规则命不中的裸值也要遮盖。"""
    secret = "plain-value-no-pattern-987"
    monkeypatch.setenv("MY_CREDENTIAL", secret)
    log_path = tmp_path / "tui.jsonl"
    setup_logging("INFO", stream=None, log_path=log_path)

    logging.getLogger("porryagent.test").info("连接失败：%s", secret)
    for handler in logging.getLogger().handlers:
        handler.flush()

    content = log_path.read_text(encoding="utf-8")
    assert secret not in content
    assert "[已脱敏]" in content
