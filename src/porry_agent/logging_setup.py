"""结构化日志：stderr 或滚动文件输出脱敏 JSON 行。"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TextIO

from porry_agent.redaction import REDACTED, redact_text

LOG_FILE_MAX_BYTES = 2_000_000
LOG_FILE_BACKUP_COUNT = 3

_SENSITIVE_ENV_MARKERS = (
    "API_KEY",
    "ACCESS_TOKEN",
    "REFRESH_TOKEN",
    "AUTH_TOKEN",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
)

_RECORD_FIELDS = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}


def _secret_values() -> tuple[str, ...]:
    """读取当前进程中可能出现在异常或请求日志里的敏感环境变量值。"""
    values = {
        value
        for name, value in os.environ.items()
        if value and any(marker in name.upper() for marker in _SENSITIVE_ENV_MARKERS)
    }
    return tuple(sorted(values, key=len, reverse=True))


def _redact_text(text: str, secrets: Iterable[str]) -> str:
    """先按值替换当前进程的敏感环境变量值，再套用核心库的脱敏规则。"""
    for secret in secrets:
        text = text.replace(secret, REDACTED)
    return redact_text(text)


def _redact_payload(value: object, secrets: Iterable[str]) -> object:
    if isinstance(value, str):
        return _redact_text(value, secrets)
    if isinstance(value, dict):
        return {
            _redact_text(str(key), secrets): _redact_payload(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_payload(item, secrets) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    """把日志记录格式化为 JSON 行，并在写盘前脱敏消息、上下文与异常。"""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(secrets)

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key not in _RECORD_FIELDS and not key.startswith("_"):
                payload[key] = value
        safe_payload = _redact_payload(payload, self._secrets)
        return json.dumps(safe_payload, ensure_ascii=False, default=str)


def default_log_path() -> Path:
    """返回 TUI 默认日志文件位置。"""
    return Path.home() / ".porryagent" / "logs" / "tui.jsonl"


def setup_logging(
    level: str = "INFO",
    *,
    stream: TextIO | None = sys.stderr,
    log_path: Path | None = None,
) -> Path | None:
    """配置根日志器；优先写滚动文件，否则写 stream，两者都无时丢弃日志。

    返回实际启用的文件路径；文件打开失败时回退到 NullHandler 并返回 None。
    httpx2 请求日志压到 WARNING，DEBUG 时跟随。
    """
    opened_path: Path | None = None
    handler: logging.Handler
    if log_path is not None:
        try:
            log_path = log_path.expanduser()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                log_path,
                maxBytes=LOG_FILE_MAX_BYTES,
                backupCount=LOG_FILE_BACKUP_COUNT,
                encoding="utf-8",
            )
            opened_path = log_path
        except OSError:
            handler = logging.NullHandler()
    elif stream is None:
        handler = logging.NullHandler()
    else:
        handler = logging.StreamHandler(stream)

    handler.setFormatter(JsonFormatter(_secret_values()))
    root = logging.getLogger()
    for old in root.handlers[:]:
        root.removeHandler(old)
        old.close()
    root.addHandler(handler)
    root.setLevel(level)
    logging.getLogger("httpx2").setLevel(
        logging.DEBUG if level == "DEBUG" else logging.WARNING
    )
    return opened_path
