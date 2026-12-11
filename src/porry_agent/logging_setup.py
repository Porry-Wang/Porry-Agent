"""结构化日志：stderr 输出 JSON 行。"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import TextIO


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO", *, stream: TextIO | None = sys.stderr) -> None:
    """配置根日志器：JSON 行输出到 stream；stream 为 None 时装 NullHandler 丢弃全部日志。

    httpx2 请求日志压到 WARNING，DEBUG 时跟随。
    """
    handler: logging.Handler = (
        logging.NullHandler() if stream is None else logging.StreamHandler(stream)
    )
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    for old in root.handlers[:]:
        root.removeHandler(old)
        old.close()
    root.addHandler(handler)
    root.setLevel(level)
    logging.getLogger("httpx2").setLevel(
        logging.DEBUG if level == "DEBUG" else logging.WARNING
    )
