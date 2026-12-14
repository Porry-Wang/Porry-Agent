"""对话归档：把驱逐出界面的较早条目写入滚动 JSONL 文件。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

ARCHIVE_MAX_BYTES = 5_000_000
ARCHIVE_BACKUP_COUNT = 3


class TranscriptRecord(TypedDict):
    kind: str
    title: str
    body: str


class TranscriptArchive:
    """追加写入对话记录，并在文件超过上限时轮转。"""

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = ARCHIVE_MAX_BYTES,
        backup_count: int = ARCHIVE_BACKUP_COUNT,
    ) -> None:
        self.path = path.expanduser()
        self._max_bytes = max_bytes
        self._backup_count = backup_count

    def append(self, records: list[TranscriptRecord]) -> None:
        """写入一批记录；调用方负责保证内容已经脱敏。"""
        if not records:
            return
        payload = "".join(
            json.dumps(
                {
                    "ts": datetime.now(tz=UTC).isoformat(),
                    **record,
                },
                ensure_ascii=False,
            )
            + "\n"
            for record in records
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rotate_if_needed(len(payload.encode("utf-8")))
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(payload)

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        if not self.path.exists():
            return
        if self.path.stat().st_size + incoming_bytes <= self._max_bytes:
            return
        for index in range(self._backup_count, 0, -1):
            source = self.path if index == 1 else Path(f"{self.path}.{index - 1}")
            target = Path(f"{self.path}.{index}")
            if source.exists():
                source.replace(target)
