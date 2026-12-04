"""文件内容版本与先读后写账本。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileVersion:
    """一次读取对应的内容指纹；mtime 不参与正确性判断。"""

    sha256: str
    size: int

    @classmethod
    def from_bytes(cls, data: bytes) -> FileVersion:
        return cls(sha256=hashlib.sha256(data).hexdigest(), size=len(data))


class ReadLedger:
    """记录已读文件版本，并校验当前内容是否仍与读取时一致。"""

    def __init__(self) -> None:
        self._versions: dict[Path, FileVersion] = {}

    def contains(self, path: Path) -> bool:
        return path in self._versions

    def record(self, path: Path, data: bytes) -> None:
        self._versions[path] = FileVersion.from_bytes(data)

    def matches(self, path: Path, data: bytes) -> bool:
        version = self._versions.get(path)
        return version is not None and version == FileVersion.from_bytes(data)

    def invalidate(self, *paths: Path | None) -> None:
        for path in paths:
            if path is not None:
                self._versions.pop(path, None)
