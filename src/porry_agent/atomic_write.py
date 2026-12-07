"""单文件原子替换：同目录临时文件、独占创建、同步后替换，不做原地截断写入。"""

from __future__ import annotations

import logging
import os
import stat
import tempfile
from contextlib import suppress
from pathlib import Path

logger = logging.getLogger(__name__)

TEMP_FILE_PREFIX = ".porry-tmp-"


class AtomicWriteError(OSError):
    """原子写入失败；target_untouched 为 True 表示目标文件确认未被改动。"""

    def __init__(self, message: str, *, target_untouched: bool) -> None:
        super().__init__(message)
        self.target_untouched = target_untouched


def fsync_directory(path: Path) -> None:
    """尽力同步目录元数据；失败只记录，不改变已完成文件操作的结果。"""
    if os.name == "nt":
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError as exc:
        logger.warning("无法打开目录进行同步 %s：%s", path, exc)
        return
    try:
        os.fsync(descriptor)
    except OSError as exc:
        logger.warning("目录同步失败 %s：%s", path, exc)
    finally:
        with suppress(OSError):
            os.close(descriptor)


def _discard_temporary(temporary: str) -> None:
    """清理残留临时文件；清理失败不影响原始错误。"""
    with suppress(OSError):
        Path(temporary).unlink(missing_ok=True)


def atomic_write_bytes(path: Path, data: bytes, *, mode: int | None = None) -> None:
    """把字节原子写入目标路径；失败时目标要么未被改动，要么状态不确定。"""
    try:
        existing_mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    except OSError as exc:
        raise AtomicWriteError(
            f"无法读取目标文件权限 {path}：{exc}", target_untouched=True
        ) from exc
    effective_mode = mode if mode is not None else existing_mode
    try:
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=TEMP_FILE_PREFIX
        )
    except OSError as exc:
        raise AtomicWriteError(
            f"无法在 {path.parent} 创建临时文件：{exc}", target_untouched=True
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            if effective_mode is not None and os.name != "nt":
                os.fchmod(stream.fileno(), effective_mode)
            os.fsync(stream.fileno())
        if effective_mode is not None and os.name == "nt":
            os.chmod(temporary, effective_mode)
    except BaseException as exc:
        _discard_temporary(temporary)
        if isinstance(exc, OSError):
            raise AtomicWriteError(
                f"写入临时文件失败：{exc}", target_untouched=True
            ) from exc
        raise
    try:
        os.replace(temporary, path)
    except BaseException as exc:
        _discard_temporary(temporary)
        if isinstance(exc, OSError):
            raise AtomicWriteError(
                f"替换目标文件失败：{exc}", target_untouched=False
            ) from exc
        raise
    fsync_directory(path.parent)


def atomic_write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    """把文本按 UTF-8 原子写入目标路径。"""
    atomic_write_bytes(path, text.encode("utf-8"), mode=mode)
