"""多文件文本补丁解析、整体预检与回滚写入。"""

from __future__ import annotations

import logging
import stat
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from porry_agent import journal
from porry_agent.file_state import ReadLedger
from porry_agent.resource_budget import ResourceBudget, ResourceLimitError

logger = logging.getLogger(__name__)

MAX_PATCH_CHARACTERS = 200_000
MAX_PATCH_FILES = 50
MAX_PATCH_HUNKS = 500
MAX_FILE_BYTES = 5_000_000
MAX_PATCH_CONTENT_BYTES = 25_000_000
MAX_MATCH_CANDIDATES = 10
NEW_FILE_MODE = 0o644

PatchOperation = Literal["update", "add", "delete", "move"]


class PatchError(Exception):
    """补丁解析或应用失败，携带工具层需要的错误分类。"""

    def __init__(
        self, error_type: str, message: str, *, retryable: bool = False
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable


@dataclass(frozen=True)
class PatchHunk:
    """一个 hunk 的旧行与新行；上下文行同时属于两侧。"""

    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]


@dataclass(frozen=True)
class FilePatch:
    """单个文件区段；move_to 仅用于 Update File 的重命名。"""

    path: str
    hunks: tuple[PatchHunk, ...] = ()
    operation: PatchOperation = "update"
    move_to: str | None = None
    added_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class AppliedFile:
    """成功应用的文件、操作类型及 hunk 数量。"""

    path: str
    hunk_count: int
    operation: PatchOperation = "update"
    target_path: str | None = None


@dataclass(frozen=True)
class _PreparedChange:
    operation: PatchOperation
    source: Path | None
    target: Path | None
    display_path: str
    target_display: str | None
    original: str | None
    updated: str | None
    mode: int | None
    hunk_count: int
    created_dirs: list[Path] = field(default_factory=list)


def _validate_patch_path(raw_path: str, label: str) -> None:
    if not raw_path or "\x00" in raw_path:
        raise PatchError("invalid_patch", f"{label} 路径不能为空或含 NUL。")


def parse_patch(patch_text: str) -> tuple[FilePatch, ...]:
    """解析 Begin/Add/Delete/Update/Move/End 格式。"""
    if not isinstance(patch_text, str) or not patch_text:
        raise PatchError("invalid_args", "patch 必须是非空字符串。")
    if len(patch_text) > MAX_PATCH_CHARACTERS:
        raise PatchError(
            "invalid_args",
            f"patch 过长：最多支持 {MAX_PATCH_CHARACTERS} 个字符。",
        )

    lines = patch_text.splitlines()
    if len(lines) < 3 or lines[0] != "*** Begin Patch":
        raise PatchError("invalid_patch", "patch 必须以 *** Begin Patch 开始。")
    if lines[-1] != "*** End Patch":
        raise PatchError("invalid_patch", "patch 必须以 *** End Patch 结束。")

    files: list[FilePatch] = []
    paths: set[str] = set()
    current_path: str | None = None
    current_operation: PatchOperation = "update"
    current_move: str | None = None
    current_hunks: list[PatchHunk] = []
    current_added: list[str] = []
    current_old: list[str] = []
    current_new: list[str] = []
    hunk_count = 0
    in_hunk = False

    def finish_hunk() -> None:
        nonlocal current_old, current_new, hunk_count, in_hunk
        if current_path is None:
            raise PatchError("invalid_patch", "hunk 前必须先声明 Update File。")
        if not current_old:
            raise PatchError(
                "invalid_patch", "每个 hunk 必须包含至少一行上下文或删除内容。"
            )
        if tuple(current_old) == tuple(current_new):
            raise PatchError("invalid_patch", "hunk 没有产生实际修改。")
        current_hunks.append(PatchHunk(tuple(current_old), tuple(current_new)))
        current_old = []
        current_new = []
        in_hunk = False
        hunk_count += 1
        if hunk_count > MAX_PATCH_HUNKS:
            raise PatchError(
                "invalid_args", f"patch 最多支持 {MAX_PATCH_HUNKS} 个 hunk。"
            )

    def finish_file() -> None:
        nonlocal current_path, current_operation, current_move
        nonlocal current_hunks, current_added, in_hunk
        if current_path is None:
            return
        if in_hunk:
            finish_hunk()
        if current_operation == "add":
            files.append(
                FilePatch(
                    current_path,
                    operation="add",
                    added_lines=tuple(current_added),
                )
            )
        elif current_operation == "delete":
            if current_hunks:
                raise PatchError(
                    "invalid_patch", f"Delete File {current_path} 不能包含 hunk。"
                )
            files.append(FilePatch(current_path, operation="delete"))
        else:
            if not current_hunks and current_move is None:
                raise PatchError(
                    "invalid_patch", f"文件 {current_path} 没有有效 hunk。"
                )
            files.append(
                FilePatch(
                    current_path,
                    tuple(current_hunks),
                    operation="update",
                    move_to=current_move,
                )
            )
        current_path = None
        current_operation = "update"
        current_move = None
        current_hunks = []
        current_added = []

    def start_file(path: str, operation: PatchOperation) -> None:
        nonlocal current_path, current_operation, current_move
        finish_file()
        _validate_patch_path(path, "文件")
        if path in paths:
            raise PatchError("invalid_patch", f"文件 {path} 重复出现。")
        paths.add(path)
        if len(paths) > MAX_PATCH_FILES:
            raise PatchError(
                "invalid_args", f"patch 最多支持 {MAX_PATCH_FILES} 个文件。"
            )
        current_path = path
        current_operation = operation
        current_move = None

    for line in lines[1:-1]:
        if line.startswith("*** Update File: "):
            start_file(line.removeprefix("*** Update File: "), "update")
            continue
        if line.startswith("*** Add File: "):
            start_file(line.removeprefix("*** Add File: "), "add")
            continue
        if line.startswith("*** Delete File: "):
            start_file(line.removeprefix("*** Delete File: "), "delete")
            continue

        if line.startswith("*** Move to: "):
            if current_path is None or current_operation != "update":
                raise PatchError(
                    "invalid_patch", "Move to 只能用于 Update File 区段。"
                )
            if current_move is not None:
                raise PatchError("invalid_patch", "一个区段只能有一个 Move to。")
            if current_hunks or in_hunk:
                raise PatchError(
                    "invalid_patch", "Move to 必须位于所有 hunk 之前。"
                )
            move_to = line.removeprefix("*** Move to: ")
            _validate_patch_path(move_to, "Move to")
            current_move = move_to
            continue

        if line.startswith("*** Move to:") or line.startswith("*** End of File"):
            raise PatchError(
                "unsupported_operation", "当前不支持该 Move to 或文件末尾标记格式。"
            )
        if line.startswith("***"):
            raise PatchError("invalid_patch", f"不支持的指令：{line}")

        if line == "@@":
            if current_operation != "update":
                raise PatchError(
                    "invalid_patch", "只有 Update File 区段可以包含 @@ hunk。"
                )
            if current_path is None:
                raise PatchError(
                    "invalid_patch", "hunk 前必须先声明 Update File。"
                )
            if in_hunk:
                finish_hunk()
            in_hunk = True
            continue

        if current_operation == "add":
            if not line.startswith("+"):
                raise PatchError(
                    "invalid_patch", "Add File 内容行必须以 + 开头。"
                )
            current_added.append(line[1:])
            continue

        if current_operation == "delete":
            raise PatchError(
                "invalid_patch", "Delete File 区段不能包含内容行或 hunk。"
            )

        if current_path is None or not in_hunk:
            raise PatchError("invalid_patch", "修改行必须位于 @@ hunk 内。")
        prefix = line[:1]
        if prefix not in {" ", "+", "-"}:
            raise PatchError(
                "invalid_patch", "hunk 行必须以空格、+ 或 - 开头。"
            )
        content = line[1:]
        if prefix in {" ", "-"}:
            current_old.append(content)
        if prefix in {" ", "+"}:
            current_new.append(content)

    finish_file()
    if not files:
        raise PatchError("invalid_patch", "patch 中没有文件区段。")
    return tuple(files)


def atomic_write(path: Path, text: str, *, mode: int | None = None) -> None:
    """保留或指定文件权限，原子写入并同步文件和父目录。"""
    journal.atomic_write_text(path, text, mode=mode)


def _unlink_file(path: Path, *, missing_ok: bool = False) -> None:
    path.unlink(missing_ok=missing_ok)
    journal.fsync_directory(path.parent)


def _resolve_file(root: Path, raw_path: str) -> Path:
    relative = Path(raw_path)
    if relative.is_absolute():
        raise PatchError("outside_workspace", "补丁文件路径必须是工作区相对路径。")
    try:
        path = (root / relative).resolve()
    except (OSError, RuntimeError) as exc:
        raise PatchError("invalid_args", f"无法解析补丁路径：{raw_path}") from exc
    if not path.is_relative_to(root):
        raise PatchError(
            "outside_workspace", f"补丁路径越界：{raw_path} 不在工作区内。"
        )
    return path


def _source_lines(text: str, newline: str) -> tuple[list[str], bool]:
    if not text:
        return [], False
    trailing_newline = text.endswith(newline)
    parts = text.split(newline)
    if trailing_newline:
        parts = parts[:-1]
    return parts, trailing_newline


def detect_newline(text: str) -> str:
    has_crlf = "\r\n" in text
    has_lf = "\n" in text.replace("\r\n", "")
    has_lone_cr = "\r" in text.replace("\r\n", "")
    if has_lf or has_lone_cr:
        if has_crlf:
            raise PatchError(
                "unsupported_format", "文件包含混合换行符，暂不支持 apply_patch。"
            )
        if has_lone_cr:
            raise PatchError(
                "unsupported_format", "文件包含单独 CR 换行符，暂不支持 apply_patch。"
            )
    return "\r\n" if has_crlf else "\n"


def _match_hunk(
    lines: list[str],
    hunk: PatchHunk,
    *,
    display_path: str,
    hunk_index: int,
    start: int,
) -> int:
    width = len(hunk.old_lines)
    old_lines = list(hunk.old_lines)
    positions = [
        index
        for index in range(start, len(lines) - width + 1)
        if lines[index : index + width] == old_lines
    ]
    if not positions:
        raise PatchError(
            "no_match",
            f"{display_path} 第 {hunk_index} 个 hunk 未匹配；整批补丁未写入。",
        )
    if len(positions) > 1:
        shown = positions[:MAX_MATCH_CANDIDATES]
        numbers = ", ".join(str(index + 1) for index in shown)
        if len(positions) > MAX_MATCH_CANDIDATES:
            numbers += f"，仅显示前 {MAX_MATCH_CANDIDATES} 处"
        raise PatchError(
            "multiple_matches",
            f"{display_path} 第 {hunk_index} 个 hunk 匹配 {len(positions)} 处"
            f"（行 {numbers}）；请增加上下文。整批补丁未写入。",
        )
    return positions[0]


def _read_source(
    root: Path, read_ledger: ReadLedger, raw_path: str
) -> tuple[Path, str, str, int]:
    path = _resolve_file(root, raw_path)
    display_path = path.relative_to(root).as_posix()
    if not read_ledger.contains(path):
        raise PatchError(
            "stale_read", f"{display_path} 尚未 read_file；整批补丁未写入。"
        )
    if not path.is_file():
        raise PatchError(
            "not_found", f"文件不存在：{display_path}；整批补丁未写入。"
        )
    try:
        status = path.stat()
        if status.st_size > MAX_FILE_BYTES:
            raise PatchError(
                "invalid_args",
                f"文件 {display_path} 超过 {MAX_FILE_BYTES} 字节，暂不支持 apply_patch。",
            )
        data = path.read_bytes()
        if not read_ledger.matches(path, data):
            raise PatchError(
                "stale_read",
                f"{display_path} 在 read_file 后已变化；整批补丁未写入。",
            )
        text = data.decode("utf-8")
    except PatchError:
        raise
    except UnicodeDecodeError as exc:
        raise PatchError(
            "unsupported_format", f"文件 {display_path} 不是 UTF-8 文本。"
        ) from exc
    except OSError as exc:
        raise PatchError("io_error", f"无法读取文件 {display_path}：{exc}") from exc
    if "\x00" in text:
        raise PatchError(
            "unsupported_format", f"文件 {display_path} 包含 NUL，暂不支持 apply_patch。"
        )
    return path, display_path, text, stat.S_IMODE(status.st_mode)


def _validate_target(root: Path, raw_path: str, label: str) -> tuple[Path, str]:
    target = _resolve_file(root, raw_path)
    display_path = target.relative_to(root).as_posix()
    lexical_path = root / Path(raw_path)
    if lexical_path.is_symlink() or lexical_path.exists() or target.exists():
        raise PatchError(
            "invalid_patch",
            f"{label}目标 {display_path} 已存在或是符号链接，不能覆盖；整批补丁未写入。",
        )
    ancestor = (root / Path(raw_path)).parent
    while ancestor != root:
        if ancestor.is_symlink():
            raise PatchError(
                "invalid_patch",
                f"{label}目标 {display_path} 的父路径含符号链接；整批补丁未写入。",
            )
        if ancestor.exists() and not ancestor.is_dir():
            raise PatchError(
                "invalid_patch",
                f"{label}目标 {display_path} 的父路径不是目录；整批补丁未写入。",
            )
        ancestor = ancestor.parent
    return target, display_path


def _apply_hunks(text: str, hunks: tuple[PatchHunk, ...], display_path: str) -> str:
    if not hunks:
        return text
    newline = detect_newline(text)
    lines, trailing_newline = _source_lines(text, newline)
    search_start = 0
    for hunk_index, hunk in enumerate(hunks, start=1):
        position = _match_hunk(
            lines,
            hunk,
            display_path=display_path,
            hunk_index=hunk_index,
            start=search_start,
        )
        lines[position : position + len(hunk.old_lines)] = list(hunk.new_lines)
        search_start = position + len(hunk.new_lines)
    updated = newline.join(lines)
    if trailing_newline and lines:
        updated += newline
    return updated


def _check_updated_size(updated: str, display_path: str) -> None:
    if len(updated.encode("utf-8")) > MAX_FILE_BYTES:
        raise PatchError(
            "invalid_args",
            f"文件 {display_path} 修改后超过 {MAX_FILE_BYTES} 字节，暂不支持 apply_patch。",
        )


def _prepare_change(
    root: Path, read_ledger: ReadLedger, file_patch: FilePatch
) -> _PreparedChange:
    if file_patch.operation == "add":
        target, target_display = _validate_target(root, file_patch.path, "新增")
        updated = "\n".join(file_patch.added_lines)
        if file_patch.added_lines:
            updated += "\n"
        _check_updated_size(updated, target_display)
        return _PreparedChange(
            operation="add",
            source=None,
            target=target,
            display_path=target_display,
            target_display=target_display,
            original=None,
            updated=updated,
            mode=NEW_FILE_MODE,
            hunk_count=0,
        )

    source, display_path, original, mode = _read_source(
        root, read_ledger, file_patch.path
    )
    if file_patch.operation == "delete":
        return _PreparedChange(
            operation="delete",
            source=source,
            target=None,
            display_path=display_path,
            target_display=None,
            original=original,
            updated=None,
            mode=mode,
            hunk_count=0,
        )

    updated = _apply_hunks(original, file_patch.hunks, display_path)
    _check_updated_size(updated, display_path)
    if file_patch.move_to is None:
        return _PreparedChange(
            operation="update",
            source=source,
            target=source,
            display_path=display_path,
            target_display=display_path,
            original=original,
            updated=updated,
            mode=mode,
            hunk_count=len(file_patch.hunks),
        )

    target, target_display = _validate_target(root, file_patch.move_to, "移动")
    if target == source:
        raise PatchError(
            "invalid_patch",
            f"移动源和目标相同：{display_path}；整批补丁未写入。",
        )
    return _PreparedChange(
        operation="move",
        source=source,
        target=target,
        display_path=display_path,
        target_display=target_display,
        original=original,
        updated=updated,
        mode=mode,
        hunk_count=len(file_patch.hunks),
    )


def _assert_source_current(change: _PreparedChange) -> None:
    if change.source is None or change.original is None:
        return
    current = change.source.read_bytes().decode("utf-8")
    if current != change.original:
        raise PatchError(
            "stale_read",
            f"文件 {change.display_path} 在预检后发生变化；整批补丁未写入。",
        )


def _assert_target_absent(change: _PreparedChange) -> None:
    if change.target is not None and change.target.exists():
        raise PatchError(
            "stale_read",
            f"目标文件 {change.target_display} 在预检后出现；整批补丁未写入。",
        )


def _ensure_parent_dirs(target: Path, created: list[Path]) -> None:
    """写入前创建缺失的父目录，逐层记录已创建目录供回滚清理。"""
    missing: list[Path] = []
    ancestor = target.parent
    while not ancestor.exists():
        missing.append(ancestor)
        ancestor = ancestor.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True)
        created.append(directory)


def _apply_change(change: _PreparedChange) -> None:
    if change.operation == "add":
        _assert_target_absent(change)
        _ensure_parent_dirs(change.target, change.created_dirs)
        atomic_write(change.target, change.updated, mode=change.mode)
        return
    if change.operation == "delete":
        _assert_source_current(change)
        _unlink_file(change.source)
        return
    if change.operation == "move":
        _assert_source_current(change)
        _assert_target_absent(change)
        _ensure_parent_dirs(change.target, change.created_dirs)
        atomic_write(change.target, change.updated, mode=change.mode)
        _unlink_file(change.source)
        return
    _assert_source_current(change)
    atomic_write(change.source, change.updated, mode=change.mode)


def _verify_change(change: _PreparedChange) -> None:
    if change.operation == "delete":
        if change.source.exists():
            raise PatchError(
                "io_error", f"文件 {change.display_path} 删除后校验失败。", retryable=True
            )
        return
    current = change.target.read_bytes().decode("utf-8")
    if current != change.updated:
        raise PatchError(
            "io_error", f"文件 {change.target_display} 写后校验失败。", retryable=True
        )
    if change.operation == "move" and change.source.exists():
        raise PatchError(
            "io_error", f"文件 {change.display_path} 移动后源文件仍存在。", retryable=True
        )


def _prepare_all(
    root: Path, read_ledger: ReadLedger, file_patches: tuple[FilePatch, ...]
) -> list[_PreparedChange]:
    prepared: list[_PreparedChange] = []
    seen_paths: set[Path] = set()
    content_budget = ResourceBudget(MAX_PATCH_CONTENT_BYTES, "整批补丁新旧内容总字节数")
    for file_patch in file_patches:
        change = _prepare_change(root, read_ledger, file_patch)
        if change.original is not None:
            content_budget.consume(len(change.original.encode("utf-8")))
        if change.updated is not None:
            content_budget.consume(len(change.updated.encode("utf-8")))
        touched_paths = [change.source]
        if change.target is not None and change.target != change.source:
            touched_paths.append(change.target)
        for path in touched_paths:
            if path is None:
                continue
            if path in seen_paths:
                display = path.relative_to(root).as_posix()
                raise PatchError(
                    "invalid_patch",
                    f"路径 {display} 在补丁中重复出现或发生目标冲突；整批补丁未写入。",
                )
            seen_paths.add(path)
        prepared.append(change)
    return prepared


def _journal_files(prepared: list[_PreparedChange]) -> list[journal.JournalFile]:
    files: list[journal.JournalFile] = []
    for change in prepared:
        if change.operation == "add":
            files.append(
                journal.JournalFile(
                    path=change.target_display,
                    kind="add",
                    old=None,
                    mode=None,
                    new=change.updated.encode("utf-8"),
                    new_mode=change.mode,
                )
            )
        elif change.operation == "delete":
            files.append(
                journal.JournalFile(
                    path=change.display_path,
                    kind="delete",
                    old=change.original.encode("utf-8"),
                    mode=change.mode,
                    new=None,
                    new_mode=None,
                )
            )
        elif change.operation == "move":
            files.append(
                journal.JournalFile(
                    path=change.display_path,
                    kind="delete",
                    old=change.original.encode("utf-8"),
                    mode=change.mode,
                    new=None,
                    new_mode=None,
                )
            )
            files.append(
                journal.JournalFile(
                    path=change.target_display,
                    kind="add",
                    old=None,
                    mode=None,
                    new=change.updated.encode("utf-8"),
                    new_mode=change.mode,
                )
            )
        else:
            files.append(
                journal.JournalFile(
                    path=change.display_path,
                    kind="update",
                    old=change.original.encode("utf-8"),
                    mode=change.mode,
                    new=change.updated.encode("utf-8"),
                    new_mode=change.mode,
                )
            )
    return files


def apply_patch(
    root: Path, read_ledger: ReadLedger, patch_text: str
) -> tuple[AppliedFile, ...]:
    """整体预检后在事务日志保护下应用补丁；失败回滚，崩溃后可恢复。"""
    resolved_root = root.resolve()
    file_patches = parse_patch(patch_text)
    try:
        with journal.journal_lock(resolved_root):
            report = journal.recover_journal_unlocked(resolved_root)
            if report.needs_attention:
                raise PatchError(
                    "needs_attention",
                    "工作区存在需要人工处理的事务日志："
                    f"{', '.join(report.needs_attention)}；已停止写入。",
                )
            if report.errors:
                raise PatchError(
                    "journal_corrupt",
                    f"事务日志恢复失败：{'；'.join(report.errors)}",
                    retryable=True,
                )
            prepared = _prepare_all(resolved_root, read_ledger, file_patches)
            transaction_id = journal.begin_transaction(
                resolved_root, _journal_files(prepared)
            )
            try:
                journal.mark_state(resolved_root, transaction_id, "applying")
                for change in prepared:
                    _apply_change(change)
                for change in prepared:
                    _verify_change(change)
            except journal.JournalError:
                with suppress(OSError, journal.JournalError):
                    journal.cleanup_transaction(resolved_root, transaction_id)
                raise
            except Exception as exc:
                recovery = journal.recover_journal_unlocked(resolved_root)
                if (
                    recovery.needs_attention
                    or recovery.errors
                    or transaction_id not in recovery.rolled_back
                ):
                    details = list(recovery.errors)
                    if recovery.needs_attention:
                        details.append(
                            "需要人工处理：" + ", ".join(recovery.needs_attention)
                        )
                    detail = "；".join(details) or "事务未确认回滚"
                    raise PatchError(
                        "io_error",
                        f"补丁写入失败：{exc}；回滚未完成：{detail}",
                        retryable=True,
                    ) from exc
                for change in reversed(prepared):
                    for directory in reversed(change.created_dirs):
                        with suppress(OSError):
                            directory.rmdir()
                if isinstance(exc, PatchError):
                    raise
                raise PatchError(
                    "io_error", f"补丁写入失败：{exc}；已回滚已写文件。", retryable=True
                ) from exc
            journal.mark_state(resolved_root, transaction_id, "committed")
            try:
                journal.cleanup_transaction(resolved_root, transaction_id)
            except (OSError, journal.JournalError) as exc:
                logger.warning("补丁已提交，但事务日志清理失败：%s", exc)
    except journal.JournalError as exc:
        raise PatchError(
            exc.error_type, str(exc), retryable=exc.retryable
        ) from exc
    except ResourceLimitError as exc:
        raise PatchError("resource_limit", str(exc)) from exc
    except OSError as exc:
        raise PatchError(
            "io_error", f"事务日志失败：{exc}", retryable=True
        ) from exc

    return tuple(
        AppliedFile(
            change.display_path,
            change.hunk_count,
            operation=change.operation,
            target_path=(
                change.target_display if change.operation == "move" else None
            ),
        )
        for change in prepared
    )
