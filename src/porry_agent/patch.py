"""多文件文本补丁解析、全批预检与顺序原子写入。"""

from __future__ import annotations

import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from porry_agent.atomic_write import (
    AtomicWriteError,
    atomic_write_text,
    fsync_directory,
)
from porry_agent.file_state import ReadLedger
from porry_agent.resource_budget import ResourceBudget, ResourceLimitError

MAX_PATCH_CHARACTERS = 200_000
MAX_PATCH_FILES = 50
MAX_PATCH_HUNKS = 500
MAX_FILE_BYTES = 5_000_000
MAX_PATCH_CONTENT_BYTES = 25_000_000
MAX_MATCH_CANDIDATES = 10
NEW_FILE_MODE = 0o644

PatchOperation = Literal["update", "add", "delete", "move"]


class PatchError(Exception):
    """补丁解析或应用失败，携带错误分类与部分提交回执。"""

    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        retryable: bool = False,
        applied: tuple[str, ...] = (),
        failed: str | None = None,
        uncertain: tuple[str, ...] = (),
        pending: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable
        self.applied = applied
        self.failed = failed
        self.uncertain = uncertain
        self.pending = pending


class _ChangeFailure(Exception):
    """单个文件变更失败；written 为已确认写入的路径，uncertain 为状态不确定的路径。"""

    def __init__(
        self,
        cause: BaseException,
        *,
        written: tuple[str, ...] = (),
        uncertain: tuple[str, ...] = (),
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.written = written
        self.uncertain = uncertain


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

    # 仅规范化协议换行；splitlines 会误拆正文中的 Unicode 行分隔符。
    lines = patch_text.replace("\r\n", "\n").split("\n")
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
    atomic_write_text(path, text, mode=mode)


def _unlink_file(path: Path, *, missing_ok: bool = False) -> None:
    path.unlink(missing_ok=missing_ok)
    fsync_directory(path.parent)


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


def _read_bounded(path: Path, display_path: str) -> bytes:
    """最多读取单文件预算加一字节，防止检查后增长导致无界分配。"""
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise PatchError(
            "invalid_args",
            f"文件 {display_path} 超过 {MAX_FILE_BYTES} 字节，暂不支持 apply_patch。",
        )
    return data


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


def _reject_symlink_source(root: Path, raw_path: str) -> None:
    """删除或移动前拒绝符号链接源，避免误删链接指向的目标。"""
    current = root
    for part in Path(raw_path).parts:
        current = current / part
        if current.is_symlink():
            raise PatchError(
                "invalid_patch",
                f"删除或移动源文件不能经过符号链接：{raw_path}；"
                "整批补丁未写入。",
            )


def _read_source(
    root: Path,
    read_ledger: ReadLedger,
    raw_path: str,
    *,
    reject_symlink: bool = False,
) -> tuple[Path, str, str, int]:
    path = _resolve_file(root, raw_path)
    if reject_symlink:
        _reject_symlink_source(root, raw_path)
    display_path = path.relative_to(root).as_posix()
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
        data = _read_bounded(path, display_path)
        if read_ledger.contains(path) and not read_ledger.matches(path, data):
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
        root,
        read_ledger,
        file_patch.path,
        reject_symlink=(
            file_patch.operation == "delete" or file_patch.move_to is not None
        ),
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
    current = _read_bounded(change.source, change.display_path).decode("utf-8")
    if current != change.original:
        raise PatchError(
            "stale_read",
            f"文件 {change.display_path} 在预检后发生变化；已停止后续修改。",
        )


def _assert_target_absent(change: _PreparedChange) -> None:
    if change.target is not None and change.target.exists():
        raise PatchError(
            "stale_read",
            f"目标文件 {change.target_display} 在预检后出现；已停止后续修改。",
        )


def _ensure_parent_dirs(target: Path) -> None:
    """写入前创建缺失的父目录；已创建的目录不随失败清理。"""
    missing: list[Path] = []
    ancestor = target.parent
    while not ancestor.exists():
        missing.append(ancestor)
        ancestor = ancestor.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True)


def _touched_paths(change: _PreparedChange) -> tuple[str, ...]:
    """变更可能改动的全部显示路径；move 同时涉及源和目标。"""
    if change.operation == "move":
        return (change.display_path, change.target_display)
    return (change.display_path,)


def _applied_path(change: _PreparedChange) -> str:
    """变更完整成功后记入已提交列表的显示路径。"""
    if change.operation == "move":
        return change.target_display
    return change.display_path


def _apply_change(change: _PreparedChange) -> None:
    """执行单个文件变更；失败抛 _ChangeFailure 或 PatchError，不做任何回滚。"""
    try:
        if change.operation == "add":
            _assert_target_absent(change)
        else:
            _assert_source_current(change)
            if change.operation == "move":
                _assert_target_absent(change)
    except (OSError, UnicodeDecodeError) as exc:
        raise _ChangeFailure(exc) from exc

    if change.operation == "delete":
        try:
            _unlink_file(change.source)
        except OSError as exc:
            raise _ChangeFailure(exc, uncertain=(change.display_path,)) from exc
        return

    try:
        _ensure_parent_dirs(change.target)
    except OSError as exc:
        raise _ChangeFailure(exc) from exc

    try:
        atomic_write(change.target, change.updated, mode=change.mode)
    except AtomicWriteError as exc:
        uncertain = () if exc.target_untouched else (change.target_display,)
        raise _ChangeFailure(exc, uncertain=uncertain) from exc
    except OSError as exc:
        raise _ChangeFailure(exc, uncertain=(change.target_display,)) from exc

    if change.operation == "move":
        try:
            _unlink_file(change.source)
        except OSError as exc:
            raise _ChangeFailure(
                exc,
                written=(change.target_display,),
                uncertain=(change.display_path,),
            ) from exc


def _verify_change(change: _PreparedChange) -> None:
    """写后校验；按实际确认结果区分已写入与状态不确定的路径。"""
    if change.operation == "delete":
        if change.source.exists():
            raise _ChangeFailure(
                PatchError("io_error", f"文件 {change.display_path} 删除后校验失败。"),
                uncertain=_touched_paths(change),
            )
        return
    try:
        current = _read_bounded(change.target, change.target_display).decode("utf-8")
    except PatchError as exc:
        raise _ChangeFailure(exc, uncertain=_touched_paths(change)) from exc
    except UnicodeDecodeError as exc:
        raise _ChangeFailure(
            PatchError(
                "io_error",
                f"文件 {change.target_display} 写后校验失败：内容不是 UTF-8 文本。",
            ),
            uncertain=_touched_paths(change),
        ) from exc
    if current != change.updated:
        raise _ChangeFailure(
            PatchError("io_error", f"文件 {change.target_display} 写后校验失败。"),
            uncertain=_touched_paths(change),
        )
    if change.operation == "move" and change.source.exists():
        raise _ChangeFailure(
            PatchError("io_error", f"文件 {change.display_path} 移动后源文件仍存在。"),
            written=(change.target_display,),
            uncertain=(change.display_path,),
        )


def _path_identity_parts(path: Path, root: Path) -> tuple[str, ...]:
    """生成路径比较键；Windows 与 macOS 保守按大小写不敏感处理。"""
    parts = path.relative_to(root).parts
    if os.name == "nt" or sys.platform == "darwin":
        return tuple(os.path.normcase(part).casefold() for part in parts)
    return parts


def _is_ancestor(parent: tuple[str, ...], child: tuple[str, ...]) -> bool:
    return len(parent) < len(child) and child[: len(parent)] == parent


def _validate_batch_path_conflicts(
    root: Path, prepared: list[_PreparedChange]
) -> None:
    """拒绝批次内目标别名与文件/父目录冲突，避免写入阶段才失败。"""
    entries: list[tuple[Path, str, tuple[str, ...]]] = []
    # 收集所有“可能被碰到的路径”
    for change in prepared:
        candidates = [(change.source, change.display_path)]
        if change.target is not None and change.target != change.source:
            candidates.append((change.target, change.target_display))
        for path, display in candidates:
            if path is None or display is None:
                continue
            entries.append((path, display, _path_identity_parts(path, root)))

    # 两两比较
    for index, (_, left_display, left_parts) in enumerate(entries):
        for _, right_display, right_parts in entries[index + 1 :]:
            if left_parts == right_parts:
                raise PatchError(
                    "invalid_patch",
                    f"路径 {left_display} 与 {right_display} 在当前文件系统上"
                    "可能指向同一目标；整批补丁未写入。",
                )
            if _is_ancestor(left_parts, right_parts):
                parent_display, child_display = left_display, right_display
            elif _is_ancestor(right_parts, left_parts):
                parent_display, child_display = right_display, left_display
            else:
                continue
            raise PatchError(
                "invalid_patch",
                f"路径 {parent_display} 与 {child_display} 存在文件/父目录冲突；"
                "整批补丁未写入。",
            )


def _prepare_all(
    root: Path, read_ledger: ReadLedger, file_patches: tuple[FilePatch, ...]
) -> list[_PreparedChange]:
    prepared: list[_PreparedChange] = []
    content_budget = ResourceBudget(MAX_PATCH_CONTENT_BYTES, "整批补丁新旧内容总字节数")
    for file_patch in file_patches:
        change = _prepare_change(root, read_ledger, file_patch)
        if change.original is not None:
            content_budget.consume(len(change.original.encode("utf-8")))
        if change.updated is not None:
            content_budget.consume(len(change.updated.encode("utf-8")))
        prepared.append(change)
    _validate_batch_path_conflicts(root, prepared)
    return prepared


def apply_patch(
    root: Path, read_ledger: ReadLedger, patch_text: str
) -> tuple[AppliedFile, ...]:
    """全批预检后顺序原子写入；失败即停，并报告已提交与状态不确定的文件。"""
    resolved_root = root.resolve()
    file_patches = parse_patch(patch_text)
    try:
        prepared = _prepare_all(resolved_root, read_ledger, file_patches)
    except ResourceLimitError as exc:
        raise PatchError("resource_limit", str(exc)) from exc

    applied: list[str] = []
    for index, change in enumerate(prepared):
        pending = tuple(
            path for item in prepared[index + 1 :] for path in _touched_paths(item)
        )
        try:
            _apply_change(change)
            _verify_change(change)
        except _ChangeFailure as failure:
            applied.extend(failure.written)
            raise PatchError(
                "io_error",
                f"补丁应用失败，已停止后续修改。{failure.cause}",
                retryable=True,
                applied=tuple(applied),
                failed=change.display_path,
                uncertain=failure.uncertain,
                pending=pending,
            ) from failure.cause
        except PatchError as exc:
            raise PatchError(
                exc.error_type,
                str(exc),
                retryable=exc.retryable,
                applied=tuple(applied),
                failed=change.display_path,
                uncertain=(),
                pending=pending,
            ) from exc
        except OSError as exc:
            raise PatchError(
                "io_error",
                f"补丁应用失败，已停止后续修改。{exc}",
                retryable=True,
                applied=tuple(applied),
                failed=change.display_path,
                uncertain=_touched_paths(change),
                pending=pending,
            ) from exc
        applied.append(_applied_path(change))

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
