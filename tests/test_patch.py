import os
import stat
from pathlib import Path

import pytest

import porry_agent.atomic_write as atomic_write_module
import porry_agent.patch as patch_module
from porry_agent.atomic_write import TEMP_FILE_PREFIX, AtomicWriteError
from porry_agent.file_state import ReadLedger
from porry_agent.patch import PatchError, apply_patch, parse_patch


def leftover_temporaries(root: Path) -> list[Path]:
    return sorted(
        item for item in root.rglob("*") if item.name.startswith(TEMP_FILE_PREFIX)
    )


def make_patch(*sections: tuple[str, list[str]]) -> str:
    lines = ["*** Begin Patch"]
    for path, hunks in sections:
        lines.append(f"*** Update File: {path}")
        for hunk in hunks:
            lines.append("@@")
            lines.extend(hunk)
    lines.append("*** End Patch")
    return "\n".join(lines)


def read_ledger(root: Path, *names: str) -> ReadLedger:
    ledger = ReadLedger()
    for name in names:
        path = (root / name).resolve()
        ledger.record(path, path.read_bytes())
    return ledger


def assert_error(error_type: str, action, *args, **kwargs) -> PatchError:
    with pytest.raises(PatchError) as exc_info:
        action(*args, **kwargs)
    assert exc_info.value.error_type == error_type
    return exc_info.value


def test_parse_patch_preserves_hunks_and_paths():
    patch = make_patch(
        (
            "app/domain.py",
            [
                [" class User:", "-    user_id: int", "+    account_id: int"],
                ["-def normalize_user_id", "+def normalize_account_id"],
            ],
        ),
        (
            "app/storage.py",
            [["-from .domain import User", "+from .domain import Account"]],
        ),
    )

    files = parse_patch(patch)

    assert len(files) == 2
    assert files[0].path == "app/domain.py"
    assert len(files[0].hunks) == 2
    assert files[0].hunks[0].old_lines == (
        "class User:",
        "    user_id: int",
    )
    assert files[0].hunks[0].new_lines == (
        "class User:",
        "    account_id: int",
    )
    assert files[1].hunks[0].new_lines == ("from .domain import Account",)


def test_parse_patch_preserves_unicode_line_separators():
    content = "first\u2028second\u0085third\u2029fourth"
    patch = (
        f"*** Begin Patch\n*** Add File: unicode.txt\n+{content}\n*** End Patch"
    )
    files = parse_patch(patch)

    assert files[0].added_lines == (content,)


def test_apply_patch_accepts_crlf_protocol_newlines(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\r\n"
        "*** Update File: a.txt\r\n"
        "@@\r\n"
        "-old\r\n"
        "+new\r\n"
        "*** End Patch"
    )

    applied = apply_patch(tmp_path, read_ledger(tmp_path, "a.txt"), patch)

    assert applied[0].path == "a.txt"
    assert target.read_text(encoding="utf-8") == "new\n"


def test_apply_patch_updates_multiple_files_and_hunks(tmp_path):
    domain = tmp_path / "domain.py"
    storage = tmp_path / "storage.py"
    domain.write_text(
        "class User:\n    user_id: int\n\n\n"
        "def normalize_user_id(value):\n    return value\n",
        encoding="utf-8",
    )
    storage.write_text(
        "from .domain import User, normalize_user_id\n\n"
        "def get_user(user_id):\n    return normalize_user_id(user_id)\n",
        encoding="utf-8",
    )
    patch = make_patch(
        (
            "domain.py",
            [
                [
                    " class User:",
                    "-    user_id: int",
                    "+    account_id: int",
                ],
                [
                    "-def normalize_user_id(value):",
                    "+def normalize_account_id(value):",
                ],
            ],
        ),
        (
            "storage.py",
            [
                [
                    "-from .domain import User, normalize_user_id",
                    "+from .domain import User, normalize_account_id",
                ],
                [
                    "-    return normalize_user_id(user_id)",
                    "+    return normalize_account_id(user_id)",
                ],
            ],
        ),
    )

    applied = apply_patch(
        tmp_path, read_ledger(tmp_path, "domain.py", "storage.py"), patch
    )

    assert [(item.path, item.hunk_count) for item in applied] == [
        ("domain.py", 2),
        ("storage.py", 2),
    ]
    assert domain.read_text(encoding="utf-8") == (
        "class User:\n    account_id: int\n\n\n"
        "def normalize_account_id(value):\n    return value\n"
    )
    assert storage.read_text(encoding="utf-8") == (
        "from .domain import User, normalize_account_id\n\n"
        "def get_user(user_id):\n    return normalize_account_id(user_id)\n"
    )


def test_apply_patch_allows_files_without_prior_read(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("old\n", encoding="utf-8")
    second.write_text("old\n", encoding="utf-8")
    patch = make_patch(
        ("first.py", [["-old", "+new"]]),
        ("second.py", [["-old", "+new"]]),
    )

    applied = apply_patch(tmp_path, read_ledger(tmp_path, "first.py"), patch)

    assert [item.path for item in applied] == ["first.py", "second.py"]
    assert first.read_text(encoding="utf-8") == "new\n"
    assert second.read_text(encoding="utf-8") == "new\n"


def test_apply_patch_rejects_source_changed_after_read(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("first old\n", encoding="utf-8")
    second.write_text("second old\n", encoding="utf-8")
    ledger = read_ledger(tmp_path, "first.py", "second.py")
    second.write_text("second external\n", encoding="utf-8")
    patch = make_patch(
        ("first.py", [["-first old", "+first new"]]),
        ("second.py", [["-second old", "+second new"]]),
    )

    error = assert_error("stale_read", apply_patch, tmp_path, ledger, patch)

    assert "second.py" in str(error)
    assert first.read_text(encoding="utf-8") == "first old\n"
    assert second.read_text(encoding="utf-8") == "second external\n"
    assert not (tmp_path / ".porry_agent").exists()


def test_apply_patch_ignores_mtime_when_content_is_unchanged(tmp_path):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    ledger = read_ledger(tmp_path, "file.py")
    status = source.stat()
    os.utime(source, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000_000))

    apply_patch(
        tmp_path,
        ledger,
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert source.read_text(encoding="utf-8") == "new\n"


def test_patch_content_budget_allows_exact_boundary(tmp_path, monkeypatch):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(patch_module, "MAX_PATCH_CONTENT_BYTES", 8)

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert source.read_text(encoding="utf-8") == "new\n"


def test_source_growth_after_stat_is_bounded(tmp_path, monkeypatch):
    source = tmp_path / "file.py"
    source.write_bytes(b"old\n")
    monkeypatch.setattr(patch_module, "MAX_FILE_BYTES", 4)
    real_open = Path.open
    read_sizes = []

    class GrowingStream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            read_sizes.append(size)
            return b"x" * size

    def growing_open(self, *args, **kwargs):
        if self == source:
            return GrowingStream()
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", growing_open)

    error = assert_error(
        "invalid_args",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert "超过 4 字节" in str(error)
    assert read_sizes == [5]
    with real_open(source, "rb") as stream:
        assert stream.read() == b"old\n"


def test_source_growth_after_preflight_stops_before_second_write(
    tmp_path, monkeypatch
):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_bytes(b"old\n")
    second.write_bytes(b"old\n")
    monkeypatch.setattr(patch_module, "MAX_FILE_BYTES", 4)
    original_write = patch_module.atomic_write

    def grow_second_after_first_write(path, text, **kwargs):
        original_write(path, text, **kwargs)
        if path == first:
            second.write_bytes(b"xxxxx")

    monkeypatch.setattr(patch_module, "atomic_write", grow_second_after_first_write)

    error = assert_error(
        "invalid_args",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_patch(
            ("first.py", [["-old", "+new"]]),
            ("second.py", [["-old", "+new"]]),
        ),
    )

    assert error.applied == ("first.py",)
    assert error.failed == "second.py"
    assert error.uncertain == ()
    assert error.pending == ()
    assert first.read_bytes() == b"new\n"
    assert second.read_bytes() == b"xxxxx"


def test_target_growth_after_write_is_reported_as_uncertain(tmp_path, monkeypatch):
    source = tmp_path / "file.py"
    source.write_bytes(b"old\n")
    monkeypatch.setattr(patch_module, "MAX_FILE_BYTES", 4)
    original_write = patch_module.atomic_write

    def grow_after_write(path, text, **kwargs):
        original_write(path, text, **kwargs)
        path.write_bytes(b"new\nxxxxx")

    monkeypatch.setattr(patch_module, "atomic_write", grow_after_write)

    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert error.applied == ()
    assert error.failed == "file.py"
    assert error.uncertain == ("file.py",)
    assert error.pending == ()
    assert source.read_bytes() == b"new\nxxxxx"


def test_patch_content_budget_rejects_before_any_write(tmp_path, monkeypatch):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(patch_module, "MAX_PATCH_CONTENT_BYTES", 7)

    error = assert_error(
        "resource_limit",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert "整批补丁新旧内容总字节数" in str(error)
    assert source.read_text(encoding="utf-8") == "old\n"
    assert not (tmp_path / ".porry_agent").exists()


def test_patch_content_budget_accumulates_across_files(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("old\n", encoding="utf-8")
    second.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(patch_module, "MAX_PATCH_CONTENT_BYTES", 15)
    patch = make_patch(
        ("first.py", [["-old", "+new"]]),
        ("second.py", [["-old", "+new"]]),
    )

    error = assert_error(
        "resource_limit",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        patch,
    )

    assert "上限 15" in str(error)
    assert first.read_text(encoding="utf-8") == "old\n"
    assert second.read_text(encoding="utf-8") == "old\n"
    assert not (tmp_path / ".porry_agent").exists()


def test_add_content_budget_counts_new_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(patch_module, "MAX_PATCH_CONTENT_BYTES", 3)

    assert_error(
        "resource_limit",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_add("new.py", "+new"),
    )

    assert not (tmp_path / "new.py").exists()
    assert not (tmp_path / ".porry_agent").exists()


def test_delete_content_budget_counts_old_bytes(tmp_path, monkeypatch):
    source = tmp_path / "old.py"
    source.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(patch_module, "MAX_PATCH_CONTENT_BYTES", 3)

    assert_error(
        "resource_limit",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "old.py"),
        make_delete("old.py"),
    )

    assert source.read_text(encoding="utf-8") == "old\n"


def test_move_content_budget_counts_old_and_new_bytes(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(patch_module, "MAX_PATCH_CONTENT_BYTES", 7)

    assert_error(
        "resource_limit",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "target.py", "-old", "+new"),
    )

    assert source.read_text(encoding="utf-8") == "old\n"
    assert not (tmp_path / "target.py").exists()


def test_preflight_failure_leaves_all_files_unchanged(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("old\n", encoding="utf-8")
    second.write_text("different\n", encoding="utf-8")
    patch = make_patch(
        ("first.py", [["-old", "+new"]]),
        ("second.py", [["-missing", "+new"]]),
    )

    error = assert_error(
        "no_match",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        patch,
    )

    assert "second.py" in str(error)
    assert first.read_text(encoding="utf-8") == "old\n"
    assert second.read_text(encoding="utf-8") == "different\n"


def test_multiple_matches_are_rejected_with_line_numbers(tmp_path):
    source = tmp_path / "dup.py"
    source.write_text("x\nx\n", encoding="utf-8")

    error = assert_error(
        "multiple_matches",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "dup.py"),
        make_patch(("dup.py", [["-x", "+y"]])),
    )

    assert "1, 2" in str(error)
    assert source.read_text(encoding="utf-8") == "x\nx\n"


def test_later_hunks_search_after_previous_replacement(tmp_path):
    source = tmp_path / "ordered.py"
    source.write_text("old\nmiddle\nold\n", encoding="utf-8")
    patch = make_patch(
        (
            "ordered.py",
            [
                ["-middle", "+old"],
                ["-old", "+new"],
            ],
        )
    )

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "ordered.py"),
        patch,
    )

    assert source.read_text(encoding="utf-8") == "old\nold\nnew\n"


def test_out_of_order_hunks_are_rejected(tmp_path):
    source = tmp_path / "ordered.py"
    source.write_text("first\nsecond\n", encoding="utf-8")
    patch = make_patch(
        (
            "ordered.py",
            [
                ["-second", "+second new"],
                ["-first", "+first new"],
            ],
        )
    )

    assert_error(
        "no_match",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "ordered.py"),
        patch,
    )
    assert source.read_text(encoding="utf-8") == "first\nsecond\n"


def test_path_escape_is_rejected(tmp_path):
    outside = tmp_path.parent / "outside-patch.txt"
    outside.write_text("old\n", encoding="utf-8")
    try:
        assert_error(
            "outside_workspace",
            apply_patch,
            tmp_path,
            ReadLedger(),
            make_patch(("../outside-patch.txt", [["-old", "+new"]])),
        )
        assert outside.read_text(encoding="utf-8") == "old\n"
    finally:
        outside.unlink(missing_ok=True)


def test_absolute_path_is_rejected(tmp_path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "file.py"
    outside.write_text("old\n", encoding="utf-8")

    assert_error(
        "outside_workspace",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_patch((str(outside), [["-old", "+new"]])),
    )
    assert outside.read_text(encoding="utf-8") == "old\n"


def test_missing_file_is_rejected(tmp_path):
    ledger = ReadLedger()
    ledger.record((tmp_path / "missing.py").resolve(), b"old\n")

    assert_error(
        "not_found",
        apply_patch,
        tmp_path,
        ledger,
        make_patch(("missing.py", [["-old", "+new"]])),
    )


def test_non_utf8_file_is_rejected(tmp_path):
    source = tmp_path / "binary.py"
    source.write_bytes(b"old\xff\n")

    assert_error(
        "unsupported_format",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "binary.py"),
        make_patch(("binary.py", [["-old", "+new"]])),
    )
    assert source.read_bytes() == b"old\xff\n"


def test_nul_file_is_rejected(tmp_path):
    source = tmp_path / "binary.py"
    source.write_bytes(b"old\x00\n")

    assert_error(
        "unsupported_format",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "binary.py"),
        make_patch(("binary.py", [["-old", "+new"]])),
    )
    assert source.read_bytes() == b"old\x00\n"


def test_crlf_is_preserved(tmp_path):
    source = tmp_path / "windows.py"
    source.write_bytes(b"first\r\nold\r\nlast\r\n")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "windows.py"),
        make_patch(("windows.py", [["-old", "+new"]])),
    )

    assert source.read_bytes() == b"first\r\nnew\r\nlast\r\n"


def test_missing_final_newline_is_preserved(tmp_path):
    source = tmp_path / "no_newline.py"
    source.write_bytes(b"first\nold")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "no_newline.py"),
        make_patch(("no_newline.py", [["-old", "+new"]])),
    )

    assert source.read_bytes() == b"first\nnew"


def test_mixed_newlines_are_rejected(tmp_path):
    source = tmp_path / "mixed.py"
    source.write_bytes(b"first\r\nold\n")

    assert_error(
        "unsupported_format",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "mixed.py"),
        make_patch(("mixed.py", [["-old", "+new"]])),
    )
    assert source.read_bytes() == b"first\r\nold\n"


def test_lone_cr_is_rejected(tmp_path):
    source = tmp_path / "old_mac.py"
    source.write_bytes(b"first\rold\r")

    assert_error(
        "unsupported_format",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "old_mac.py"),
        make_patch(("old_mac.py", [["-old", "+new"]])),
    )
    assert source.read_bytes() == b"first\rold\r"


@pytest.mark.parametrize(
    "patch,error_type",
    [
        ("", "invalid_args"),
        ("*** Begin Patch\n*** End Patch", "invalid_patch"),
        ("*** Update File: a.py\n@@\n-old\n+new\n*** End Patch", "invalid_patch"),
        (
            "*** Begin Patch\n*** Update File: a.py\n@@\n-old\n+new\n",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n@@\n+new\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n@@\n old\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n@@\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n@@\nold\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Add File: a.py\n context\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Add File: a.py\n@@\n+new\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Delete File: a.py\n@@\n-old\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Delete File: a.py\n-old\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n@@\n-old\n+new\n"
            "*** Move to: b.py\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n*** Move to: b.py\n"
            "*** Move to: c.py\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Add File: a.py\n*** Move to: b.py\n"
            "+new\n*** End Patch",
            "invalid_patch",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n*** End of File\n"
            "@@\n-old\n+new\n*** End Patch",
            "unsupported_operation",
        ),
        (
            "*** Begin Patch\n*** Update File: a.py\n@@\n-old\n+new\n"
            "*** Update File: a.py\n@@\n-old\n+new\n*** End Patch",
            "invalid_patch",
        ),
    ],
)
def test_invalid_or_unsupported_patch_is_rejected(patch, error_type):
    assert_error(error_type, parse_patch, patch)


def test_resolved_path_aliases_are_rejected_before_writing(tmp_path):
    (tmp_path / "nested").mkdir()
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")
    patch = make_patch(
        ("source.py", [["-old", "+new"]]),
        ("nested/../source.py", [["-old", "+new"]]),
    )

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        patch,
    )
    assert source.read_text(encoding="utf-8") == "old\n"


def test_write_failure_keeps_earlier_files_modified(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("first old\n", encoding="utf-8")
    second.write_text("second old\n", encoding="utf-8")
    original_write = patch_module.atomic_write

    def fail_second(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == second:
            raise OSError("disk full")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", fail_second)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        make_patch(
            ("first.py", [["-first old", "+first new"]]),
            ("second.py", [["-second old", "+second new"]]),
        ),
    )

    assert error.retryable is True
    assert "disk full" in str(error)
    assert error.applied == ("first.py",)
    assert error.failed == "second.py"
    assert error.uncertain == ("second.py",)
    assert error.pending == ()
    assert first.read_text(encoding="utf-8") == "first new\n"
    assert second.read_text(encoding="utf-8") == "second old\n"


def test_failure_stops_before_later_files(tmp_path, monkeypatch):
    names = ["a.py", "b.py", "c.py", "d.py"]
    for name in names:
        (tmp_path / name).write_text("old\n", encoding="utf-8")
    original_write = patch_module.atomic_write
    attempted: list[str] = []

    def fail_third(path: Path, text: str, *, mode: int | None = None) -> None:
        attempted.append(path.name)
        if path.name == "c.py":
            raise OSError("disk full")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", fail_third)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, *names),
        make_patch(*[(name, [["-old", "+new"]]) for name in names]),
    )

    assert attempted == ["a.py", "b.py", "c.py"]
    assert error.applied == ("a.py", "b.py")
    assert error.failed == "c.py"
    assert error.pending == ("d.py",)
    assert (tmp_path / "d.py").read_text(encoding="utf-8") == "old\n"


def test_temporary_stage_failure_reports_file_as_unmodified(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("first old\n", encoding="utf-8")
    second.write_text("second old\n", encoding="utf-8")
    original_write = patch_module.atomic_write

    def fail_second_temp(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == second:
            raise AtomicWriteError(
                "写入临时文件失败：disk full", target_untouched=True
            )
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", fail_second_temp)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        make_patch(
            ("first.py", [["-first old", "+first new"]]),
            ("second.py", [["-second old", "+second new"]]),
        ),
    )

    assert error.applied == ("first.py",)
    assert error.failed == "second.py"
    assert error.uncertain == ()
    assert second.read_text(encoding="utf-8") == "second old\n"


def test_replace_stage_failure_reports_file_as_uncertain(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("first old\n", encoding="utf-8")
    second.write_text("second old\n", encoding="utf-8")
    real_replace = os.replace

    def fail_second_replace(source, destination):
        if Path(destination) == second:
            raise OSError("replace failed")
        return real_replace(source, destination)

    monkeypatch.setattr(atomic_write_module.os, "replace", fail_second_replace)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        make_patch(
            ("first.py", [["-first old", "+first new"]]),
            ("second.py", [["-second old", "+second new"]]),
        ),
    )

    assert error.applied == ("first.py",)
    assert error.failed == "second.py"
    assert error.uncertain == ("second.py",)
    assert first.read_text(encoding="utf-8") == "first new\n"
    assert second.read_text(encoding="utf-8") == "second old\n"
    assert leftover_temporaries(tmp_path) == []


def test_post_write_verification_failure_reports_uncertain(tmp_path, monkeypatch):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    original_write = patch_module.atomic_write

    def corrupt_write(path: Path, text: str, *, mode: int | None = None) -> None:
        original_write(path, text + "corrupt", mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", corrupt_write)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert error.retryable is True
    assert error.applied == ()
    assert error.failed == "file.py"
    assert error.uncertain == ("file.py",)
    assert error.pending == ()
    assert source.read_text(encoding="utf-8") == "new\ncorrupt"


def test_post_write_verification_decode_failure_reports_uncertain(
    tmp_path, monkeypatch
):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    original_write = patch_module.atomic_write

    def corrupt_encoding(path: Path, text: str, *, mode: int | None = None) -> None:
        original_write(path, text, mode=mode)
        path.write_bytes(b"\xff")

    monkeypatch.setattr(patch_module, "atomic_write", corrupt_encoding)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert error.applied == ()
    assert error.failed == "file.py"
    assert error.uncertain == ("file.py",)
    assert error.pending == ()
    assert source.read_bytes() == b"\xff"


def test_source_changed_after_preflight_stops_without_rollback(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("first old\n", encoding="utf-8")
    second.write_text("second old\n", encoding="utf-8")
    original_write = patch_module.atomic_write

    def change_second_before_its_turn(
        path: Path, text: str, *, mode: int | None = None
    ) -> None:
        if path == first:
            second.write_text("external change\n", encoding="utf-8")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", change_second_before_its_turn)
    error = assert_error(
        "stale_read",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        make_patch(
            ("first.py", [["-first old", "+first new"]]),
            ("second.py", [["-second old", "+second new"]]),
        ),
    )

    assert error.applied == ("first.py",)
    assert error.failed == "second.py"
    assert error.uncertain == ()
    assert first.read_text(encoding="utf-8") == "first new\n"
    assert second.read_text(encoding="utf-8") == "external change\n"


def test_preflight_failure_reports_no_partial_commit(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("old\n", encoding="utf-8")
    second.write_text("different\n", encoding="utf-8")

    error = assert_error(
        "no_match",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        make_patch(
            ("first.py", [["-old", "+new"]]),
            ("second.py", [["-missing", "+new"]]),
        ),
    )

    assert error.applied == ()
    assert error.failed is None
    assert error.uncertain == ()
    assert error.pending == ()
    assert first.read_text(encoding="utf-8") == "old\n"


def test_file_permissions_are_preserved(tmp_path, assert_mode):
    source = tmp_path / "script.py"
    source.write_text("old\n", encoding="utf-8")
    source.chmod(0o755)

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "script.py"),
        make_patch(("script.py", [["-old", "+new"]])),
    )

    assert_mode(source, 0o755)
    assert source.read_text(encoding="utf-8") == "new\n"


def make_add(path: str, *lines: str) -> str:
    return "\n".join(
        ["*** Begin Patch", f"*** Add File: {path}", *lines, "*** End Patch"]
    )


def make_delete(path: str) -> str:
    return f"*** Begin Patch\n*** Delete File: {path}\n*** End Patch"


def make_move(path: str, target: str, *hunk_lines: str) -> str:
    lines = [
        "*** Begin Patch",
        f"*** Update File: {path}",
        f"*** Move to: {target}",
    ]
    if hunk_lines:
        lines.append("@@")
        lines.extend(hunk_lines)
    lines.append("*** End Patch")
    return "\n".join(lines)


def test_parse_patch_supports_add_delete_and_move():
    patch = (
        "*** Begin Patch\n"
        "*** Add File: new.py\n"
        "+hello\n"
        "*** Delete File: old.py\n"
        "*** Update File: source.py\n"
        "*** Move to: target.py\n"
        "@@\n"
        "-old\n"
        "+new\n"
        "*** End Patch"
    )

    files = parse_patch(patch)

    assert [item.operation for item in files] == ["add", "delete", "update"]
    assert files[0].added_lines == ("hello",)
    assert files[1].path == "old.py"
    assert files[2].move_to == "target.py"
    assert files[2].hunks[0].new_lines == ("new",)


def test_add_file_creates_without_prior_read(tmp_path):
    patch = make_add("new.py", "+hello", "+world")

    applied = apply_patch(tmp_path, ReadLedger(), patch)

    assert [(item.path, item.operation) for item in applied] == [("new.py", "add")]
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "hello\nworld\n"


def test_add_file_can_create_empty_file(tmp_path):
    apply_patch(tmp_path, ReadLedger(), make_add("empty.py"))

    assert (tmp_path / "empty.py").read_bytes() == b""


def test_add_file_rejects_existing_target(tmp_path):
    target = tmp_path / "new.py"
    target.write_text("keep\n", encoding="utf-8")

    assert_error(
        "invalid_patch", apply_patch, tmp_path, ReadLedger(), make_add("new.py", "+x")
    )
    assert target.read_text(encoding="utf-8") == "keep\n"


def test_add_file_creates_missing_parent_directories(tmp_path):
    apply_patch(tmp_path, ReadLedger(), make_add("a/b/c/new.py", "+x"))

    assert (tmp_path / "a" / "b" / "c" / "new.py").read_text(
        encoding="utf-8"
    ) == "x\n"


def test_add_file_rejects_parent_that_is_file(tmp_path):
    (tmp_path / "parent").write_text("file\n", encoding="utf-8")

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_add("parent/new.py", "+x"),
    )


def test_add_file_rejects_broken_symlink_target(tmp_path):
    (tmp_path / "link.py").symlink_to(tmp_path / "missing.py")

    assert_error(
        "invalid_patch", apply_patch, tmp_path, ReadLedger(), make_add("link.py", "+x")
    )
    assert not (tmp_path / "missing.py").exists()


def test_delete_file_removes_after_prior_read(tmp_path):
    source = tmp_path / "old.py"
    source.write_text("old\n", encoding="utf-8")

    applied = apply_patch(
        tmp_path, read_ledger(tmp_path, "old.py"), make_delete("old.py")
    )

    assert [(item.path, item.operation) for item in applied] == [("old.py", "delete")]
    assert not source.exists()


def test_delete_file_without_prior_read(tmp_path):
    source = tmp_path / "old.py"
    source.write_text("old\n", encoding="utf-8")

    applied = apply_patch(tmp_path, ReadLedger(), make_delete("old.py"))

    assert [item.path for item in applied] == ["old.py"]
    assert not source.exists()


def test_delete_rejects_symlink_source_before_writing(tmp_path):
    target = tmp_path / "target.py"
    target.write_text("keep\n", encoding="utf-8")
    (tmp_path / "link.py").symlink_to(target)
    other = tmp_path / "other.py"
    other.write_text("old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Update File: other.py\n"
        "@@\n"
        "-old\n"
        "+new\n"
        "*** Delete File: link.py\n"
        "*** End Patch"
    )

    assert_error("invalid_patch", apply_patch, tmp_path, ReadLedger(), patch)

    assert target.read_text(encoding="utf-8") == "keep\n"
    assert (tmp_path / "link.py").is_symlink()
    assert other.read_text(encoding="utf-8") == "old\n"


def test_delete_rejects_symlink_parent_before_writing(tmp_path):
    directory = tmp_path / "real"
    directory.mkdir()
    target = directory / "target.py"
    target.write_text("keep\n", encoding="utf-8")
    (tmp_path / "link").symlink_to(directory, target_is_directory=True)

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_delete("link/target.py"),
    )

    assert target.read_text(encoding="utf-8") == "keep\n"
    assert (tmp_path / "link").is_symlink()


def test_delete_missing_file_is_rejected(tmp_path):
    ledger = ReadLedger()
    ledger.record((tmp_path / "missing.py").resolve(), b"old\n")

    assert_error(
        "not_found",
        apply_patch,
        tmp_path,
        ledger,
        make_delete("missing.py"),
    )


def test_pure_move_preserves_content_newline_and_mode(tmp_path, assert_mode):
    source = tmp_path / "source.py"
    source.write_bytes(b"first\r\nold\r\n")
    source.chmod(0o755)

    applied = apply_patch(
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "target.py"),
    )

    assert applied[0].operation == "move"
    assert applied[0].target_path == "target.py"
    assert not source.exists()
    assert (tmp_path / "target.py").read_bytes() == b"first\r\nold\r\n"
    assert_mode(tmp_path / "target.py", 0o755)


def test_move_can_update_content(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "target.py", "-old", "+new"),
    )

    assert not source.exists()
    assert (tmp_path / "target.py").read_text(encoding="utf-8") == "new\n"


def test_move_without_prior_read(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")

    applied = apply_patch(tmp_path, ReadLedger(), make_move("source.py", "target.py"))

    assert [item.path for item in applied] == ["source.py"]
    assert not source.exists()
    assert (tmp_path / "target.py").read_text(encoding="utf-8") == "old\n"


def test_move_rejects_symlink_source_before_writing(tmp_path):
    target = tmp_path / "target.py"
    target.write_text("keep\n", encoding="utf-8")
    (tmp_path / "link.py").symlink_to(target)
    other = tmp_path / "other.py"
    other.write_text("old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Update File: other.py\n"
        "@@\n"
        "-old\n"
        "+new\n"
        "*** Update File: link.py\n"
        "*** Move to: moved.py\n"
        "*** End Patch"
    )

    assert_error("invalid_patch", apply_patch, tmp_path, ReadLedger(), patch)

    assert target.read_text(encoding="utf-8") == "keep\n"
    assert (tmp_path / "link.py").is_symlink()
    assert not (tmp_path / "moved.py").exists()
    assert other.read_text(encoding="utf-8") == "old\n"


def test_move_rejects_existing_target(tmp_path):
    source = tmp_path / "source.py"
    target = tmp_path / "target.py"
    source.write_text("old\n", encoding="utf-8")
    target.write_text("keep\n", encoding="utf-8")

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "target.py"),
    )
    assert source.read_text(encoding="utf-8") == "old\n"
    assert target.read_text(encoding="utf-8") == "keep\n"


def test_move_creates_missing_target_parent(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "deep/target.py"),
    )

    assert not source.exists()
    assert (tmp_path / "deep" / "target.py").read_text(encoding="utf-8") == "old\n"


def test_move_rejects_same_resolved_source_and_target(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "nested/../source.py"),
    )
    assert source.read_text(encoding="utf-8") == "old\n"


def test_move_rejects_broken_symlink_target(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")
    (tmp_path / "link.py").symlink_to(tmp_path / "missing.py")

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "link.py"),
    )
    assert source.exists()
    assert not (tmp_path / "missing.py").exists()


def test_add_and_move_target_conflict_is_rejected(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Add File: target.py\n"
        "+added\n"
        "*** Update File: source.py\n"
        "*** Move to: target.py\n"
        "*** End Patch"
    )

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        patch,
    )
    assert source.read_text(encoding="utf-8") == "old\n"
    assert not (tmp_path / "target.py").exists()


def test_resolved_add_and_move_target_aliases_are_rejected(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    patch = (
        "*** Begin Patch\n"
        "*** Add File: target.py\n"
        "+added\n"
        "*** Update File: source.py\n"
        "*** Move to: nested/../target.py\n"
        "*** End Patch"
    )

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        patch,
    )
    assert not (tmp_path / "target.py").exists()


def test_mixed_patch_reports_partial_commit_when_move_write_fails(
    tmp_path, monkeypatch
):
    updated = tmp_path / "updated.py"
    added = tmp_path / "added.py"
    deleted = tmp_path / "deleted.py"
    moved = tmp_path / "moved.py"
    move_target = tmp_path / "move_target.py"
    updated.write_text("updated old\n", encoding="utf-8")
    deleted.write_text("deleted old\n", encoding="utf-8")
    moved.write_text("moved old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Update File: updated.py\n"
        "@@\n"
        "-updated old\n"
        "+updated new\n"
        "*** Add File: added.py\n"
        "+added new\n"
        "*** Delete File: deleted.py\n"
        "*** Update File: moved.py\n"
        "*** Move to: move_target.py\n"
        "@@\n"
        "-moved old\n"
        "+moved new\n"
        "*** End Patch"
    )
    original_write = patch_module.atomic_write

    def fail_move_target(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == move_target:
            raise OSError("disk full")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", fail_move_target)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "updated.py", "deleted.py", "moved.py"),
        patch,
    )

    assert error.retryable is True
    assert error.applied == ("updated.py", "added.py", "deleted.py")
    assert error.failed == "moved.py"
    assert error.uncertain == ("move_target.py",)
    assert error.pending == ()
    assert updated.read_text(encoding="utf-8") == "updated new\n"
    assert added.read_text(encoding="utf-8") == "added new\n"
    assert not deleted.exists()
    assert moved.read_text(encoding="utf-8") == "moved old\n"
    assert not move_target.exists()


def test_move_source_unlink_failure_reports_partial_completion(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    target = tmp_path / "target.py"
    source.write_text("old\n", encoding="utf-8")
    original_unlink = Path.unlink

    def fail_source_unlink(self: Path, *args, **kwargs):
        if self == source:
            raise OSError("unlink failed")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_source_unlink)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "target.py"),
    )

    assert error.retryable is True
    assert error.applied == ("target.py",)
    assert error.failed == "source.py"
    assert error.uncertain == ("source.py",)
    assert source.read_text(encoding="utf-8") == "old\n"
    assert target.read_text(encoding="utf-8") == "old\n"


def test_unlink_succeeds_when_directory_fsync_fails(tmp_path, monkeypatch, caplog):
    path = tmp_path / "file.py"
    path.write_text("old\n", encoding="utf-8")
    real_fsync = os.fsync

    def fail_directory_fsync(descriptor):
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError("directory fsync failed")
        return real_fsync(descriptor)

    monkeypatch.setattr(atomic_write_module.os, "fsync", fail_directory_fsync)

    patch_module._unlink_file(path)

    assert not path.exists()
    assert "目录同步失败" in caplog.text


def test_add_verification_failure_reports_uncertain_file(tmp_path, monkeypatch):
    target = tmp_path / "new.py"
    original_write = patch_module.atomic_write

    def write_external_content(
        path: Path, text: str, *, mode: int | None = None
    ) -> None:
        original_write(path, "external\n", mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", write_external_content)
    error = assert_error(
        "io_error", apply_patch, tmp_path, ReadLedger(), make_add("new.py", "+new")
    )

    assert error.retryable is True
    assert error.applied == ()
    assert error.failed == "new.py"
    assert error.uncertain == ("new.py",)
    assert target.read_text(encoding="utf-8") == "external\n"


def test_delete_verification_failure_reports_uncertain_file(tmp_path, monkeypatch):
    source = tmp_path / "old.py"
    source.write_text("old\n", encoding="utf-8")
    original_unlink = patch_module._unlink_file

    def recreate_after_unlink(path: Path, *, missing_ok: bool = False) -> None:
        original_unlink(path, missing_ok=missing_ok)
        if path == source:
            source.write_text("external\n", encoding="utf-8")

    monkeypatch.setattr(patch_module, "_unlink_file", recreate_after_unlink)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "old.py"),
        make_delete("old.py"),
    )

    assert error.applied == ()
    assert error.failed == "old.py"
    assert error.uncertain == ("old.py",)
    assert source.read_text(encoding="utf-8") == "external\n"


def test_move_verification_failure_reports_uncertain_paths(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    target = tmp_path / "target.py"
    source.write_text("old\n", encoding="utf-8")
    original_unlink = patch_module._unlink_file

    def change_target_after_source_unlink(
        path: Path, *, missing_ok: bool = False
    ) -> None:
        original_unlink(path, missing_ok=missing_ok)
        if path == source:
            target.write_text("external\n", encoding="utf-8")

    monkeypatch.setattr(
        patch_module, "_unlink_file", change_target_after_source_unlink
    )
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "target.py"),
    )

    assert error.failed == "source.py"
    assert error.uncertain == ("source.py", "target.py")
    assert not source.exists()
    assert target.read_text(encoding="utf-8") == "external\n"


def test_move_source_still_exists_reports_target_applied(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    target = tmp_path / "target.py"
    source.write_text("old\n", encoding="utf-8")

    def keep_source(path: Path, *, missing_ok: bool = False) -> None:
        return None

    monkeypatch.setattr(patch_module, "_unlink_file", keep_source)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        make_move("source.py", "target.py"),
    )

    assert error.applied == ("target.py",)
    assert error.failed == "source.py"
    assert error.uncertain == ("source.py",)
    assert source.read_text(encoding="utf-8") == "old\n"
    assert target.read_text(encoding="utf-8") == "old\n"


def test_pending_move_reports_both_source_and_target(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Add File: first.py\n"
        "+new\n"
        "*** Update File: source.py\n"
        "*** Move to: target.py\n"
        "*** End Patch"
    )

    def fail_add(path: Path, text: str, *, mode: int | None = None) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(patch_module, "atomic_write", fail_add)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "source.py"),
        patch,
    )

    assert error.failed == "first.py"
    assert error.pending == ("source.py", "target.py")
    assert source.read_text(encoding="utf-8") == "old\n"
    assert not (tmp_path / "target.py").exists()


def test_target_appearing_after_preflight_stops_without_rollback(
    tmp_path, monkeypatch
):
    first = tmp_path / "first.py"
    target = tmp_path / "target.py"
    first.write_text("old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Update File: first.py\n"
        "@@\n"
        "-old\n"
        "+new\n"
        "*** Add File: target.py\n"
        "+added\n"
        "*** End Patch"
    )
    original_write = patch_module.atomic_write

    def create_target_before_add(path: Path, text: str, *, mode: int | None = None):
        if path == first:
            target.write_text("external\n", encoding="utf-8")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", create_target_before_add)
    error = assert_error(
        "stale_read", apply_patch, tmp_path, read_ledger(tmp_path, "first.py"), patch
    )

    assert error.applied == ("first.py",)
    assert error.failed == "target.py"
    assert error.uncertain == ()
    assert first.read_text(encoding="utf-8") == "new\n"
    assert target.read_text(encoding="utf-8") == "external\n"


def test_move_source_changed_after_preflight_stops_without_rollback(
    tmp_path, monkeypatch
):
    first = tmp_path / "first.py"
    source = tmp_path / "source.py"
    target = tmp_path / "target.py"
    first.write_text("first old\n", encoding="utf-8")
    source.write_text("source old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Update File: first.py\n"
        "@@\n"
        "-first old\n"
        "+first new\n"
        "*** Update File: source.py\n"
        "*** Move to: target.py\n"
        "*** End Patch"
    )
    original_write = patch_module.atomic_write

    def change_source(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == first:
            source.write_text("external\n", encoding="utf-8")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", change_source)
    error = assert_error(
        "stale_read",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "source.py"),
        patch,
    )

    assert error.applied == ("first.py",)
    assert error.failed == "source.py"
    assert error.uncertain == ()
    assert first.read_text(encoding="utf-8") == "first new\n"
    assert source.read_text(encoding="utf-8") == "external\n"
    assert not target.exists()


def test_delete_stays_applied_when_later_update_fails(tmp_path, monkeypatch):
    deleted = tmp_path / "deleted.py"
    second = tmp_path / "second.py"
    deleted.write_text("old\n", encoding="utf-8")
    second.write_text("old\n", encoding="utf-8")
    patch = (
        "*** Begin Patch\n"
        "*** Delete File: deleted.py\n"
        "*** Update File: second.py\n"
        "@@\n"
        "-old\n"
        "+new\n"
        "*** End Patch"
    )
    original_write = patch_module.atomic_write

    def fail_second(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == second:
            raise OSError("disk full")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", fail_second)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "deleted.py", "second.py"),
        patch,
    )

    assert error.applied == ("deleted.py",)
    assert error.failed == "second.py"
    assert not deleted.exists()
    assert second.read_text(encoding="utf-8") == "old\n"


def test_apply_patch_creates_no_state_directory(tmp_path):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert not (tmp_path / ".porry_agent").exists()
    assert leftover_temporaries(tmp_path) == []
    assert source.read_text(encoding="utf-8") == "new\n"


def test_delete_only_line_yields_empty_file(tmp_path):
    source = tmp_path / "file.py"
    source.write_bytes(b"only\n")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-only"]])),
    )

    assert source.read_bytes() == b""


def test_delete_all_lines_yields_empty_file(tmp_path):
    source = tmp_path / "file.py"
    source.write_bytes(b"a\nb\n")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-a", "-b"]])),
    )

    assert source.read_bytes() == b""


def test_delete_all_crlf_lines_yields_empty_file(tmp_path):
    source = tmp_path / "file.py"
    source.write_bytes(b"a\r\nb\r\n")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-a", "-b"]])),
    )

    assert source.read_bytes() == b""


def test_multiple_matches_error_is_bounded(tmp_path):
    source = tmp_path / "file.py"
    source.write_bytes(b"x\n" * 5000)

    error = assert_error(
        "multiple_matches",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-x"]])),
    )

    message = str(error)
    assert len(message) < 1000
    assert "匹配 5000 处" in message
    assert "仅显示前 10 处" in message
    assert source.read_bytes() == b"x\n" * 5000


def test_partial_add_keeps_created_directory_and_first_file(tmp_path, monkeypatch):
    original_write = patch_module.atomic_write

    def fail_second(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == tmp_path / "newdir" / "second.py":
            raise OSError("disk full")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", fail_second)
    patch = "\n".join(
        [
            "*** Begin Patch",
            "*** Add File: newdir/first.py",
            "+one",
            "*** Add File: newdir/second.py",
            "+two",
            "*** End Patch",
        ]
    )

    error = assert_error("io_error", apply_patch, tmp_path, ReadLedger(), patch)

    assert error.applied == ("newdir/first.py",)
    assert error.failed == "newdir/second.py"
    assert (tmp_path / "newdir" / "first.py").read_text(encoding="utf-8") == "one\n"
    assert not (tmp_path / "newdir" / "second.py").exists()


def test_add_preflight_failure_creates_no_directories(tmp_path):
    existing = tmp_path / "keep.py"
    existing.write_text("keep\n", encoding="utf-8")
    patch = "\n".join(
        [
            "*** Begin Patch",
            "*** Add File: fresh/dir/new.py",
            "+x",
            "*** Update File: keep.py",
            "@@",
            "-absent",
            "+y",
            "*** End Patch",
        ]
    )

    assert_error(
        "no_match", apply_patch, tmp_path, read_ledger(tmp_path, "keep.py"), patch
    )

    assert not (tmp_path / "fresh").exists()
    assert existing.read_text(encoding="utf-8") == "keep\n"


def test_add_rejects_symlink_parent_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "link").symlink_to(outside, target_is_directory=True)

    assert_error(
        "invalid_patch",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_add("link/new.py", "+x"),
    )
    assert not (outside / "new.py").exists()


def test_add_rejects_deep_non_directory_ancestor(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b").write_text("file\n", encoding="utf-8")

    assert_error(
        "invalid_patch", apply_patch, tmp_path, ReadLedger(), make_add("a/b/c.py", "+x")
    )


def test_two_adds_share_created_directory(tmp_path):
    patch = "\n".join(
        [
            "*** Begin Patch",
            "*** Add File: tests/test_one.py",
            "+one",
            "*** Add File: tests/test_two.py",
            "+two",
            "*** End Patch",
        ]
    )

    apply_patch(tmp_path, ReadLedger(), patch)

    assert (tmp_path / "tests" / "test_one.py").read_text(encoding="utf-8") == "one\n"
    assert (tmp_path / "tests" / "test_two.py").read_text(encoding="utf-8") == "two\n"


@pytest.mark.parametrize(
    "paths", [("node", "node/child.txt"), ("node/child.txt", "node")]
)
def test_add_rejects_batch_file_parent_conflict_before_writing(tmp_path, paths):
    patch = "\n".join(
        [
            "*** Begin Patch",
            f"*** Add File: {paths[0]}",
            "+first",
            f"*** Add File: {paths[1]}",
            "+second",
            "*** End Patch",
        ]
    )

    error = assert_error("invalid_patch", apply_patch, tmp_path, ReadLedger(), patch)

    assert "文件/父目录冲突" in str(error)
    assert not any(tmp_path.iterdir())


def test_add_rejects_case_aliases_on_case_insensitive_filesystem(tmp_path):
    probe = tmp_path / "case_probe"
    probe.write_text("", encoding="utf-8")
    if not (tmp_path / "CASE_PROBE").exists():
        pytest.skip("当前文件系统区分大小写")
    patch = "\n".join(
        [
            "*** Begin Patch",
            "*** Add File: Foo.txt",
            "+one",
            "*** Add File: foo.txt",
            "+two",
            "*** End Patch",
        ]
    )

    error = assert_error("invalid_patch", apply_patch, tmp_path, ReadLedger(), patch)

    assert "可能指向同一目标" in str(error)
    assert not (tmp_path / "Foo.txt").exists()
    assert not (tmp_path / "foo.txt").exists()
