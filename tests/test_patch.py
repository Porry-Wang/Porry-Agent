import os
from pathlib import Path

import pytest

import porry_agent.patch as patch_module
from porry_agent import journal
from porry_agent.file_state import ReadLedger
from porry_agent.patch import PatchError, apply_patch, parse_patch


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


def test_apply_patch_requires_read_for_every_file(tmp_path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("old\n", encoding="utf-8")
    second.write_text("old\n", encoding="utf-8")
    patch = make_patch(
        ("first.py", [["-old", "+new"]]),
        ("second.py", [["-old", "+new"]]),
    )

    error = assert_error(
        "stale_read", apply_patch, tmp_path, read_ledger(tmp_path, "first.py"), patch
    )

    assert "second.py" in str(error)
    assert first.read_text(encoding="utf-8") == "old\n"
    assert second.read_text(encoding="utf-8") == "old\n"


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
    assert not (tmp_path / journal.TRANSACTION_DIRECTORY).exists()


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


def test_patch_content_budget_rejects_before_journal_or_write(tmp_path, monkeypatch):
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
    assert not (tmp_path / journal.TRANSACTION_DIRECTORY).exists()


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
    assert not (tmp_path / journal.TRANSACTION_DIRECTORY).exists()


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
    assert not (tmp_path / journal.TRANSACTION_DIRECTORY).exists()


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


def test_write_failure_rolls_back_previous_file(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("first old\n", encoding="utf-8")
    second.write_text("second old\n", encoding="utf-8")
    original_write = patch_module.atomic_write

    def fail_second(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == second and text == "second new\n":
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
    assert first.read_text(encoding="utf-8") == "first old\n"
    assert second.read_text(encoding="utf-8") == "second old\n"


def test_post_write_verification_conflict_preserves_content(tmp_path, monkeypatch):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    original_write = patch_module.atomic_write
    calls = 0

    def corrupt_first_write(path: Path, text: str, *, mode: int | None = None) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            original_write(path, text + "corrupt", mode=mode)
        else:
            original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", corrupt_first_write)
    error = assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    assert error.retryable is True
    assert source.read_text(encoding="utf-8") == "new\ncorrupt"
    assert calls == 1
    assert journal.recover_journal(tmp_path).needs_attention


def test_file_changed_after_preflight_preserves_conflict(tmp_path, monkeypatch):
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
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "second.py"),
        make_patch(
            ("first.py", [["-first old", "+first new"]]),
            ("second.py", [["-second old", "+second new"]]),
        ),
    )

    assert "回滚未完成" in str(error)
    assert first.read_text(encoding="utf-8") == "first new\n"
    assert second.read_text(encoding="utf-8") == "external change\n"
    assert journal.recover_journal(tmp_path).needs_attention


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


def test_delete_file_requires_prior_read(tmp_path):
    source = tmp_path / "old.py"
    source.write_text("old\n", encoding="utf-8")

    assert_error(
        "stale_read",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_delete("old.py"),
    )
    assert source.read_text(encoding="utf-8") == "old\n"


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


def test_move_requires_prior_read(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("old\n", encoding="utf-8")

    assert_error(
        "stale_read",
        apply_patch,
        tmp_path,
        ReadLedger(),
        make_move("source.py", "target.py"),
    )
    assert source.exists()
    assert not (tmp_path / "target.py").exists()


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


def test_mixed_patch_rolls_back_when_move_write_fails(tmp_path, monkeypatch):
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
        if path == move_target and text == "moved new\n":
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
    assert updated.read_text(encoding="utf-8") == "updated old\n"
    assert not added.exists()
    assert deleted.read_text(encoding="utf-8") == "deleted old\n"
    assert moved.read_text(encoding="utf-8") == "moved old\n"
    assert not move_target.exists()


def test_move_source_unlink_failure_rolls_back_target(tmp_path, monkeypatch):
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
    assert source.read_text(encoding="utf-8") == "old\n"
    assert not target.exists()


def test_unlink_succeeds_when_directory_fsync_fails(tmp_path, monkeypatch, caplog):
    path = tmp_path / "file.py"
    path.write_text("old\n", encoding="utf-8")
    real_fsync = os.fsync

    def fail_directory_fsync(descriptor):
        if journal.stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError("directory fsync failed")
        return real_fsync(descriptor)

    monkeypatch.setattr(journal.os, "fsync", fail_directory_fsync)

    patch_module._unlink_file(path)

    assert not path.exists()
    assert "目录同步失败" in caplog.text


def test_add_post_write_verification_conflict_preserves_file(tmp_path, monkeypatch):
    target = tmp_path / "new.py"
    original_write = patch_module.atomic_write

    def corrupt_add(path: Path, text: str, *, mode: int | None = None) -> None:
        if path == target:
            original_write(path, text + "corrupt", mode=mode)
        else:
            original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", corrupt_add)
    error = assert_error(
        "io_error", apply_patch, tmp_path, ReadLedger(), make_add("new.py", "+new")
    )

    assert error.retryable is True
    assert target.read_text(encoding="utf-8") == "new\ncorrupt"
    assert journal.recover_journal(tmp_path).needs_attention


def test_update_rollback_preserves_external_change(tmp_path, monkeypatch):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("first old\n", encoding="utf-8")
    second.write_text("second old\n", encoding="utf-8")
    original_write = patch_module.atomic_write

    def change_first_before_second(
        path: Path, text: str, *, mode: int | None = None
    ) -> None:
        if path == second and text == "second new\n":
            first.write_text("external change\n", encoding="utf-8")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", change_first_before_second)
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

    assert "回滚未完成" in str(error)
    assert first.read_text(encoding="utf-8") == "external change\n"
    assert second.read_text(encoding="utf-8") == "second old\n"
    assert journal.recover_journal(tmp_path).needs_attention


def test_add_rollback_preserves_external_file(tmp_path, monkeypatch):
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

    assert "回滚未完成" in str(error)
    assert target.read_text(encoding="utf-8") == "external\n"
    assert journal.recover_journal(tmp_path).needs_attention


def test_delete_rollback_preserves_external_file(tmp_path, monkeypatch):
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

    assert "回滚未完成" in str(error)
    assert source.read_text(encoding="utf-8") == "external\n"
    assert journal.recover_journal(tmp_path).needs_attention


def test_move_rollback_preserves_external_target(tmp_path, monkeypatch):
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

    assert "回滚未完成" in str(error)
    assert not source.exists()
    assert target.read_text(encoding="utf-8") == "external\n"
    assert journal.recover_journal(tmp_path).needs_attention


def test_target_appearing_after_preflight_preserves_conflict(tmp_path, monkeypatch):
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
        "io_error", apply_patch, tmp_path, read_ledger(tmp_path, "first.py"), patch
    )

    assert "回滚未完成" in str(error)
    assert first.read_text(encoding="utf-8") == "new\n"
    assert target.read_text(encoding="utf-8") == "external\n"
    assert journal.recover_journal(tmp_path).needs_attention


def test_move_source_changed_after_preflight_preserves_conflict(tmp_path, monkeypatch):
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
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "first.py", "source.py"),
        patch,
    )

    assert "回滚未完成" in str(error)
    assert first.read_text(encoding="utf-8") == "first new\n"
    assert source.read_text(encoding="utf-8") == "external\n"
    assert not target.exists()
    assert journal.recover_journal(tmp_path).needs_attention


def test_delete_rollback_restores_permissions(tmp_path, monkeypatch, assert_mode):
    deleted = tmp_path / "deleted.py"
    second = tmp_path / "second.py"
    deleted.write_text("old\n", encoding="utf-8")
    deleted.chmod(0o755)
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
        if path == second and text == "new\n":
            raise OSError("disk full")
        original_write(path, text, mode=mode)

    monkeypatch.setattr(patch_module, "atomic_write", fail_second)
    assert_error(
        "io_error",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "deleted.py", "second.py"),
        patch,
    )

    assert deleted.read_text(encoding="utf-8") == "old\n"
    assert_mode(deleted, 0o755)
    assert second.read_text(encoding="utf-8") == "old\n"


def test_apply_patch_cleans_journal_on_success(tmp_path):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-old", "+new"]])),
    )

    transactions = tmp_path / journal.TRANSACTION_DIRECTORY
    assert not transactions.exists() or not any(transactions.iterdir())
    assert source.read_text(encoding="utf-8") == "new\n"


def test_apply_patch_succeeds_when_committed_cleanup_fails(
    tmp_path, monkeypatch, caplog
):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")

    def fail_cleanup(root: Path, transaction_id: str) -> None:
        raise OSError("cleanup failed")

    with monkeypatch.context() as scoped:
        scoped.setattr(journal, "cleanup_transaction", fail_cleanup)
        applied = apply_patch(
            tmp_path,
            read_ledger(tmp_path, "file.py"),
            make_patch(("file.py", [["-old", "+new"]])),
        )

    assert len(applied) == 1
    assert source.read_text(encoding="utf-8") == "new\n"
    assert "清理失败" in caplog.text
    transactions = tmp_path / journal.TRANSACTION_DIRECTORY
    assert len(list(transactions.iterdir())) == 1

    report = journal.recover_journal(tmp_path)

    assert report.cleaned
    assert source.read_text(encoding="utf-8") == "new\n"


def test_apply_patch_recovers_applying_journal_before_next_write(tmp_path):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    transaction_id = journal.begin_transaction(
        tmp_path,
        [journal.JournalFile("file.py", "update", b"old\n", 0o644, b"crash\n", 0o644)],
    )
    journal.mark_state(tmp_path, transaction_id, "applying")
    source.write_text("crash\n", encoding="utf-8")
    ledger = ReadLedger()
    ledger.record(source.resolve(), b"old\n")

    apply_patch(
        tmp_path,
        ledger,
        make_patch(("file.py", [["-old", "+final"]])),
    )

    assert source.read_text(encoding="utf-8") == "final\n"
    transactions = tmp_path / journal.TRANSACTION_DIRECTORY
    assert not transactions.exists() or not any(transactions.iterdir())


def test_apply_patch_recovers_committed_journal_without_rollback(tmp_path):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    transaction_id = journal.begin_transaction(
        tmp_path,
        [journal.JournalFile("file.py", "update", b"old\n", 0o644, b"new\n", 0o644)],
    )
    journal.mark_state(tmp_path, transaction_id, "applying")
    source.write_text("new\n", encoding="utf-8")
    journal.mark_state(tmp_path, transaction_id, "committed")

    apply_patch(
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-new", "+final"]])),
    )

    assert source.read_text(encoding="utf-8") == "final\n"


def test_apply_patch_blocks_when_journal_needs_attention(tmp_path):
    source = tmp_path / "file.py"
    source.write_text("old\n", encoding="utf-8")
    transaction_id = journal.begin_transaction(
        tmp_path,
        [journal.JournalFile("file.py", "update", b"old\n", 0o644, b"new\n", 0o644)],
    )
    journal.mark_state(tmp_path, transaction_id, "applying")
    source.write_text("external\n", encoding="utf-8")

    error = assert_error(
        "needs_attention",
        apply_patch,
        tmp_path,
        read_ledger(tmp_path, "file.py"),
        make_patch(("file.py", [["-external", "+final"]])),
    )

    assert transaction_id in str(error)
    assert source.read_text(encoding="utf-8") == "external\n"


def test_apply_patch_maps_journal_lock_busy(tmp_path):
    with journal.journal_lock(tmp_path):
        error = assert_error(
            "journal_locked",
            apply_patch,
            tmp_path,
            ReadLedger(),
            make_patch(("file.py", [["-old", "+new"]])),
        )

    assert error.retryable is True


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


def test_add_rollback_removes_created_directories(tmp_path, monkeypatch):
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

    assert_error("io_error", apply_patch, tmp_path, ReadLedger(), patch)

    assert not (tmp_path / "newdir").exists()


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
