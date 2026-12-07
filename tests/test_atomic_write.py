import os
import stat
from pathlib import Path

import pytest

import porry_agent.atomic_write as atomic_write_module
from porry_agent.atomic_write import (
    TEMP_FILE_PREFIX,
    AtomicWriteError,
    atomic_write_bytes,
    atomic_write_text,
    fsync_directory,
)


def leftover_temporaries(directory: Path) -> list[Path]:
    return sorted(
        item
        for item in directory.iterdir()
        if item.name.startswith(TEMP_FILE_PREFIX)
    )


def test_atomic_write_text_creates_new_file(tmp_path):
    target = tmp_path / "new.txt"

    atomic_write_text(target, "hello\n")

    assert target.read_text(encoding="utf-8") == "hello\n"
    assert leftover_temporaries(tmp_path) == []


def test_atomic_write_bytes_overwrites_existing_file(tmp_path):
    target = tmp_path / "file.bin"
    target.write_bytes(b"old")

    atomic_write_bytes(target, b"new-and-longer")

    assert target.read_bytes() == b"new-and-longer"
    assert leftover_temporaries(tmp_path) == []


def test_atomic_write_preserves_existing_mode(tmp_path, assert_mode):
    target = tmp_path / "script.sh"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o755)

    atomic_write_text(target, "new\n")

    assert_mode(target, 0o755)


def test_atomic_write_applies_explicit_mode(tmp_path, assert_mode):
    target = tmp_path / "new.txt"

    atomic_write_text(target, "hello\n", mode=0o600)

    assert_mode(target, 0o600)


def test_temporary_file_is_created_in_target_directory(tmp_path, monkeypatch):
    target = tmp_path / "nested" / "file.txt"
    target.parent.mkdir()
    captured: dict[str, Path] = {}
    real_replace = os.replace

    def capture(source, destination):
        captured["source"] = Path(source)
        captured["destination"] = Path(destination)
        return real_replace(source, destination)

    monkeypatch.setattr(atomic_write_module.os, "replace", capture)

    atomic_write_text(target, "hello\n")

    assert captured["source"].parent == target.parent
    assert captured["destination"] == target


def test_temporary_stage_failure_keeps_target_and_cleans_up(tmp_path, monkeypatch):
    target = tmp_path / "file.txt"
    target.write_text("old\n", encoding="utf-8")

    def fail_sync(descriptor):
        raise OSError("disk full")

    monkeypatch.setattr(atomic_write_module.os, "fsync", fail_sync)

    with pytest.raises(AtomicWriteError) as exc_info:
        atomic_write_text(target, "new\n")

    assert exc_info.value.target_untouched is True
    assert target.read_text(encoding="utf-8") == "old\n"
    assert leftover_temporaries(tmp_path) == []


def test_replace_failure_reports_target_as_not_untouched(tmp_path, monkeypatch):
    target = tmp_path / "file.txt"
    target.write_text("old\n", encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("replace failed")

    monkeypatch.setattr(atomic_write_module.os, "replace", fail_replace)

    with pytest.raises(AtomicWriteError) as exc_info:
        atomic_write_text(target, "new\n")

    assert exc_info.value.target_untouched is False
    assert target.read_text(encoding="utf-8") == "old\n"
    assert leftover_temporaries(tmp_path) == []


def test_directory_sync_failure_only_warns(tmp_path, monkeypatch, caplog):
    target = tmp_path / "file.txt"
    real_fsync = os.fsync

    def fail_directory_sync(descriptor):
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError("directory fsync failed")
        return real_fsync(descriptor)

    monkeypatch.setattr(atomic_write_module.os, "fsync", fail_directory_sync)

    atomic_write_text(target, "hello\n")

    assert target.read_text(encoding="utf-8") == "hello\n"
    assert "目录同步失败" in caplog.text


def test_fsync_directory_ignores_missing_directory(tmp_path, caplog):
    fsync_directory(tmp_path / "missing")

    assert "无法打开目录进行同步" in caplog.text
