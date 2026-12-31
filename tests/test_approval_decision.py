"""审批决定与工作目录文案的新增协议单元测试。"""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from porry_agent.approval import (
    ApprovalDecision,
    BashApprovalRequest,
    WriteApprovalRequest,
    format_cwd,
)

ROOT = "/Users/porry/proj"


def _bash(cwd: str) -> BashApprovalRequest:
    return BashApprovalRequest(tool_name="Bash", command="ls -l", cwd=cwd)


def test_decision_defaults_to_once_without_feedback() -> None:
    decision = ApprovalDecision(approved=True)

    assert decision.persist == "once"
    assert decision.feedback == ""


def test_decision_carries_persist_and_feedback() -> None:
    decision = ApprovalDecision(
        approved=False, persist="user", feedback="先别动 build 目录"
    )

    assert decision.approved is False
    assert decision.persist == "user"
    assert decision.feedback == "先别动 build 目录"


def test_decision_is_frozen() -> None:
    decision = ApprovalDecision(approved=True)

    with pytest.raises(FrozenInstanceError):
        decision.approved = False  # type: ignore[misc]


def test_format_cwd_hides_workspace_root() -> None:
    assert format_cwd(_bash(ROOT), ROOT) == ("", False)


def test_format_cwd_shows_relative_path_inside_workspace() -> None:
    assert format_cwd(_bash(f"{ROOT}/src/porry_agent"), ROOT) == (
        "src/porry_agent",
        False,
    )


def test_format_cwd_flags_path_outside_workspace() -> None:
    text, outside = format_cwd(_bash("/etc"), ROOT)

    assert outside is True
    assert "/etc" in text


def test_format_cwd_flags_sibling_directory_as_outside() -> None:
    text, outside = format_cwd(_bash(f"{ROOT}2"), ROOT)

    assert outside is True
    assert f"{ROOT}2" in text


def test_format_cwd_flags_relative_cwd_as_unverified() -> None:
    text, outside = format_cwd(_bash("."), ROOT)

    assert outside is True
    assert "unverified" in text


def test_format_cwd_accepts_path_objects() -> None:
    assert format_cwd(_bash(f"{ROOT}/tests"), Path(ROOT)) == ("tests", False)


def test_format_cwd_works_for_write_requests() -> None:
    request = WriteApprovalRequest(
        tool_name="write_file", target="src/a.txt", cwd=f"{ROOT}/src"
    )

    assert format_cwd(request, ROOT) == ("src", False)
