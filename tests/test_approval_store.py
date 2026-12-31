import json
import stat

from porry_agent.approval import BashApprovalRequest
from porry_agent.approval_store import (
    SECRET_REFUSED,
    ApprovalStore,
    normalize_command,
)
from porry_agent.redaction import contains_secret, redact_text

ROOT = "/workspace/project"


def _request(command: str = "npm test", cwd: str = ROOT) -> BashApprovalRequest:
    return BashApprovalRequest(tool_name="Bash", command=command, cwd=cwd)


def test_redact_text_covers_common_secret_shapes():
    secrets = [
        "sk-test-123456789",
        "fake-password",
        "fake-bearer-token",
        "fake-cli-token",
        "fake-url-password",
        "ghp_" + "a" * 30,
        "sk_live_" + "b" * 24,
        "AKIA" + "C" * 16,
    ]
    private_key = (
        "-----BEGIN PRIVATE KEY-----\nfake-key-material\n-----END PRIVATE KEY-----"
    )
    text = "\n".join(
        [
            f"OPENAI_API_KEY={secrets[0]}",
            f'password: "{secrets[1]}"',
            f"Authorization: Bearer {secrets[2]}",
            f"--token {secrets[3]}",
            f"https://user:{secrets[4]}@example.com",
            secrets[5],
            secrets[6],
            secrets[7],
            private_key,
            "MONKEY=banana",
        ]
    )

    redacted = redact_text(text)

    for secret in secrets:
        assert secret not in redacted
    assert "fake-key-material" not in redacted
    assert redacted.count("[已脱敏]") >= 8
    assert "Authorization: [已脱敏]" in redacted
    assert "MONKEY=banana" in redacted


def test_contains_secret_agrees_with_redaction():
    assert contains_secret("curl -H 'Authorization: Bearer abc123'")
    assert contains_secret("deploy --token abc123")
    assert not contains_secret("npm test")
    assert not contains_secret("git status --short")


def test_normalize_command_only_collapses_whitespace():
    assert normalize_command("npm   test\n -q ") == "npm test -q"
    assert normalize_command("npm test") == "npm test"


def test_missing_file_matches_nothing_and_creates_nothing(tmp_path):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)

    assert store.matches(_request()) is False
    assert not path.exists()


def test_remember_then_match(tmp_path):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)

    assert store.remember(_request()) is None
    assert store.matches(_request()) is True
    assert ApprovalStore(path).matches(_request()) is True


def test_stored_entry_keeps_original_command_text(tmp_path):
    path = tmp_path / "approvals.json"
    ApprovalStore(path).remember(_request("npm   test"))

    document = json.loads(path.read_text(encoding="utf-8"))

    assert document["version"] == 1
    assert document["approvals"] == [
        {"tool": "Bash", "command": "npm   test", "cwd": ROOT}
    ]


def test_match_ignores_whitespace_but_not_content(tmp_path):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)
    store.remember(_request("npm   test"))

    assert store.matches(_request("npm test")) is True
    assert store.matches(_request("npm test --watch")) is False
    assert store.matches(_request("npm  test")) is True


def test_match_requires_same_cwd(tmp_path):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)
    store.remember(_request(cwd="/workspace/project"))

    assert store.matches(_request(cwd="/workspace/project")) is True
    assert store.matches(_request(cwd="/workspace/project/sub")) is False
    assert store.matches(_request(cwd="/other/project")) is False


def test_remember_is_idempotent(tmp_path):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)

    assert store.remember(_request()) is None
    assert store.remember(_request("npm  test")) is None

    document = json.loads(path.read_text(encoding="utf-8"))
    assert len(document["approvals"]) == 1


def test_secret_command_is_never_persisted(tmp_path):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)

    reason = store.remember(_request("curl -H 'Authorization: Bearer abc123'"))

    assert reason == SECRET_REFUSED
    assert not path.exists()
    assert store.matches(_request("curl -H 'Authorization: Bearer abc123'")) is False


def test_corrupted_file_is_treated_as_empty(tmp_path):
    path = tmp_path / "approvals.json"
    path.write_text("{ not json", encoding="utf-8")
    store = ApprovalStore(path)

    assert store.matches(_request()) is False
    assert store.remember(_request()) is None
    assert store.matches(_request()) is True


def test_malformed_entries_are_skipped(tmp_path):
    path = tmp_path / "approvals.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "approvals": [
                    {"tool": "Bash", "command": "npm test"},
                    {"tool": "Bash", "command": "git status", "cwd": ROOT},
                    "not-an-object",
                ],
            }
        ),
        encoding="utf-8",
    )
    store = ApprovalStore(path)

    assert store.matches(_request("git status")) is True
    assert store.matches(_request("npm test")) is False


def test_unexpected_document_shape_is_treated_as_empty(tmp_path):
    path = tmp_path / "approvals.json"
    path.write_text(json.dumps(["npm test"]), encoding="utf-8")

    assert ApprovalStore(path).matches(_request()) is False


def test_write_failure_reports_reason_without_raising(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    store = ApprovalStore(blocker / "approvals.json")

    reason = store.remember(_request())

    assert reason is not None
    assert "失败" in reason
    assert store.matches(_request()) is False


def test_file_is_owner_only(tmp_path):
    path = tmp_path / "approvals.json"
    ApprovalStore(path).remember(_request())

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
