import json
from pathlib import Path

import pytest

from porry_agent.__main__ import main, make_cli_approval
from porry_agent.approval import (
    ApprovalDecision,
    BashApprovalRequest,
    WriteApprovalRequest,
)
from porry_agent.approval_store import ApprovalStore
from porry_agent.messages import Message, ToolCall
from porry_agent.provider import MockProvider


@pytest.fixture(autouse=True)
def _isolated_approval_store(monkeypatch, tmp_path):
    """把默认长期授权文件指到临时目录，测试不读写真实 home。"""
    monkeypatch.setattr(
        "porry_agent.__main__.ApprovalStore",
        lambda: ApprovalStore(tmp_path / "approvals.json"),
    )


class _ScriptedProvider:
    """先请求一次工具调用，再给出最终回复的离线 Provider。"""

    def __init__(self, tool_name: str, arguments: str) -> None:
        self._tool_name = tool_name
        self._arguments = arguments
        self._calls = 0

    def complete(self, messages: list[Message]) -> Message:
        self._calls += 1
        if self._calls == 1:
            return Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name=self._tool_name,
                        arguments=self._arguments,
                    )
                ],
            )
        return Message(role="assistant", content="完成")

    def stream_complete(
        self,
        messages: list[Message],
        *,
        on_text_delta,
        on_progress=None,
        should_stop=None,
    ) -> Message:
        reply = self.complete(messages)
        on_text_delta(reply.content)
        return reply

    def close(self) -> None:
        return None


def test_default_mock_warns(capsys):
    assert main(["你好"]) == 0
    out = capsys.readouterr()
    assert "模型：mock｜默认厂商：未设置｜类型：离线 mock" in out.out
    assert "[警告] 未指定模型" in out.err
    assert "mock: 你好" in out.out
    assert "[done] turns=1 stop=completed" in out.out


def test_explicit_mock_env_no_warning(monkeypatch, capsys):
    monkeypatch.setenv("PORRY_AGENT_MODEL", "mock")
    assert main(["你好"]) == 0
    out = capsys.readouterr()
    assert "模型：mock" in out.out
    assert "[警告]" not in out.err


def test_explicit_mock_cli_no_warning(capsys):
    assert main(["--model", "mock", "你好"]) == 0
    out = capsys.readouterr()
    assert "模型：mock" in out.out
    assert "[警告]" not in out.err


def test_env_file_model_and_vendor(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text(
        "PORRY_AGENT_MODEL=qwen3.8-flash\nPORRY_AGENT_VENDOR=openlux\n",
        encoding="utf-8")
    monkeypatch.setattr("porry_agent.runtime.build_provider",
                        lambda settings, tools: MockProvider())
    assert main(["你好"]) == 0
    out = capsys.readouterr()
    assert "模型：qwen3.8-flash" in out.out
    assert "默认厂商：openlux" in out.out
    assert "[警告]" not in out.err


def test_env_file_explicit_mock_no_warning(tmp_path, capsys):
    (tmp_path / ".env").write_text("PORRY_AGENT_MODEL=mock\n", encoding="utf-8")
    assert main(["你好"]) == 0
    out = capsys.readouterr()
    assert "模型：mock" in out.out
    assert "[警告]" not in out.err


def test_prefix_selection_startup_line(monkeypatch, capsys):
    monkeypatch.setattr("porry_agent.runtime.build_provider",
                        lambda settings, tools: MockProvider())
    assert main(["--model", "dashscope:qwen3.8-flash", "你好"]) == 0
    out = capsys.readouterr()
    assert "模型：dashscope:qwen3.8-flash" in out.out


def test_unknown_vendor_fails_with_context(capsys):
    assert main(["--model", "nope:m", "你好"]) == 1
    err = capsys.readouterr().err
    assert "启动失败" in err
    assert "未知厂商" in err
    assert "默认厂商：未设置" in err
    assert "工作目录：" in err


def test_bare_name_without_vendor_fails(capsys):
    assert main(["--model", "qwen3.8-flash", "你好"]) == 1
    assert "PORRY_AGENT_VENDOR" in capsys.readouterr().err


def test_empty_cli_model_rejected(capsys):
    assert main(["--model", "", "你好"]) == 1
    assert "启动失败" in capsys.readouterr().err


def test_no_task_points_to_tui(monkeypatch, capsys):
    def fail_input(_prompt=""):
        raise AssertionError("无任务参数不应读取 stdin")
    monkeypatch.setattr("builtins.input", fail_input)
    assert main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "请提供任务描述；交互模式请运行 porryagent。" in captured.err


def test_task_arg_one_shot_does_not_read_stdin(monkeypatch, capsys):
    def fail_input(_prompt=""):
        raise AssertionError("一次性模式不应读 stdin")
    monkeypatch.setattr("builtins.input", fail_input)
    assert main(["你好"]) == 0
    assert "mock: 你好" in capsys.readouterr().out


def test_one_shot_closes_provider(monkeypatch):
    closed = []

    class ClosingMock(MockProvider):
        def close(self):
            closed.append(True)

    monkeypatch.setattr("porry_agent.runtime.build_provider",
                        lambda settings, tools: ClosingMock())
    assert main(["你好"]) == 0
    assert closed == [True]


def test_startup_creates_no_state_directory(tmp_path, capsys):
    assert main(["--model", "mock", "你好"]) == 0

    out = capsys.readouterr()
    assert "[恢复]" not in out.out
    assert "[警告]" not in out.err
    assert not (tmp_path / ".porry_agent").exists()


def test_cli_bash_approval_shows_command_and_purpose(monkeypatch, capsys):
    provider = _ScriptedProvider(
        "Bash", '{"command": "echo hi", "description": "打印问候"}'
    )
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, tools: provider
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": "4")

    assert main(["跑一条命令"]) == 0

    err = capsys.readouterr().err
    assert "Tool: Bash" in err
    assert "打印问候" in err
    assert "Command: echo hi" in err
    assert "Allow this command to run?" in err
    assert "argv=" not in err


def test_cli_bash_approval_lists_four_options(monkeypatch, capsys):
    approve = make_cli_approval("/workspace/project")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "4")

    approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/workspace/project")
    )

    err = capsys.readouterr().err
    assert "  1. Allow once" in err
    assert "  2. Always allow this exact command for future sessions [user]" in err
    assert "  3. Reject and type something" in err
    assert "  4. No" in err


def test_cli_write_approval_shows_target_summary_and_diff(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    provider = _ScriptedProvider(
        "write_file", '{"path": "note.txt", "content": "hi"}'
    )
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, tools: provider
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": "3")

    assert main(["写一个文件"]) == 0

    err = capsys.readouterr().err
    assert "Tool: write_file" in err
    assert "File: note.txt" in err
    assert "Summary:" in err
    assert "Diff:" in err
    assert "Allow this file change?" in err
    assert "  3. No" in err
    assert "Always allow" not in err
    assert not (tmp_path / "note.txt").exists()


def test_cli_approval_hides_cwd_at_workspace_root(monkeypatch, capsys):
    approve = make_cli_approval("/workspace/project")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")

    decision = approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/workspace/project")
    )

    err = capsys.readouterr().err
    assert decision == ApprovalDecision(approved=True)
    assert "Tool: Bash" in err
    assert "Cwd" not in err


def test_cli_approval_shows_relative_cwd(monkeypatch, capsys):
    approve = make_cli_approval("/workspace/project")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")

    approve(
        BashApprovalRequest(
            tool_name="Bash", command="ls", cwd="/workspace/project/sub/dir"
        )
    )

    assert "Cwd: sub/dir" in capsys.readouterr().err


def test_cli_approval_flags_cwd_outside_workspace(monkeypatch, capsys):
    approve = make_cli_approval("/workspace/project")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")

    approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/elsewhere")
    )

    assert "Cwd: ⚠ /elsewhere (outside workspace)" in capsys.readouterr().err


def test_cli_always_option_persists_and_skips_next_prompt(monkeypatch, tmp_path, capsys):
    path = tmp_path / "approvals.json"
    store = ApprovalStore(path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider",
        lambda settings, tools: _ScriptedProvider(
            "Bash", '{"command": "printf ok"}'
        ),
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": "2")

    assert main(["跑一条命令"], approval_store=store) == 0

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["command"] for entry in payload["approvals"]] == ["printf ok"]

    def fail_input(_prompt=""):
        raise AssertionError("命中长期授权不应读取 stdin")

    monkeypatch.setattr("builtins.input", fail_input)
    capsys.readouterr()

    assert main(["再跑一次"], approval_store=store) == 0
    assert "[提示] 已按长期授权放行：printf ok" in capsys.readouterr().err


def test_cli_feedback_option_returns_reason(monkeypatch, capsys):
    answers = iter(["3", "please use ls instead"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    approve = make_cli_approval("/workspace/project")

    decision = approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/workspace/project")
    )

    assert decision == ApprovalDecision(
        approved=False, feedback="please use ls instead"
    )


def test_cli_feedback_empty_reason_denies_without_feedback(monkeypatch):
    answers = iter(["3", "   "])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    approve = make_cli_approval("/workspace/project")

    decision = approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/workspace/project")
    )

    assert decision == ApprovalDecision(approved=False)


def test_cli_feedback_eof_denies_without_reason(monkeypatch):
    answers = iter(["3", EOFError])

    def answer(_prompt=""):
        value = next(answers)
        if value is EOFError:
            raise EOFError
        return value

    monkeypatch.setattr("builtins.input", answer)
    approve = make_cli_approval("/workspace/project")

    decision = approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/workspace/project")
    )

    assert decision == ApprovalDecision(approved=False)


def test_cli_unknown_option_denies_with_notice(monkeypatch, capsys):
    approve = make_cli_approval("/workspace/project")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")

    decision = approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/workspace/project")
    )

    err = capsys.readouterr().err
    assert decision == ApprovalDecision(approved=False)
    assert "无法识别的选项：y" in err


def test_cli_write_approval_rejects_fourth_option(monkeypatch, capsys):
    approve = make_cli_approval("/workspace/project")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "4")

    decision = approve(
        WriteApprovalRequest(
            tool_name="write_file", cwd="/workspace/project", target="a.txt"
        )
    )

    err = capsys.readouterr().err
    assert decision == ApprovalDecision(approved=False)
    assert "无法识别的选项：4" in err


def test_cli_approval_denies_on_eof(monkeypatch):
    def boom(_prompt=""):
        raise EOFError

    approve = make_cli_approval("/workspace/project")
    monkeypatch.setattr("builtins.input", boom)

    decision = approve(
        BashApprovalRequest(tool_name="Bash", command="ls", cwd="/workspace/project")
    )

    assert decision == ApprovalDecision(approved=False)


def test_cli_stored_approval_skips_prompt_and_notices(monkeypatch, tmp_path, capsys):
    provider = _ScriptedProvider("Bash", '{"command": "echo hi"}')
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, tools: provider
    )
    store = ApprovalStore(tmp_path / "approvals.json")
    store.remember(
        BashApprovalRequest(tool_name="Bash", command="echo hi", cwd=str(Path.cwd()))
    )

    def fail_input(_prompt=""):
        raise AssertionError("命中长期授权不应读取 stdin")

    monkeypatch.setattr("builtins.input", fail_input)

    assert main(["跑一条命令"], approval_store=store) == 0

    err = capsys.readouterr().err
    assert "[提示] 已按长期授权放行：echo hi" in err
    assert "Command:" not in err


def test_cli_stored_approval_requires_same_cwd(monkeypatch, tmp_path, capsys):
    provider = _ScriptedProvider("Bash", '{"command": "echo hi"}')
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, tools: provider
    )
    store = ApprovalStore(tmp_path / "approvals.json")
    store.remember(
        BashApprovalRequest(
            tool_name="Bash", command="echo hi", cwd=str(tmp_path / "elsewhere")
        )
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": "4")

    assert main(["跑一条命令"], approval_store=store) == 0

    err = capsys.readouterr().err
    assert "Command: echo hi" in err
    assert "已按长期授权放行" not in err


def test_cli_default_store_is_isolated_from_home(monkeypatch, tmp_path, capsys):
    """未显式传入 store 时走默认构造，但被测试夹具指向临时目录。"""
    provider = _ScriptedProvider("Bash", '{"command": "echo hi"}')
    monkeypatch.setattr(
        "porry_agent.runtime.build_provider", lambda settings, tools: provider
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")

    assert main(["跑一条命令"]) == 0

    assert "Command: echo hi" in capsys.readouterr().err
    assert not (tmp_path / "approvals.json").exists()
