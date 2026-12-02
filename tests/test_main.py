from porry_agent import journal
from porry_agent.__main__ import main
from porry_agent.provider import MockProvider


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
    monkeypatch.setattr("porry_agent.__main__.build_provider",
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
    monkeypatch.setattr("porry_agent.__main__.build_provider",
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


def test_no_task_enters_repl(monkeypatch, capsys):
    inputs = iter(["你好", "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    assert main([]) == 0
    out = capsys.readouterr()
    assert "mock: 你好" in out.out
    assert "[done] turns=1 stop=completed" in out.out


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

    monkeypatch.setattr("porry_agent.__main__.build_provider",
                        lambda settings, tools: ClosingMock())
    assert main(["你好"]) == 0
    assert closed == [True]


def begin_update_transaction(root, state="applying", current=b"new\n"):
    """在工作区构造一个指定状态的单文件事务。"""
    path = root / "file.txt"
    path.write_bytes(b"old\n")
    transaction_id = journal.begin_transaction(
        root,
        [
            journal.JournalFile(
                "file.txt", "update", b"old\n", 0o644, b"new\n", 0o644
            )
        ],
    )
    journal.mark_state(root, transaction_id, state)
    path.write_bytes(current)
    return transaction_id


def test_startup_clean_workspace_has_no_recovery_output(tmp_path, capsys):
    assert main(["--model", "mock", "你好"]) == 0
    out = capsys.readouterr()
    assert "[恢复]" not in out.out
    assert "[警告]" not in out.err
    assert not (tmp_path / ".porry_agent").exists()


def test_startup_rolls_back_interrupted_transaction(tmp_path, capsys):
    transaction_id = begin_update_transaction(tmp_path)

    assert main(["--model", "mock", "你好"]) == 0

    out = capsys.readouterr()
    assert "[恢复] 检测到上次中断的文件写入，已回滚 1 个事务。" in out.out
    assert "[警告]" not in out.err
    assert (tmp_path / "file.txt").read_bytes() == b"old\n"
    assert not (
        tmp_path / journal.TRANSACTION_DIRECTORY / transaction_id
    ).exists()


def test_startup_cleans_committed_transaction(tmp_path, capsys):
    begin_update_transaction(tmp_path, state="committed")

    assert main(["--model", "mock", "你好"]) == 0

    out = capsys.readouterr()
    assert "[恢复] 已清理 1 个已完成事务的日志。" in out.out
    assert (tmp_path / "file.txt").read_bytes() == b"new\n"


def test_startup_conflict_warns_but_keeps_session_available(tmp_path, capsys):
    transaction_id = begin_update_transaction(tmp_path, current=b"external\n")

    assert main(["--model", "mock", "你好"]) == 0

    out = capsys.readouterr()
    assert f"[警告] 事务 {transaction_id} 与外部修改冲突" in out.err
    assert "写入工具已暂停" in out.err
    assert "mock: 你好" in out.out
    assert (tmp_path / "file.txt").read_bytes() == b"external\n"


def test_startup_corrupt_journal_warns_but_starts(tmp_path, capsys):
    transaction_id = begin_update_transaction(tmp_path)
    manifest = (
        tmp_path
        / journal.TRANSACTION_DIRECTORY
        / transaction_id
        / "manifest.json"
    )
    manifest.write_text("{not json", encoding="utf-8")

    assert main(["--model", "mock", "你好"]) == 0

    out = capsys.readouterr()
    assert "[警告] 事务日志异常" in out.err
    assert "写入工具将被拦截" in out.err
    assert manifest.exists()


def test_startup_locked_journal_warns_but_starts(tmp_path, capsys):
    begin_update_transaction(tmp_path)

    with journal.journal_lock(tmp_path):
        assert main(["--model", "mock", "你好"]) == 0

    out = capsys.readouterr()
    assert "[警告] 事务日志异常" in out.err
    assert (tmp_path / "file.txt").read_bytes() == b"new\n"