import pytest

from porry_agent.config import ConfigError, Settings, load_settings


def _write_env(tmp_path, text: str) -> None:
    (tmp_path / ".env").write_text(text, encoding="utf-8")


def test_defaults():
    s = load_settings()
    assert s.model == "mock"
    assert s.max_turns == 50
    assert s.log_level == "INFO"
    assert s.bash_approval == "confirm"


def test_env_override(monkeypatch):
    monkeypatch.setenv("PORRY_AGENT_MAX_TURNS", "3")
    assert load_settings().max_turns == 3


def test_bash_approval_env_override(monkeypatch):
    monkeypatch.setenv("PORRY_AGENT_BASH_APPROVAL", "allow")
    assert load_settings().bash_approval == "allow"


def test_invalid_bash_approval_mentions_env_var(monkeypatch):
    monkeypatch.setenv("PORRY_AGENT_BASH_APPROVAL", "sometimes")
    with pytest.raises(ConfigError, match="PORRY_AGENT_BASH_APPROVAL"):
        load_settings()


def test_env_file_loaded(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_MODEL=deepseek-chat\n")
    assert load_settings().model == "deepseek-chat"


def test_env_file_found_from_subdirectory(tmp_path, monkeypatch):
    _write_env(tmp_path, "PORRY_AGENT_MODEL=deepseek-chat\n")
    sub = tmp_path / "src" / "pkg"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    assert load_settings().model == "deepseek-chat"


def test_invalid_value_raises():
    with pytest.raises(ConfigError, match="命令行参数 max_turns"):
        load_settings(max_turns=0)


def test_env_invalid_value_mentions_env_var(monkeypatch):
    monkeypatch.setenv("PORRY_AGENT_MAX_TURNS", "0")
    with pytest.raises(ConfigError, match="PORRY_AGENT_MAX_TURNS"):
        load_settings()


def test_unknown_init_kwarg_raises():
    with pytest.raises(ConfigError):
        load_settings(bogus=1)


def test_unknown_init_kwarg_reports_unknown_parameter():
    with pytest.raises(ConfigError) as excinfo:
        load_settings(bogus=1)

    message = str(excinfo.value)
    assert "未知参数 bogus" in message
    assert "Extra inputs are not permitted" not in message


def test_unknown_environment_variable_is_ignored(monkeypatch):
    """未知 key 只可能来自 .env；环境变量里的未知 key 不报错，报错文案才不误导来源。"""
    monkeypatch.setenv("PORRY_AGENT_BOGUS", "1")
    assert load_settings().model == "mock"


def test_settings_direct_instantiation_still_reads_environment(monkeypatch):
    """来源层接管 .env 不改变 Settings 自身读环境变量的能力。"""
    monkeypatch.setenv("PORRY_AGENT_MODEL", "from-env")
    assert Settings(_env_file=None).model == "from-env"


def test_env_file_unknown_key_raises(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_BOGUS=1\n")
    with pytest.raises(ConfigError):
        load_settings()


def test_env_file_unknown_key_names_key_once_with_action(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_BOGUS=1\n")

    with pytest.raises(ConfigError) as excinfo:
        load_settings()

    message = str(excinfo.value)
    assert ".env 含未知配置项 PORRY_AGENT_BOGUS" in message
    assert "PORRY_AGENT_PORRY_AGENT_BOGUS" not in message
    assert "请删除或改名" in message
    assert "PORRY_AGENT_MAX_TURNS" in message
    assert "取值不合法" not in message
    assert "Extra inputs are not permitted" not in message


def test_env_file_unknown_key_reports_line_number(tmp_path):
    _write_env(tmp_path, "# 注释\nPORRY_AGENT_MODEL=mock\n\nPORRY_AGENT_BOGUS=1\n")
    with pytest.raises(ConfigError, match="第 4 行"):
        load_settings()


def test_env_file_unknown_key_suggests_close_spelling(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_MODLE=deepseek-chat\n")
    with pytest.raises(ConfigError, match="是不是想写 PORRY_AGENT_MODEL"):
        load_settings()


def test_env_file_reports_every_unknown_key(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_BOGUS=1\nPORRY_AGENT_OTHER=2\n")

    with pytest.raises(ConfigError) as excinfo:
        load_settings()

    message = str(excinfo.value)
    assert "PORRY_AGENT_BOGUS（第 1 行）" in message
    assert "PORRY_AGENT_OTHER（第 2 行）" in message


def test_env_file_unknown_key_error_never_prints_value(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_API_KEY=sk-secret-value\n")

    with pytest.raises(ConfigError) as excinfo:
        load_settings()

    assert "sk-secret-value" not in str(excinfo.value)


def test_env_file_ignores_foreign_keys(tmp_path):
    """.env 常被多个工具共用，别的工具的 key 不该拦住本项目启动。"""
    _write_env(
        tmp_path,
        "OPENLUX_API_KEY=sk-abc\nFOO=1\nPORRY_AGENT_MODEL=deepseek-chat\n",
    )
    assert load_settings().model == "deepseek-chat"


def test_env_file_foreign_key_does_not_shadow_field(tmp_path):
    _write_env(tmp_path, "model=deepseek-chat\n")
    assert load_settings().model == "mock"


def test_environment_beats_env_file(tmp_path, monkeypatch):
    _write_env(tmp_path, "PORRY_AGENT_MODEL=from-dotenv\n")
    monkeypatch.setenv("PORRY_AGENT_MODEL", "from-env")
    assert load_settings().model == "from-env"


def test_overrides_beat_environment_and_env_file(tmp_path, monkeypatch):
    _write_env(tmp_path, "PORRY_AGENT_MODEL=from-dotenv\n")
    monkeypatch.setenv("PORRY_AGENT_MODEL", "from-env")
    assert load_settings(model="from-cli").model == "from-cli"


def test_env_file_beats_default(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_MAX_TURNS=7\n")
    assert load_settings().max_turns == 7


def test_environment_uppercase_wins_over_lowercase_variant(monkeypatch):
    monkeypatch.setenv("porry_agent_model", "lower")
    monkeypatch.setenv("PORRY_AGENT_MODEL", "upper")
    assert load_settings().model == "upper"


def test_env_file_supports_quotes_comments_and_export(tmp_path):
    _write_env(
        tmp_path,
        "# 注释\n"
        'export PORRY_AGENT_MODEL="deepseek chat"\n'
        "PORRY_AGENT_LOG_LEVEL='DEBUG'\n",
    )

    settings = load_settings()

    assert settings.model == "deepseek chat"
    assert settings.log_level == "DEBUG"


def test_env_file_unassigned_key_keeps_default(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_VENDOR\n")
    assert load_settings().vendor is None


def test_env_file_duplicate_key_keeps_last(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_MODEL=first\nPORRY_AGENT_MODEL=second\n")
    assert load_settings().model == "second"


def test_env_file_invalid_value_reports_file_and_line(tmp_path):
    _write_env(tmp_path, "PORRY_AGENT_MODEL=mock\nPORRY_AGENT_MAX_TURNS=0\n")

    with pytest.raises(ConfigError) as excinfo:
        load_settings()

    assert ".env 第 2 行的 PORRY_AGENT_MAX_TURNS 取值不合法" in str(excinfo.value)


def test_env_file_unreadable_raises_config_error(tmp_path, monkeypatch):
    _write_env(tmp_path, "PORRY_AGENT_MODEL=mock\n")

    def boom(self, *args, **kwargs):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr("pathlib.Path.read_text", boom)
    with pytest.raises(ConfigError, match="无法读取配置文件"):
        load_settings()
