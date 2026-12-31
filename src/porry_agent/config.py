"""配置加载与校验。

来源层（本模块）：发现 .env 里出现了哪些 key、来自哪一行、哪些不认识，
并按 命令行参数 > 环境变量 > .env > 字段默认值 合并。
解析层（pydantic）：把已知 key 的取值转成类型化 Settings。
"""

from __future__ import annotations

import os
from difflib import get_close_matches
from io import StringIO
from pathlib import Path
from typing import Literal, NamedTuple

from dotenv.parser import Binding, parse_stream
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PREFIX = "PORRY_AGENT_"


class ConfigError(Exception):
    """面向用户的配置错误。"""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file_encoding="utf-8",
        extra="forbid",
    )

    # 模型接入：模型名可带「厂商:」前缀；不带前缀时用默认厂商
    model: str = "mock"
    vendor: str | None = None

    # 运行上限
    max_turns: int = Field(default=50, gt=0)

    # 命令执行权限：confirm 逐次确认；allow 供明确的自动化场景使用
    bash_approval: Literal["confirm", "allow"] = "confirm"

    # 文件写操作权限：confirm 逐次确认；allow 供明确的自动化场景使用
    write_approval: Literal["confirm", "allow"] = "confirm"

    # 路径
    workspace_root: Path | None = None

    # 日志
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def resolved_workspace_root(self) -> Path:
        return (self.workspace_root or Path.cwd()).expanduser().resolve()


class _Entry(NamedTuple):
    """一个配置项的取值与来源；来源只用于报错归因。"""

    value: object
    origin: str


def _find_env_file() -> Path | None:
    for directory in [Path.cwd(), *Path.cwd().parents]:
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def _is_ours(key: str) -> bool:
    """只认带本项目前缀的 key；.env 常被多个工具共用，别人的 key 不归我们管。"""
    return key.upper().startswith(ENV_PREFIX)


def _field_name(key: str) -> str:
    return key[len(ENV_PREFIX) :].lower()


def _supported_env_names() -> str:
    return "、".join(f"{ENV_PREFIX}{name.upper()}" for name in Settings.model_fields)


def _spelling_hint(key: str) -> str:
    matches = get_close_matches(
        _field_name(key), list(Settings.model_fields), n=1, cutoff=0.6
    )
    if not matches:
        return ""
    return f"，是不是想写 {ENV_PREFIX}{matches[0].upper()}？"


def _binding_line(binding: Binding) -> int:
    """key 实际所在行；original.line 是整段原文的起始行，key 前可能还有空行。"""
    text = binding.original.string
    index = text.find(binding.key)
    head = text[:index] if index >= 0 else ""
    return binding.original.line + head.count("\n")


def _read_env_file(path: Path) -> tuple[dict[str, _Entry], list[tuple[str, int]]]:
    """读 .env 原始键值；返回已知字段的取值与来源，以及不认识的带前缀 key。"""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"无法读取配置文件 {path}：{exc.strerror or exc}") from None

    known: dict[str, _Entry] = {}
    unknown: list[tuple[str, int]] = []
    for binding in parse_stream(StringIO(text)):
        key, value = binding.key, binding.value
        if key is None or value is None or not _is_ours(key):
            continue
        line = _binding_line(binding)
        field = _field_name(key)
        if field not in Settings.model_fields:
            unknown.append((key, line))
            continue
        known[field] = _Entry(value, f"{path} 第 {line} 行的 {key}")
    return known, unknown


def _read_environ() -> dict[str, _Entry]:
    """读已声明的环境变量；同名大小写变体并存时以全大写为准。"""
    entries: dict[str, _Entry] = {}
    for name, value in os.environ.items():
        if not _is_ours(name):
            continue
        field = _field_name(name)
        if field not in Settings.model_fields:
            continue
        if field in entries and name != f"{ENV_PREFIX}{field.upper()}":
            continue
        entries[field] = _Entry(value, f"环境变量 {name}")
    return entries


def load_settings(**overrides: object) -> Settings:
    """加载配置（.env 自 cwd 向上查找），失败抛 ConfigError。

    优先级：命令行参数 > 环境变量 > .env > 字段默认值。
    """
    unknown_params = [name for name in overrides if name not in Settings.model_fields]
    if unknown_params:
        supported = "、".join(Settings.model_fields)
        raise ConfigError(
            "配置有误：\n"
            + "\n".join(
                f"未知参数 {name}，支持项：{supported}" for name in unknown_params
            )
        )

    dotenv_layer: dict[str, _Entry] = {}
    env_file = _find_env_file()
    if env_file is not None:
        dotenv_layer, unknown_keys = _read_env_file(env_file)
        if unknown_keys:
            details = "\n".join(
                f"{env_file} 含未知配置项 {key}（第 {line} 行）{_spelling_hint(key)}"
                for key, line in unknown_keys
            )
            raise ConfigError(
                f"配置有误：\n{details}\n"
                f"支持项：{_supported_env_names()}\n"
                "请删除或改名后重试。"
            )

    entries = {**dotenv_layer, **_read_environ()}
    entries.update(
        {name: _Entry(value, f"命令行参数 {name}") for name, value in overrides.items()}
    )
    try:
        return Settings(  # type: ignore[arg-type]
            _env_file=None, **{name: entry.value for name, entry in entries.items()}
        )
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            field = "_".join(str(p) for p in err["loc"])
            origin = entries[field].origin if field in entries else field
            lines.append(f"{origin} 取值不合法：{err['msg']}")
        raise ConfigError("配置有误：\n" + "\n".join(lines)) from None
