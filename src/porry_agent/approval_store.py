"""长期授权存储：按工具、规范化命令与执行目录精确匹配已授权的 Bash 调用。

只存用户显式选择的精确命令，不存前缀或通配规则；撤销授权即手改此文件。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from porry_agent.approval import BashApprovalRequest
from porry_agent.atomic_write import AtomicWriteError, atomic_write_text
from porry_agent.redaction import contains_secret

logger = logging.getLogger(__name__)

DEFAULT_APPROVALS_PATH = Path.home() / ".porryagent" / "approvals.json"
FORMAT_VERSION = 1
FILE_MODE = 0o600

SECRET_REFUSED = "命令含疑似密钥，未写入长期授权，仅本次放行。"


def normalize_command(command: str) -> str:
    """匹配用的轻量规范化：只折叠空白，不解析 shell 语义。"""
    return " ".join(command.split())


@dataclass(frozen=True)
class ApprovalEntry:
    """一条长期授权；command 存原文，匹配时用规范化值。"""

    tool: str
    command: str
    cwd: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.tool, normalize_command(self.command), self.cwd)

    def to_json(self) -> dict[str, str]:
        return {"tool": self.tool, "command": self.command, "cwd": self.cwd}


def _parse_entries(text: str, path: Path) -> tuple[ApprovalEntry, ...]:
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.warning("长期授权文件 %s 无法解析，按无授权处理：%s", path, exc)
        return ()
    if not isinstance(document, dict) or not isinstance(
        document.get("approvals"), list
    ):
        logger.warning("长期授权文件 %s 结构不符，按无授权处理。", path)
        return ()
    entries: list[ApprovalEntry] = []
    for item in document["approvals"]:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(field), str) for field in ("tool", "command", "cwd")
        ):
            logger.warning("长期授权文件 %s 存在缺字段条目，已跳过。", path)
            continue
        entries.append(
            ApprovalEntry(tool=item["tool"], command=item["command"], cwd=item["cwd"])
        )
    return tuple(entries)


class ApprovalStore:
    """读写长期授权文件；文件缺失或损坏一律按无授权处理。"""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path if path is not None else DEFAULT_APPROVALS_PATH
        self._entries: tuple[ApprovalEntry, ...] | None = None

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> tuple[ApprovalEntry, ...]:
        if self._entries is not None:
            return self._entries
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self._entries = ()
            return self._entries
        except OSError as exc:
            logger.warning("无法读取长期授权文件 %s，按无授权处理：%s", self._path, exc)
            self._entries = ()
            return self._entries
        self._entries = _parse_entries(text, self._path)
        return self._entries

    def matches(self, request: BashApprovalRequest) -> bool:
        """请求是否命中已授权条目。"""
        key = (
            request.tool_name,
            normalize_command(request.command),
            request.cwd,
        )
        return any(entry.key == key for entry in self._load())

    def remember(self, request: BashApprovalRequest) -> str | None:
        """写入长期授权；返回 None 表示已确保授权，否则返回未持久化的原因。

        含疑似密钥的命令一律拒绝落盘：脱敏后再存会让不同命令互相命中，
        反而扩大授权范围。
        """
        if contains_secret(request.command):
            return SECRET_REFUSED
        entries = self._load()
        key = (
            request.tool_name,
            normalize_command(request.command),
            request.cwd,
        )
        if any(entry.key == key for entry in entries):
            return None
        updated = entries + (
            ApprovalEntry(
                tool=request.tool_name, command=request.command, cwd=request.cwd
            ),
        )
        document = {
            "version": FORMAT_VERSION,
            "approvals": [entry.to_json() for entry in updated],
        }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                self._path,
                json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                mode=FILE_MODE,
            )
        except (AtomicWriteError, OSError) as exc:
            logger.warning("长期授权写入 %s 失败：%s", self._path, exc)
            return f"长期授权写入 {self._path} 失败，本次仍放行：{exc}"
        self._entries = updated
        return None
