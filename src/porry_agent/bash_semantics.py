"""Bash 命令退出码语义：把常见命令的非零退出码映射为错误或提示。"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass

_OPERATOR_CHARS = ";&|()\n"
_FALLBACK_SPLIT = re.compile(r"\s*(?:&&|\|\||[;|&\n])\s*")


@dataclass(frozen=True)
class CommandInterpretation:
    """命令退出码的解释结果；message 用于补充模型可见说明。"""

    is_error: bool
    message: str | None = None


CommandSemantic = Callable[[int, str, str], CommandInterpretation]


def _default_semantic(
    exit_code: int, _stdout: str, _stderr: str
) -> CommandInterpretation:
    if exit_code == 0:
        return CommandInterpretation(False)
    return CommandInterpretation(
        True, f"Command failed with exit code {exit_code}"
    )


def _grep_like_semantic(
    exit_code: int, _stdout: str, _stderr: str
) -> CommandInterpretation:
    message = "No matches found" if exit_code == 1 else None
    return CommandInterpretation(exit_code >= 2, message)


def _find_semantic(
    exit_code: int, _stdout: str, _stderr: str
) -> CommandInterpretation:
    message = "Some directories were inaccessible" if exit_code == 1 else None
    return CommandInterpretation(exit_code >= 2, message)


def _diff_semantic(
    exit_code: int, _stdout: str, _stderr: str
) -> CommandInterpretation:
    message = "Files differ" if exit_code == 1 else None
    return CommandInterpretation(exit_code >= 2, message)


def _condition_semantic(
    exit_code: int, _stdout: str, _stderr: str
) -> CommandInterpretation:
    message = "Condition is false" if exit_code == 1 else None
    return CommandInterpretation(exit_code >= 2, message)


COMMAND_SEMANTICS: dict[str, CommandSemantic] = {
    "grep": _grep_like_semantic,
    "rg": _grep_like_semantic,
    "find": _find_semantic,
    "diff": _diff_semantic,
    "test": _condition_semantic,
    "[": _condition_semantic,
}


def _is_operator(token: str) -> bool:
    return bool(token) and all(char in _OPERATOR_CHARS for char in token)


def _split_segments(command: str) -> list[list[str]]:
    lexer = shlex.shlex(
        command, posix=True, punctuation_chars=_OPERATOR_CHARS
    )
    lexer.whitespace_split = True
    lexer.whitespace = " \t\r"
    lexer.commenters = ""
    try:
        tokens = list(lexer)
    except ValueError:
        return [
            part.split()
            for part in _FALLBACK_SPLIT.split(command)
            if part.strip()
        ]
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if _is_operator(token):
            if current:
                segments.append(current)
                current = []
            continue
        current.append(token)
    if current:
        segments.append(current)
    return segments


def _extract_base_command(command: str) -> str:
    segments = _split_segments(command)
    last_command = " ".join(segments[-1]) if segments else command
    if not last_command.strip():
        last_command = command
    words = last_command.split()
    return words[0] if words else ""


def interpret_command_result(
    command: str,
    exit_code: int,
    stdout: str = "",
    stderr: str = "",
) -> CommandInterpretation:
    """按最后一段子命令的语义解释退出码，与 CC commandSemantics 对齐。"""
    semantic = COMMAND_SEMANTICS.get(
        _extract_base_command(command), _default_semantic
    )
    return semantic(exit_code, stdout, stderr)
