"""展示与落盘前的敏感文本遮盖：密钥、令牌、Authorization 头与敏感环境变量。"""

from __future__ import annotations

import re

REDACTED = "[已脱敏]"

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?"
    r"(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
    re.DOTALL,
)
_AUTHORIZATION_RE = re.compile(
    r"(?i)(\bauthorization\b[\"']?\s*[:=]\s*)"
    r"(?:\"(?:bearer|basic)\s+[^\"]+\"|'(?:bearer|basic)\s+[^']+'"
    r"|(?:bearer|basic)\s+[^\s,;]+|[^\s,;]+)"
)
_SENSITIVE_NAME = (
    r"(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token"
    r"|token|secret|client[_-]?secret|password|passwd|pwd)"
)
_ENV_NAME = (
    r"(?:[A-Z][A-Z0-9_]*(?:API[_-]?KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD)"
    r"[A-Z0-9_]*)"
)
_ASSIGNMENT_RE = re.compile(
    rf"(?i)(?P<prefix>(?<![A-Za-z0-9_])[\"']?(?:{_SENSITIVE_NAME}|{_ENV_NAME})"
    r"[\"']?\s*[:=]\s*)(?P<value>\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_CLI_SECRET_RE = re.compile(
    rf"(?i)(?P<prefix>(?<!\S)--?(?:{_SENSITIVE_NAME})(?:\s+|=))"
    r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_URL_CREDENTIALS_RE = re.compile(r"(?i)(https?://)[^/\s:@]+:[^/\s@]+@")
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
)
_TOKEN_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:sk-[A-Za-z0-9_-]{8,}|sk_live_[A-Za-z0-9]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16})"
    r"(?![A-Za-z0-9])"
)


def redact_text(text: str) -> str:
    """遮盖终端展示中的常见密钥、令牌、Authorization 头与敏感环境变量。"""
    if not text:
        return text
    text = _PRIVATE_KEY_RE.sub("[已脱敏私钥]", text)
    text = _AUTHORIZATION_RE.sub(lambda match: match.group(1) + REDACTED, text)
    text = _ASSIGNMENT_RE.sub(lambda match: match.group("prefix") + REDACTED, text)
    text = _CLI_SECRET_RE.sub(lambda match: match.group("prefix") + REDACTED, text)
    text = _URL_CREDENTIALS_RE.sub(lambda match: match.group(1) + REDACTED + "@", text)
    text = _JWT_RE.sub(REDACTED, text)
    return _TOKEN_PREFIX_RE.sub(REDACTED, text)


def contains_secret(text: str) -> bool:
    """文本是否含疑似密钥；与 redact_text 用同一套规则，保证判断与遮盖一致。"""
    return redact_text(text) != text
