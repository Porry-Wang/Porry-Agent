"""安全文本样式：只添加 Rich 样式，不解析或改变原始字符。"""

from __future__ import annotations

import re
from collections.abc import Iterator

from rich.text import Text

_HEADING_RE = re.compile(r"^ {0,3}#{1,6}(?:\s|$)")
_LIST_RE = re.compile(r"^[ \t]*(?:[-+*]|\d+[.)])(?:\s+|$)")
_QUOTE_RE = re.compile(r"^ {0,3}>")
_RULE_RE = re.compile(r"^ {0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$")
_FENCE_RE = re.compile(r"^ {0,3}(?P<fence>`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"(?<!\\)`[^`\n]+`(?!`)")
_BOLD_RE = re.compile(r"(?<!\\)\*\*[^\n]+?\*\*")
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_DIFF_HEADER_RE = re.compile(
    r"^(?:diff --git |index |old mode |new mode |new file mode |deleted file mode "
    r"|similarity index |rename from |rename to )"
)


def _iter_lines(text: Text, start: int) -> Iterator[tuple[int, str]]:
    """按原始行遍历，同时返回每行的绝对偏移。"""
    offset = start
    for line in text.plain[start:].splitlines(keepends=True):
        yield offset, line
        offset += len(line)


def _line_content(line: str) -> str:
    return line.rstrip("\r\n")


def _style_inline(text: Text, start: int, end: int) -> None:
    """给单行内的行内代码与加粗标记添加样式。"""
    for match in _INLINE_CODE_RE.finditer(text.plain[start:end]):
        text.stylize("bold black on grey70", start + match.start(), start + match.end())
    for match in _BOLD_RE.finditer(text.plain[start:end]):
        text.stylize("bold bright_white", start + match.start(), start + match.end())


def style_markdown(text: Text, *, start: int = 0) -> None:
    """为纯文本追加有限 Markdown 样式，正文保持原样。"""
    fence_char: str | None = None
    fence_length = 0
    for offset, line in _iter_lines(text, start):
        content = _line_content(line)
        end = offset + len(line)
        if fence_char is not None:
            text.stylize("dim grey93 on grey15", offset, end)
            stripped = content.strip()
            if (
                stripped
                and set(stripped) == {fence_char}
                and len(stripped) >= fence_length
            ):
                text.stylize("bold bright_black", offset, end)
                fence_char = None
                fence_length = 0
            continue

        fence = _FENCE_RE.match(content)
        if fence is not None:
            marker = fence.group("fence")
            fence_char = marker[0]
            fence_length = len(marker)
            text.stylize("bold bright_black", offset, end)
            continue

        heading = _HEADING_RE.match(content)
        if heading is not None or _RULE_RE.match(content):
            text.stylize(
                "bold cyan" if heading is not None else "dim bright_black", offset, end
            )
        elif _QUOTE_RE.match(content):
            text.stylize("dim yellow", offset, end)
        else:
            marker = _LIST_RE.match(content)
            if marker is not None:
                marker_text = marker.group(0).rstrip()
                text.stylize("bold bright_blue", offset, offset + len(marker_text))
        _style_inline(text, offset, offset + len(content))


def style_diff(text: Text, *, start: int = 0) -> None:
    """仅在存在 diff hunk 时高亮新增、删除与块头，避免误染普通输出。"""
    lines = list(_iter_lines(text, start))
    if not any(_HUNK_RE.match(_line_content(line)) for _, line in lines):
        return

    for offset, line in lines:
        content = _line_content(line)
        end = offset + len(line)
        if _HUNK_RE.match(content):
            text.stylize("bold cyan", offset, end)
        elif _DIFF_HEADER_RE.match(content) or content.startswith("\\ No newline"):
            text.stylize("dim", offset, end)
        elif content.startswith(("+++ ", "--- ")):
            text.stylize("bold", offset, end)
        elif content.startswith("+"):
            text.stylize("bold green", offset, end)
        elif content.startswith("-"):
            text.stylize("bold red", offset, end)
