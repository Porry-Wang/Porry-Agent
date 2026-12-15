"""安全文本渲染：受限 Markdown 解析与 diff 样式。"""

from __future__ import annotations

import re
from collections.abc import Iterator

from markdown_it import MarkdownIt
from rich.text import Text

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_DIFF_HEADER_RE = re.compile(
    r"^(?:diff --git |index |old mode |new mode |new file mode |deleted file mode "
    r"|similarity index |rename from |rename to )"
)


def make_markdown_parser() -> MarkdownIt:
    """创建只解析基础结构与表格、保留链接图片 HTML 原文的解析器。"""
    parser = MarkdownIt("commonmark", {"html": False, "linkify": False})
    parser.disable(["image", "link"])
    parser.enable("table")
    return parser


def _iter_lines(text: Text, start: int) -> Iterator[tuple[int, str]]:
    """按原始行遍历，同时返回每行的绝对偏移。"""
    offset = start
    for line in text.plain[start:].splitlines(keepends=True):
        yield offset, line
        offset += len(line)


def _line_content(line: str) -> str:
    return line.rstrip("\r\n")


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
