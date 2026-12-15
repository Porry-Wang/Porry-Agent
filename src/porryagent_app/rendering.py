"""安全文本渲染：受限 Markdown 解析与 diff 样式。"""

from __future__ import annotations

import re
from collections.abc import Iterator

from markdown_it import MarkdownIt
from rich.text import Text

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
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


def number_diff_lines(diff: str) -> str:
    """给 unified diff 正文加「旧行号 新行号」两列，便于定位改动在文件中的位置。

    行号从 hunk 头推算：上下文行两侧都推进，删除行只推进旧侧，新增行只推进新侧。
    没有 hunk 头的文本（如 apply_patch 的原始补丁）不含行号信息，原样返回。
    """
    lines = diff.split("\n")
    if not any(_HUNK_RE.match(line) for line in lines):
        return diff

    rows: list[tuple[int | None, int | None, str]] = []
    old = new = 0
    in_hunk = False
    for line in lines:
        hunk = _HUNK_RE.match(line)
        if hunk is not None:
            old, new = int(hunk[1]), int(hunk[2])
            in_hunk = True
            rows.append((None, None, line))
        elif line.startswith(("--- ", "+++ ", "\\")) or _DIFF_HEADER_RE.match(line):
            in_hunk = False
            rows.append((None, None, line))
        elif not in_hunk or line[:1] not in {" ", "+", "-"}:
            in_hunk = False
            rows.append((None, None, line))
        elif line.startswith("+"):
            rows.append((None, new, line))
            new += 1
        elif line.startswith("-"):
            rows.append((old, None, line))
            old += 1
        else:
            rows.append((old, new, line))
            old += 1
            new += 1

    width = max(
        (
            len(str(number))
            for old_number, new_number, _ in rows
            for number in (old_number, new_number)
            if number is not None
        ),
        default=1,
    )
    rendered: list[str] = []
    for old_number, new_number, line in rows:
        if old_number is None and new_number is None:
            rendered.append(line)
            continue
        left = "" if old_number is None else str(old_number)
        right = "" if new_number is None else str(new_number)
        rendered.append(f"{left:>{width}} {right:>{width}} {line}")
    return "\n".join(rendered)
