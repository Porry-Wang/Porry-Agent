import difflib

from rich.console import Console
from rich.text import Text

from porryagent_app.rendering import (
    make_markdown_parser,
    number_diff_lines,
    style_diff,
)


def _style_at(text: Text, offset: int):
    return text.get_style_at_offset(Console(), offset)


def test_markdown_parser_renders_core_structure():
    source = (
        "# 标题\n\n"
        "- 第一项\n"
        "- 第二项\n\n"
        "> 引用\n\n"
        "`代码` 和 **重点**\n\n"
        "```text\n"
        "代码块\n"
        "```\n"
    )

    tokens = make_markdown_parser().parse(source)

    token_types = {token.type for token in tokens}
    assert {
        "heading_open",
        "bullet_list_open",
        "blockquote_open",
        "fence",
    } <= token_types
    inline = next(
        token for token in tokens if token.type == "inline" and "代码" in token.content
    )
    inline_types = {child.type for child in inline.children or []}
    assert {"code_inline", "strong_open"} <= inline_types


def test_markdown_parser_renders_tables_and_keeps_links_images_html_literal():
    source = (
        "[链接](https://example.com) ![图片](https://example.com/a.png) <tag>\n\n"
        "| a | b |\n"
        "|---|---|\n"
        "| 1 | 2 |\n"
    )

    tokens = make_markdown_parser().parse(source)

    token_types = {token.type for token in tokens}
    assert "link_open" not in token_types
    assert "image" not in token_types
    assert "html_inline" not in token_types
    assert "table_open" in token_types
    inline_contents = [token.content for token in tokens if token.type == "inline"]
    assert any("[链接](https://example.com)" in content for content in inline_contents)
    assert any(
        "![图片](https://example.com/a.png)" in content for content in inline_contents
    )
    assert any("<tag>" in content for content in inline_contents)
    assert {"a", "b", "1", "2"} <= set(inline_contents)


def test_diff_styles_only_when_hunk_header_exists():
    source = (
        "diff --git a/a.py b/a.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-old\n"
        "+new\n"
        " context\n"
    )
    text = Text(source)

    style_diff(text)

    assert text.plain == source
    assert _style_at(text, source.index("diff --git")).dim is True
    assert _style_at(text, source.index("--- a/a.py")).bold is True
    assert _style_at(text, source.index("--- a/a.py")).color is None
    assert _style_at(text, source.index("@@ -1")).color.name == "cyan"
    assert _style_at(text, source.index("@@ -1")).bold is True
    assert _style_at(text, source.index("-old")).color.name == "red"
    assert _style_at(text, source.index("+new")).color.name == "green"


def test_diff_additions_and_deletions_use_bold_semantic_colors():
    source = "@@ -1 +1 @@\n-old\n+new\n"
    text = Text(source)

    style_diff(text)

    deleted = _style_at(text, source.index("-old"))
    added = _style_at(text, source.index("+new"))
    assert deleted.bold is True
    assert deleted.color.name == "red"
    assert added.bold is True
    assert added.color.name == "green"


def test_plain_plus_and_minus_lines_are_not_treated_as_diff():
    source = "- 普通列表\n+ 普通文本\n@@ 不是 diff hunk @@\n"
    text = Text(source)

    style_diff(text)

    assert text.plain == source
    assert text.spans == []


def test_diff_respects_start_offset():
    diff = "@@ -1 +1 @@\n-old\n+new\n"
    prefix = "参数：{}\n\n结果：\n"
    text = Text(prefix + diff)

    style_diff(text, start=len(prefix))

    assert text.plain == prefix + diff
    assert _style_at(text, 0).color is None
    assert _style_at(text, len(prefix) + len("@@ -1 +1 @@\n")).color.name == "red"
    assert (
        _style_at(text, len(prefix) + len("@@ -1 +1 @@\n-old\n")).color.name == "green"
    )


def _unified(before: list[str], after: list[str], path: str = "hello.txt") -> str:
    return "\n".join(
        difflib.unified_diff(
            before,
            after,
            fromfile="/dev/null" if not before else path,
            tofile=path,
            lineterm="",
        )
    )


def test_number_diff_lines_labels_new_file_on_new_side_only():
    diff = _unified([], ["Hello World", "second"])

    assert number_diff_lines(diff).split("\n")[-2:] == [
        "  1 +Hello World",
        "  2 +second",
    ]


def test_number_diff_lines_tracks_both_sides_of_a_replacement():
    diff = _unified(["first", "old line", "tail"], ["first", "new line", "tail"])

    assert number_diff_lines(diff).split("\n")[-4:] == [
        "1 1  first",
        "2   -old line",
        "  2 +new line",
        "3 3  tail",
    ]


def test_number_diff_lines_pads_gutter_to_widest_line_number():
    before = [f"line{index}" for index in range(1, 13)]
    after = before.copy()
    after[9] = "changed"

    numbered = number_diff_lines(_unified(before, after))

    assert "10    -line10" in numbered.split("\n")
    assert "   10 +changed" in numbered.split("\n")
    assert " 7  7  line7" in numbered.split("\n")


def test_number_diff_lines_leaves_patch_without_hunk_numbers_untouched():
    patch = "*** Begin Patch\n*** Update File: a.txt\n@@\n-old\n+new\n*** End Patch"

    assert number_diff_lines(patch) == patch


def test_number_diff_lines_keeps_truncation_notice_unnumbered():
    diff = _unified(["old"], ["new"]) + "\n[已截断] 差异预览超过 8000 字符。"

    lines = number_diff_lines(diff).split("\n")

    assert lines[-1] == "[已截断] 差异预览超过 8000 字符。"
    assert lines[-3:-1] == ["1   -old", "  1 +new"]


def test_number_diff_lines_restarts_numbering_per_file_and_skips_headers():
    diff = _unified(["a"], ["b"], "one.txt") + "\n" + _unified(["c"], ["d"], "two.txt")

    lines = number_diff_lines(diff).split("\n")

    assert "--- two.txt" in lines
    assert "+++ two.txt" in lines
    assert lines[-2:] == ["1   -c", "  1 +d"]
