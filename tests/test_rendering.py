from rich.console import Console
from rich.text import Text

from porryagent_app.rendering import style_diff, style_markdown


def _style_at(text: Text, offset: int):
    return text.get_style_at_offset(Console(), offset)


def test_markdown_styles_preserve_original_text():
    source = (
        "# 标题\n- 列表项\n> 引用\n`code` 和 **重点**\n```python\nprint('ok')\n```\n"
    )
    text = Text(source)

    style_markdown(text)

    assert text.plain == source
    assert _style_at(text, 0).bold is True
    assert _style_at(text, source.index("- 列表")).bold is True
    assert _style_at(text, source.index("> 引用")).dim is True
    assert _style_at(text, source.index("`code`")).bold is True
    assert _style_at(text, source.index("**重点**")).bold is True
    assert _style_at(text, source.index("```python")).bold is True
    assert _style_at(text, source.index("print")).dim is True
    assert _style_at(text, source.rindex("```")).bold is True


def test_markdown_visible_styles_include_colors_and_backgrounds():
    source = "# 标题\n- 列表项\n> 引用\n`代码` 和 **重点**\n---\n```text\n代码块\n```\n"
    text = Text(source)

    style_markdown(text)

    heading = _style_at(text, source.index("# 标题"))
    assert heading.bold is True
    assert heading.color.name == "cyan"
    assert _style_at(text, source.index("- 列表")).color.name == "bright_blue"
    assert _style_at(text, source.index("> 引用")).color.name == "yellow"
    inline_code = _style_at(text, source.index("`代码`"))
    assert inline_code.bold is True
    assert inline_code.color.name == "black"
    assert inline_code.bgcolor.name == "grey70"
    assert _style_at(text, source.index("**重点**")).color.name == "bright_white"
    assert _style_at(text, source.index("---")).color.name == "bright_black"
    assert _style_at(text, source.index("```text")).color.name == "bright_black"
    code_block = _style_at(text, source.index("代码块"))
    assert code_block.color.name == "grey93"
    assert code_block.bgcolor.name == "grey15"
    assert text.plain == source


def test_markdown_keeps_markup_links_and_html_literal():
    source = "[bold]原文[/bold] [链接](https://example.com) <tag>\n"
    text = Text(source)

    style_markdown(text)

    assert text.plain == source
    assert text.spans == []


def test_unclosed_code_fence_is_styled_safely_to_end():
    source = "开头\n```text\n第一行\n第二行"
    text = Text(source)

    style_markdown(text)

    assert text.plain == source
    assert _style_at(text, source.index("```text")).bold is True
    assert _style_at(text, source.index("第一行")).dim is True
    assert _style_at(text, source.index("第二行")).dim is True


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
