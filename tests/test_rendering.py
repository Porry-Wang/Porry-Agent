from rich.console import Console
from rich.text import Text

from porryagent_app.rendering import style_diff


def _style_at(text: Text, offset: int):
    return text.get_style_at_offset(Console(), offset)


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
