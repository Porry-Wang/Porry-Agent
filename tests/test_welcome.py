import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from rich.cells import cell_len
from rich.console import Console

from porry_agent import __version__
from porryagent_app import welcome as welcome_module
from porryagent_app.welcome import (
    RELEASE_NOTES,
    SLOGAN,
    WelcomeInfo,
    build_welcome_info,
    package_version,
    render_welcome,
)


def _lines(info: WelcomeInfo, *, width: int, height: int) -> list[str]:
    console = Console(
        width=width,
        record=True,
        color_system=None,
        force_terminal=False,
    )
    console.print(render_welcome(info, width=width, height=height))
    return console.export_text().splitlines()


def _assert_fits(lines: list[str], width: int) -> None:
    assert lines
    assert max(cell_len(line) for line in lines) <= width


def test_package_version_matches_pyproject_and_module_version():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))

    assert package_version() == __version__
    assert project["project"]["version"] == __version__


def test_package_version_falls_back_when_metadata_is_missing(monkeypatch):
    def missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(welcome_module.metadata, "version", missing)

    assert package_version() == __version__


def test_build_welcome_info_uses_current_version_notes_and_offline_badge():
    info = build_welcome_info(is_mock=True)

    assert info.version == package_version()
    assert info.slogan == SLOGAN
    assert info.highlights == RELEASE_NOTES.get(info.version, ())
    assert info.offline_badge == "离线模式"


def test_intro_is_gone_from_info_and_every_layout():
    info = build_welcome_info(is_mock=False)

    assert not hasattr(info, "intro")
    assert not hasattr(welcome_module, "INTRO")

    for width, height in ((120, 30), (80, 30), (50, 24)):
        output = "\n".join(_lines(info, width=width, height=height))
        assert "终端里的 Coding Agent" not in output


def test_build_welcome_info_does_not_borrow_other_version_notes(monkeypatch):
    monkeypatch.setattr(welcome_module, "package_version", lambda: "9.9.9")

    info = build_welcome_info(is_mock=False)

    assert info.highlights == ()
    assert info.offline_badge == ""


def test_wide_layout_renders_logo_title_slogan_and_update_panel():
    info = build_welcome_info(is_mock=True)

    lines = _lines(info, width=120, height=30)
    output = "\n".join(lines)

    assert "████" in output
    assert f"PorryAgent v{info.version}" in output
    assert "离线模式" in output
    assert SLOGAN in output
    assert f"本版更新（v{info.version}）" in output
    for item in info.highlights:
        assert item in output
    _assert_fits(lines, 120)


def test_stacked_layout_drops_logo_and_keeps_slogan():
    info = build_welcome_info(is_mock=False)

    lines = _lines(info, width=80, height=30)
    output = "\n".join(lines)

    assert "████" not in output
    assert f"PorryAgent v{info.version}" in output
    assert SLOGAN in output
    assert "本版更新" in output
    _assert_fits(lines, 80)


def test_short_terminal_uses_stacked_layout_and_only_two_highlights():
    info = build_welcome_info(is_mock=False)

    lines = _lines(info, width=120, height=12)
    output = "\n".join(lines)

    assert "████" not in output
    assert info.highlights[0] in output
    assert info.highlights[1] in output
    assert info.highlights[2] not in output
    _assert_fits(lines, 120)


def test_tiny_layout_is_single_line_title_plus_one_highlight():
    info = build_welcome_info(is_mock=False)

    lines = _lines(info, width=50, height=24)

    assert len(lines) == 2
    assert f"PorryAgent v{info.version}" in lines[0]
    assert SLOGAN in lines[0]
    assert info.highlights[0] in lines[1]
    assert "本版更新" not in "\n".join(lines)
    _assert_fits(lines, 50)


def test_wide_layout_limits_highlights_to_three_and_truncates_long_items():
    info = WelcomeInfo(
        version="9.9.9",
        slogan=SLOGAN,
        highlights=(
            "第一条非常非常非常非常非常非常非常非常非常长的更新内容",
            "第二条",
            "第三条",
            "第四条不应出现",
        ),
    )

    lines = _lines(info, width=88, height=24)
    output = "\n".join(lines)

    assert "第一条" in output
    assert "第二条" in output
    assert "第三条" in output
    assert "第四条不应出现" not in output
    assert "…" in output
    _assert_fits(lines, 88)


def test_missing_highlights_hide_the_update_panel():
    info = WelcomeInfo(version="9.9.9", slogan=SLOGAN)

    lines = _lines(info, width=120, height=30)
    output = "\n".join(lines)

    assert "本版更新" not in output
    assert f"PorryAgent v{info.version}" in output
    assert SLOGAN in output
    _assert_fits(lines, 120)


@pytest.mark.parametrize(
    "width,height",
    [(50, 24), (55, 24), (56, 24), (80, 24), (87, 30), (88, 20), (120, 19), (120, 20)],
)
def test_welcome_never_exceeds_available_width(width, height):
    info = build_welcome_info(is_mock=False)

    lines = _lines(info, width=width, height=height)

    assert f"PorryAgent v{info.version}" in "\n".join(lines)
    _assert_fits(lines, width)
