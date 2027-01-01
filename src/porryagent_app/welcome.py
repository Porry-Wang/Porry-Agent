"""进入终端界面时的欢迎卡片：产品名、Slogan 与版本更新文案。

数据与纯渲染放在这里，``widgets.WelcomeBanner`` 只负责按终端尺寸重绘，
因此排版可以在没有 Textual 的情况下直接用 Rich Console 测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata

from rich.cells import cell_len
from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from porry_agent import __version__

SLOGAN = "把想法写成能运行的代码"

RELEASE_NOTES: dict[str, tuple[str, ...]] = {
    "0.1.0": (
        "思考与工具过程按回合折叠，失败自动展开",
        "命令与文件写操作执行前审批",
        "支持流式输出、取消与 /copy、/retry、/clear",
    ),
}

LOGO_LINES: tuple[str, ...] = (
    "██████╗  ██████╗ ██████╗ ██████╗ ██╗   ██╗",
    "██╔══██╗ ██╔═══██╗██╔══██╗██╔══██╗╚██╗ ██╔╝",
    "██████╔╝ ██║   ██║██████╔╝██████╔╝ ╚████╔╝ ",
    "██╔═══╝  ██║   ██║██╔══██╗██╔══██╗  ╚██╔╝  ",
    "██║      ╚██████╔╝██║  ██║██║  ██║   ██║   ",
    "╚═╝       ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ",
)
LOGO_WIDTH = max(cell_len(line) for line in LOGO_LINES)
LOGO_GAP = 3
WIDE_MIN_WIDTH = 88
WIDE_MIN_HEIGHT = 20
STACKED_MIN_WIDTH = 56
MAX_HIGHLIGHTS = 3
PANEL_CHROME_WIDTH = 6  # 左右边框 + 左右内边距 + 列表前缀 "- "


@dataclass(frozen=True)
class WelcomeInfo:
    """欢迎卡片要展示的全部内容。"""

    version: str
    slogan: str
    highlights: tuple[str, ...] = ()
    offline_badge: str = ""


def package_version() -> str:
    """优先读取安装包元数据；源码直跑时回退到模块内的版本号。"""
    try:
        return metadata.version("porry-agent")
    except metadata.PackageNotFoundError:
        return __version__


def build_welcome_info(*, is_mock: bool) -> WelcomeInfo:
    """按当前版本组装欢迎信息；没有对应版本的更新文案时留空，不借用旧版。"""
    version = package_version()
    return WelcomeInfo(
        version=version,
        slogan=SLOGAN,
        highlights=RELEASE_NOTES.get(version, ()),
        offline_badge="离线模式" if is_mock else "",
    )


def _truncated_text(content: str, width: int) -> Text:
    text = Text(content)
    if width > 0 and cell_len(content) > width:
        text.truncate(width, overflow="ellipsis")
    return text


def _title_text(info: WelcomeInfo) -> Text:
    text = Text(f"PorryAgent v{info.version}", style="bold")
    if info.offline_badge:
        text.append(f"  {info.offline_badge}", style="bold yellow")
    return text


def _highlights_panel(info: WelcomeInfo, *, width: int, limit: int) -> Panel:
    item_width = max(1, width - PANEL_CHROME_WIDTH)
    lines: list[Text] = []
    for item in info.highlights[:limit]:
        line = Text("- ")
        line.append(_truncated_text(item, item_width))
        lines.append(line)
    return Panel(
        Group(*lines),
        title=f"本版更新（v{info.version}）",
        title_align="left",
        border_style="bright_black",
        padding=(0, 1),
        expand=True,
    )


def _render_wide(info: WelcomeInfo, *, width: int) -> RenderableType:
    left = Group(
        Text("\n".join(LOGO_LINES), style="bold bright_blue"),
        _title_text(info),
        Text(info.slogan, style="bold cyan"),
    )
    if not info.highlights:
        return left

    panel_width = max(24, width - LOGO_WIDTH - LOGO_GAP)
    panel = _highlights_panel(info, width=panel_width, limit=MAX_HIGHLIGHTS)
    layout = Table.grid(padding=0, expand=True)
    layout.add_column(width=LOGO_WIDTH)
    layout.add_column(width=LOGO_GAP)
    layout.add_column(ratio=1)
    layout.add_row(left, Text(""), panel)
    return layout


def _render_stacked(info: WelcomeInfo, *, width: int, height: int) -> RenderableType:
    parts: list[RenderableType] = [
        _title_text(info),
        _truncated_text(info.slogan, width),
    ]
    if info.highlights:
        limit = MAX_HIGHLIGHTS if height >= WIDE_MIN_HEIGHT else 2
        parts.append(_highlights_panel(info, width=width, limit=limit))
    return Group(*parts)


def _render_tiny(info: WelcomeInfo, *, width: int) -> RenderableType:
    badge = f" · {info.offline_badge}" if info.offline_badge else ""
    headline = f"PorryAgent v{info.version} · {info.slogan}{badge}"
    parts: list[RenderableType] = [_truncated_text(headline, width)]
    if info.highlights:
        parts.append(_truncated_text(f"· {info.highlights[0]}", width))
    return Group(*parts)


def render_welcome(
    info: WelcomeInfo, *, width: int, height: int
) -> RenderableType:
    """按终端可用尺寸选择宽屏两栏、单栏或纯文本布局。"""
    width = max(1, width)
    if width >= WIDE_MIN_WIDTH and height >= WIDE_MIN_HEIGHT:
        return _render_wide(info, width=width)
    if width >= STACKED_MIN_WIDTH:
        return _render_stacked(info, width=width, height=height)
    return _render_tiny(info, width=width)
