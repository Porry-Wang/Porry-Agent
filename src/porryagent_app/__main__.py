"""终端界面入口：解析参数、加载配置、组装并启动界面。"""

from __future__ import annotations

import argparse
import sys

from porry_agent.config import ConfigError, Settings, load_settings
from porry_agent.openai_provider import ProviderError
from porry_agent.logging_setup import setup_logging

UI_DEPENDENCY_HINT = "终端界面依赖缺失（textual），请先执行 uv sync 或重新安装本项目。"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="porryagent", description="PorryAgent 终端界面"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="模型选择：「厂商:模型名」或裸模型名（用默认厂商）",
    )
    args = parser.parse_args(argv)

    try:
        from porryagent_app.tui import run_tui
    except ImportError as exc:
        print(f"启动失败：{UI_DEPENDENCY_HINT}（{exc}）", file=sys.stderr)
        return 1

    settings: Settings | None = None
    try:
        overrides = {"model": args.model} if args.model is not None else {}
        settings = load_settings(**overrides)
        setup_logging(settings.log_level, stream=None)
        return run_tui(settings)
    except (ConfigError, ProviderError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        if settings is not None:
            print(
                f"默认厂商：{settings.vendor or '未设置'}｜"
                f"工作目录：{settings.resolved_workspace_root}",
                file=sys.stderr,
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
