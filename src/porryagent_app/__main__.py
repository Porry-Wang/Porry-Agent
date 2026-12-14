"""终端界面入口：解析参数、加载配置、组装并启动界面。"""

from __future__ import annotations

import argparse
import sys

from porry_agent.config import ConfigError, Settings, load_settings
from porry_agent.logging_setup import default_log_path, setup_logging
from porry_agent.openai_provider import ProviderError


def main(argv: list[str] | None = None) -> int:
    # 延迟导入：让测试能在 main 调用前替换 porryagent_app.tui.run_tui。
    from porryagent_app.tui import run_tui

    parser = argparse.ArgumentParser(
        prog="porryagent", description="PorryAgent 终端界面"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="模型选择：「厂商:模型名」或裸模型名（用默认厂商）",
    )
    args = parser.parse_args(argv)

    settings: Settings | None = None
    try:
        overrides = {"model": args.model} if args.model is not None else {}
        settings = load_settings(**overrides)
        setup_logging(settings.log_level, stream=None, log_path=default_log_path())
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
