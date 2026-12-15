"""跨平台系统剪贴板写入：本地非 SSH 会话优先写系统剪贴板。"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys

logger = logging.getLogger(__name__)


def _is_ssh_session() -> bool:
    return any(
        os.environ.get(name) for name in ("SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT")
    )


def _clipboard_commands() -> list[list[str]]:
    if sys.platform == "darwin":
        return [["pbcopy"]]
    if sys.platform == "win32":
        script = (
            "[Console]::InputEncoding=[Text.UTF8Encoding]::new();"
            "Set-Clipboard -Value ([Console]::In.ReadToEnd())"
        )
        return [["powershell", "-NoProfile", "-NonInteractive", "-Command", script]]
    return [
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
    ]


def copy_to_system_clipboard(text: str) -> bool:
    """把文本写入本机剪贴板；SSH、无后端或后端失败时返回 False。"""
    if not text or _is_ssh_session():
        return False

    for argv in _clipboard_commands():
        if shutil.which(argv[0]) is None:
            continue
        try:
            result = subprocess.run(
                argv,
                input=text,
                text=True,
                encoding="utf-8",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
                check=False,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning(
                "clipboard_backend_failed",
                extra={"backend": argv[0], "error": type(exc).__name__},
            )
            continue

        if result.returncode == 0:
            return True

        logger.warning(
            "clipboard_backend_nonzero",
            extra={"backend": argv[0], "returncode": result.returncode},
        )

    return False
