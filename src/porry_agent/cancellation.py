"""协作式停止信号类型。"""

from __future__ import annotations

from collections.abc import Callable

StopSignal = Callable[[], bool]
