"""确定性资源预算；超限时拒绝继续，避免返回伪装完整的结果。"""

from __future__ import annotations

from dataclasses import dataclass


class ResourceLimitError(ValueError):
    """本次操作超过调用方设定的资源上限。"""


@dataclass
class ResourceBudget:
    """累计消耗量，并以调用方提供的限制判断是否超限。"""

    limit: int
    resource: str
    used: int = 0

    def consume(self, amount: int) -> None:
        if amount < 0:
            raise ValueError("资源消耗量不能为负数。")
        self.used += amount
        if self.used > self.limit:
            raise ResourceLimitError(
                f"{self.resource}超过上限：已需要 {self.used}，上限 {self.limit}；"
                "请缩小操作范围或拆分后重试。"
            )
