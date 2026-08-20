from __future__ import annotations

from dataclasses import dataclass
from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.layer import Layer



@dataclass(slots = True)
class ForwardRule:
    lst: list[arr]
    layer: Layer
    source: tuple[int, ...]
    destination: tuple[int, ...]
# 类似于 f(x)=y g(y)=z h(y)=w 的形状（非 Split），这种需要两条 Rule，分别计算，但是 y 的 index 共享

@dataclass(slots = True)
class BackwardRule:
    lst: list[arr]
    layer: Layer
    source: tuple[tuple[int, ...], ...]
    destination: tuple[int, ...]
# 外层是拼接，内层是相加。