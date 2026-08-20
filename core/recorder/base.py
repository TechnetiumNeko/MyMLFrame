from __future__ import annotations

from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model

class Recorder():
    def __init__(self, model: Model):
        self.model: Model = model
        pass

    def warning(self, text: str, send_immediately = True):
        pass # 占位，后面实现输出功能