from __future__ import annotations
from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model, HyperParams
from dataclasses import replace

class HyperOptim:
    def __init__(self, model: Model) -> None:
        self.model: Model = model
        from MyMLFrame.core.model import HyperParams # 延迟导入，避免循环导入
        self.params: HyperParams = HyperParams()
        self.functions: list[HyperOptimFunction] = []

    def _startrun(self) -> None:
        self.params = replace(self.model.default_hyperparams)
        for func in self.functions:
            func.params = self.params
            func.startrun()

    def _endrun(self) -> None:
        for func in self.functions:
            func.endrun()

    def add_function(self, func: HyperOptimFunction) -> None:
        self.functions.append(func)
        func.be_added(self.model, self.params)

    def _optimize(self) -> int: # 返回成功执行的操作数
        win_count = 0
        for func in self.functions:
            if func.optimize():
                win_count += 1
        return win_count

class HyperOptimFunction:
    def __init__(self) -> None:
        self.model: Model = None # type: ignore
        self.params: HyperParams = None # type: ignore

    def be_added(self, model: Model, params: HyperParams):
        self.model = model
        self.params = params

    def optimize(self) -> bool:
        return True

    def startrun(self) -> None:
        pass

    def endrun(self) -> None:
        pass