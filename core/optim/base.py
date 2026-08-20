from __future__ import annotations
from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model
    from MyMLFrame.core.layer import Layer


class Optim():
    '''
    优化器：作为 Model 的实例变量，由 Model 调用，根据 Graph 递送的梯度更新权重。
    优化器自身的状态（动量、迭代计数等）存储在实例上。
    '''
    def __init__(self, model: Model) -> None:
        self.model: Model = model
        pass

    def startrun(self) -> None:
        pass

    def optimize(self, grad: dict[Layer, dict[str, arr]], learning_rate: float) -> None:
        pass

    def endrun(self) -> None:
        pass