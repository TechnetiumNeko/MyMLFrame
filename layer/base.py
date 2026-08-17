from utils import *
from abc import ABC

from init import Init

class Layer(ABC):
    @property
    def has_params(self) -> bool: # type: ignore
        pass

    @property
    def input_count(self) -> int: # type: ignore
        pass

    @property
    def output_count(self) -> int: # type: ignore
        pass

    def forward(self, data: arr):
        return data

    def grad(self, grad_y: arr, x: arr) -> arr:
        return grad_y

    def grad_params(self, grad_y: arr, x: arr):
        pass

    def init(self, initializer: Init) -> None:
        pass

    def update_params(self, dparams: arr) -> None:
        pass



class UnaryLayer(Layer):
    # 单输入单输出层
    def __init__(self, input_shape, output_shape):
        self.input_count: int = 1
        self.output_count: int = 1
        self.input_shape = to_shape(input_shape)
        self.output_shape = to_shape(output_shape)