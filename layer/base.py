from utils import *
from abc import ABC

from init import Init

class Layer(ABC):
    @property
    def input_count(self) -> int: # type: ignore
        pass

    @property
    def output_count(self) -> int: # type: ignore
        pass

    def forward(self, data: arr) -> arr:
        return data

    def grad(self, grad_y: arr) -> arr:
        return grad_y



class UnaryLayer(Layer):
    # 单输入单输出层
    def __init__(self, input_shape, output_shape):
        self.input_count: int = 1
        self.output_count: int = 1
        self.input_shape = to_shape(input_shape)
        self.output_shape = to_shape(output_shape)



class ParamLayer(UnaryLayer):
    # 有参数层的基类。
    # 约定：子类必须设置 self.params: dict[str, arr]（参数名 -> 参数数组）。
    # "这个层有没有参数"用 isinstance(layer, ParamLayer) 判断。
    params: dict[str, arr]

    def grad_params(self, grad_y: arr) -> dict[str, arr]: # type: ignore
        pass

    def init(self, initializer: Init) -> None:
        initializer.layer_init(self)

    def update_params(self, dparams: dict[str, arr]) -> None:
        pass