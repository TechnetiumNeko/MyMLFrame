from MyMLFrame.core.utils import *
from MyMLFrame.core.layer.base import Layer

class SplitLayer(Layer):
    # 一输入拆分为多输出的层，强制输入输出均为一维，总长度相等
    def __init__(self, input_len, output_lens):
        self.input_shape: tuple[int] = (input_len,)
        self.input_count: int = 1
        self.output_count: int = len(output_lens)
        self.output_lens: list[int] = list(output_lens)
        self.output_shapes: list[tuple[int]] = [(i,) for i in output_lens]
        if sum(output_lens) != input_len:
            raise ValueError("split layer sizes incompatible")

    def forward(self, data: arr) -> tuple[arr, ...]:
        return tuple(np.split(data, np.cumsum(self.output_lens)[:-1], axis=1))

    def grad(self, grad_y: tuple[arr, ...]) -> arr:
        return np.concatenate(grad_y, axis=1)

class ConcatLayer(Layer):
    # 多输入合并为一输出的层，强制输入输出均为一维，总长度相等
    def __init__(self, input_lens, output_len):
        self.output_shape: tuple[int] = (output_len,)
        self.output_count: int = 1
        self.input_count: int = len(input_lens)
        self.input_lens: list[int] = list(input_lens)
        self.input_shapes: list[tuple[int]] = [(i,) for i in input_lens]
        if sum(input_lens) != output_len:
            raise ValueError("concat layer sizes incompatible")

    def forward(self, data: tuple[arr, ...]) -> arr:
        return np.concatenate(data, axis=1)

    def grad(self, grad_y: arr) -> tuple[arr, ...]:
        return tuple(np.split(grad_y, np.cumsum(self.input_lens)[:-1], axis=1))    