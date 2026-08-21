from MyMLFrame.core.layer.transformation import TransformationLayer
from MyMLFrame.core.utils import *

class Scale(TransformationLayer):
    '''
    线性缩放 y = k * x + b，通常用于最后输出。
    '''
    def __init__(self, input_shape, k: float = 1.0, b: float = 0.0):
        super().__init__(input_shape)
        self.k: float = k
        self.b: float = b

    def forward(self, data: arr) -> arr:
        return self.k * data + self.b

    def grad(self, grad_y: arr) -> arr:
        # dy/dx = k
        return grad_y * self.k

class Add(TransformationLayer):
    '''
    将多并排的输入加在一起。输出形状 (N,...) 的情况下，要求输入形状 (ic * N, ...)。可用于构造残差网络。
    '''
    def __init__(self, output_shape: tuple[int,...], input_count: int = 2):
        super().__init__((output_shape[0] * input_count, *(output_shape[1:])), output_shape)
        self.input_count: int = input_count

    def forward(self, data: arr) -> arr:
        # (B, ic*N, ...) -> (B, ic, N, ...) -> 沿 ic 求和 -> (B, N, ...)
        return data.reshape((data.shape[0], self.input_count, *self.output_shape)).sum(axis = 1)

    def grad(self, grad_y: arr) -> arr:
        # 每个输入块对 y 的梯度都是 grad_y：沿 ic 轴平铺
        reps = (1, self.input_count) + (1,) * (grad_y.ndim - 2)
        return np.tile(grad_y, reps)