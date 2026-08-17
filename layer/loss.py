from base import UnaryLayer
from utils import *

class LossLayer(UnaryLayer):
    '''
    Loss 类。本类具有 setreal 方法，梯度传播忽略 grad_y 参数。
    如果真值未提供，行为未定义。
    '''
    def __init__(self, input_shape):
        super().__init__(input_shape, 1)
        self._real = np.zeros((1, *self.input_shape))

    def setreal(self, data: arr) -> None:
        if (data.shape[1:] != self.input_shape):
            raise ValueError("Real value shape does not match")
        self._real = data



class MeanSquaredError(LossLayer):
    '''
    均方误差
    L = 1/2 * ∑(y - y0)^2
    dL/dyi = yi - y0
    '''
    def __init__(self, input_shape):
        self.has_params: bool = False
        super().__init__(input_shape)

    def forward(self, data: arr) -> arr:
        gap: arr = data - self._real
        return 0.5 * np.sum(gap ** 2, axis = tuple(range(1, len(data.shape)))) # Shape: (Batchsize, )

    def grad(self, grad_y, x: arr) -> arr:
        return (x - self._real)


class CrossEntropy(LossLayer):
    '''
    分布列的交叉熵
    L = -∑ yi * log(y'i)
    dL/dy'i = - yi/y'i
    '''
    def __init__(self, input_shape):
        self.has_params: bool = False
        super().__init__(input_shape)

    def forward(self, data: arr) -> arr:
        return (-np.sum(self._real * np.log(data+ CROSS_ENTROPY_DEFENSE), axis = tuple(range(1, len(data.shape)))))

    def grad(self, grad_y, x: arr) -> arr:
        return -(self._real / (x + CROSS_ENTROPY_DEFENSE))