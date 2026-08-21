from MyMLFrame.core.layer.base import UnaryLayer
from MyMLFrame.core.utils import *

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
        super().__init__(input_shape)

    def forward(self, data: arr) -> arr:
        self._cache: arr = data - self._real
        return 0.5 * np.sum(self._cache ** 2, axis = tuple(range(1, len(data.shape)))) # Shape: (Batchsize, )

    def grad(self, grad_y) -> arr:
        return self._cache


class CrossEntropy(LossLayer):
    '''
    分布列的交叉熵
    L = -∑ yi * log(y'i)
    dL/dy'i = - yi/y'i
    '''
    def __init__(self, input_shape):
        super().__init__(input_shape)

    def forward(self, data: arr) -> arr:
        self._cache = data + CROSS_ENTROPY_DEFENSE
        return (-np.sum(self._real * np.log(self._cache), axis = tuple(range(1, len(data.shape)))))

    def grad(self, grad_y) -> arr:
        return -(self._real / self._cache)

class BinaryEntropyLoss(LossLayer):
    '''
    专为二分类问题设计的交叉熵，固定1输入，直接接 sigmoid 的输出，会将其处理为两个输入 x 与 (1-x).
    L = -[ ylogx + (1-y)log(1-x) ]
    dL/dx = (1-y)/(1-x) - y/x
    '''
    def __init__(self):
        super().__init__(1)

    def forward(self, data: arr) -> arr:
        self._cache_x = data + CROSS_ENTROPY_DEFENSE # (B, 1)
        self._cache_1mx = 1 - data + CROSS_ENTROPY_DEFENSE # (B, 1)
        axis = tuple(range(1, len(data.shape)))
        return -(self._real * np.log(self._cache_x) + (1 - self._real) * np.log(self._cache_1mx)).sum(axis = axis)

    def grad(self, grad_y) -> arr:
        # dL/dx = (1-y)/(1-x) - y/x
        return (1 - self._real) / self._cache_1mx - self._real / self._cache_x

    