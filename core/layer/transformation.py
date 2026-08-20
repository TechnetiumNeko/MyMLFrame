from MyMLFrame.core.utils import *
from MyMLFrame.core.layer.base import UnaryLayer

class TransformationLayer(UnaryLayer):
    def __init__(self, input_shape, output_shape = None):
        if output_shape is None:
            super().__init__(input_shape, input_shape)
        else:
            super().__init__(input_shape, output_shape)



class Identical(UnaryLayer):
    pass



class Reshape(UnaryLayer):
    def forward(self, data: arr) -> arr:
        return np.reshape(data, shape = (data.shape[0], *self.output_shape))

    def grad(self, grad_y: arr) -> arr:
        return np.reshape(grad_y, shape = (grad_y.shape[0], *self.input_shape))



class Sigmoid(TransformationLayer):
    '''
    y = 1 / (1 + e^(-x))
    '''
    def forward(self, data: arr) -> arr:
        self._cache_y = expit(data)
        return self._cache_y

    def grad(self, grad_y:arr) -> arr:
        return grad_y * self._cache_y * (1 - self._cache_y)



class ReLU(TransformationLayer):
    '''
    y = {x, x > 0; 0, x <= 0}
    '''
    def forward(self, data: arr) -> arr:
        self._cache = data
        return np.maximum(0, data)

    def grad(self, grad_y: arr) -> arr:
        return grad_y * np.where(self._cache > 0, 1.0, 0.0)



class SoftMax(TransformationLayer):
    '''
    yj = e^xj / ∑ e^xi 
    '''
    def forward(self, data: arr) -> arr:
        # 安全起见，最大值缩放为 1
        data_s = data - np.max(data, axis = tuple(range(1, len(data.shape))), keepdims = True)
        self._cache_exp_s = np.exp(data_s) # (Batchsize, ...)
        self._cache_sum_s = np.sum(self._cache_exp_s, axis = tuple(range(1, len(data.shape))), keepdims = True) # (Batchsize, 1, ...)
        return self._cache_exp_s / self._cache_sum_s

    def grad(self, grad_y: arr) -> arr:
        # 方便起见，将其先展平，完了再堆回去
        # 梯度平移不变，可以直接用 safe 计算
        flatten_grad_y: arr = np.reshape(grad_y, shape = (grad_y.shape[0], -1)) # (B, L)
        flatten_exp_x_s: arr = np.reshape(self._cache_exp_s, shape = (self._cache_exp_s.shape[0], -1)) # (B, L)
        r = np.sum(flatten_grad_y * flatten_exp_x_s, axis = 1, keepdims = True) # (B, 1)
        s = np.sum(flatten_exp_x_s, axis = 1, keepdims = True) # (B, 1)
        grad = flatten_exp_x_s / s * (flatten_grad_y - r/s)
        return np.reshape(grad, shape = (self._cache_exp_s.shape[0], *self.input_shape))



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