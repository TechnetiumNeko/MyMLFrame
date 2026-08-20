from MyMLFrame.core.utils import *
from MyMLFrame.core.layer.base import ParamLayer
from MyMLFrame.core.init import Init

class Dense(ParamLayer):
    # y = Wx + b
    # 参数以固定的维度存储
    def __init__(self, input_shape, output_shape):
        super().__init__(input_shape, output_shape)
        self._input_len: int = np.multiply.reduce(self.input_shape)
        self._output_len: int = np.multiply.reduce(self.output_shape)
        self.w = np.zeros(shape = (self._input_len, self._output_len)) # (I, O)
        self.b = np.zeros(shape = (self._output_len)) # (O, )
        self.params = {'w': self.w, 'b': self.b}

    def forward(self, data: arr) -> arr:
        batchsize = data.shape[0]
        data_reshaped = data.reshape(batchsize, -1)
        self._forward_cache = data_reshaped
        y = (np.matmul(data_reshaped, self.w) + self.b)
        return np.reshape(y, shape=(batchsize, *self.output_shape))

    def grad(self, grad_y: arr) -> arr:
        # dL/dy(reshaped): (batch, out)
        # dL/dx(unreshaped): (batch, in) = dL/dy * W'
        batchsize = grad_y.shape[0]
        dout_reshaped = grad_y.reshape(batchsize, -1)
        dx = np.matmul(dout_reshaped, self.w.T)
        return np.reshape(dx, shape=(batchsize, *self.input_shape))

    def grad_params(self, grad_y: arr) -> dict[str, arr]:
        # dL/dy(reshaped): (batch, out)
        # dL/dW = X' * dL/dy
        # dL/db = dL/dy
        batchsize = grad_y.shape[0]
        flatten_grad_y = grad_y.reshape(batchsize, -1)
        grads = {}
        # 返回原始（逐样本）梯度。聚合（求和/平均）交给优化器
        grads['b'] = flatten_grad_y # (B, O)
        grads['w'] = grads['w'] = self._forward_cache[:, :, None] * flatten_grad_y[:, None, :] # (B, I, O)
        return grads

    def update_params(self, dparams: dict[str, arr]) -> None:
        self.w += dparams['w']
        self.b += dparams['b']