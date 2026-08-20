from MyMLFrame.core.init.base import Init
from MyMLFrame.core.utils import *



class Xavier(Init):
    def _init_dense(self, layer) -> None:
        # Xavier 均匀：W ~ U(-limit, limit)，limit = sqrt(6 / (fan_in + fan_out))
        fan_in, fan_out = layer._input_len, layer._output_len
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        layer.w[:] = np.random.uniform(-limit, limit, layer.w.shape)
        layer.b[:] = 0



class HeNormal(Init):
    def _init_dense(self, layer) -> None:
        # He 正态：W ~ N(0, sigma^2)，sigma = sqrt(2 / fan_in)
        fan_in = layer._input_len
        sigma = np.sqrt(2.0 / fan_in)
        layer.w[:] = np.random.normal(0.0, sigma, layer.w.shape)
        layer.b[:] = 0