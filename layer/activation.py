from utils import *
from base import UnaryLayer

class Sigmoid(UnaryLayer):
    '''
    y = 1 / (1 + e^(-x))
    def forward(self, data: np.ndarray) -> np.ndarray:
        self._forward_cache = expit(data)
        return self._forward_cache

    def gradback(self, dout: np.ndarray) -> np.ndarray:
        # dL/dx = dL/dy * Sig(x) * (1 - Sig(x))
        return dout * self._forward_cache * (1 - self._forward_cache)
    '''