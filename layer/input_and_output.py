from base import UnaryLayer
from utils import *

class InputLayer(UnaryLayer):
    def __init__(self, input_shape):
        super().__init__(input_shape, input_shape)

class OutputLayer(UnaryLayer):
    def __init__(self, input_shape):
        super().__init__(input_shape, input_shape)