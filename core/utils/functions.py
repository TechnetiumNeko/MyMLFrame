from MyMLFrame.core.utils.names import *
from scipy.special import expit

def to_shape(x) -> tuple[int, ...]:
    if isinstance(x, int):
        if x > 0:
            return (x,)
        else:
            raise ValueError("invalid shape")
    else:
        tx = tuple(x)
        if all(isinstance(x, int) and x > 0 for x in tx):
            return tx
        else:
            raise ValueError("invalid shape")