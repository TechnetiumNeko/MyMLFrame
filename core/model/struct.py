from MyMLFrame.core.layer import Layer
from dataclasses import dataclass


@dataclass(frozen = True, slots = True) # deconnect 需要按内容匹配
class Connection:
    layer_from: Layer
    layer_to: Layer
    data_shape: tuple[int, ...]
    port_from: int = -1
    port_to: int = -1

@dataclass(slots = True) # 超参数
class HyperParams:
    batchsize: int = 1
    learning_rate: float = 0.0
    safe_mode: bool = True # 是否打印 warning 信息