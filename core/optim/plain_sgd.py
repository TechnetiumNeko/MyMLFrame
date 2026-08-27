from __future__ import annotations

from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model

from MyMLFrame.core.optim.base import Optim
from MyMLFrame.core.layer import Layer, ParamLayer



class PlainSGD(Optim):
    # 无需记录任何信息，减就完了
    def optimize(self, grad: dict[Layer, dict[str, arr]], learning_rate: float, ignore_layers: list[Layer]) -> None:
        for layer, grads in grad.items():
            assert isinstance(layer, ParamLayer)
            if layer in ignore_layers:
                continue
            update: dict[str, arr] = {}
            for param_name, param in grads.items():
                avg_param = np.average(param, axis=0)
                update[param_name] = avg_param * (-learning_rate) # 这里不直接取，为了以后对接 Optim
            layer.update_params(update)