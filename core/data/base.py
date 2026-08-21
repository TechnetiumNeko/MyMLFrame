from __future__ import annotations
from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model


class Data():
    dataset_size: int # 训练集样本总数（由子类在加载/生成时设置）

    def __init__(self) -> None:
        pass

    def shape(self) -> tuple[int, ...]: # type: ignore
        # 返回数据尺寸（单个样本形状）
        pass

    def generate(self, batchsize: int, training: bool, supervised: bool) -> tuple[arr, arr] | tuple[arr, None]: # type: ignore
        # 随机生成数据，拼接好发送
        pass

    def _split(self, training_set_ratio: float) -> None:
        # 将数据按照比率划分
        pass

    def render_datalike(self, data: arr, model: Model) -> str:
        return "[无渲染]"

    def render_reallike(self, data: arr, model: Model) -> str:
        return "[无渲染]"