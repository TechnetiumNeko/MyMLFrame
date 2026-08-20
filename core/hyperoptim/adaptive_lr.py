from __future__ import annotations
from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
from MyMLFrame.core.recorder import Recorder
from MyMLFrame.core.hyperoptim.base import HyperOptimFunction
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model



class LossBasedLearningRate(HyperOptimFunction):
    '''
    根据 recorder.memory 里最近 loss_windows 条的平均 loss 缩放学习率。
    第一次读取作为基线（不改 lr）；之后 lr = 初始lr * (当前loss / 基线loss)。
    loss 改善（当前 < 基线）→ lr 减小精调；loss 恶化 → lr 增大尝试逃脱。
    '''
    def __init__(self, loss_windows: int):
        super().__init__()
        self.loss_windows: int = loss_windows
        self.base_loss: float | None = None
        self.base_lr: float = 0.0

    def startrun(self) -> None:
        self.base_loss = None
        self.base_lr = self.params.learning_rate

    def optimize(self) -> bool:
        mem = self.model.recorder.memory
        losses = [r["loss"] for r in mem[-self.loss_windows:] if "loss" in r and r["loss"] == r["loss"]]
        if len(losses) < self.loss_windows:
            # loss 不够用：有效记录不足一个窗口（含一条都没有），跳过并告警
            self.model.recorder.warning(f"LossBasedLearningRate：有效 loss 不足 {self.loss_windows} 条，跳过本次缩放")
            return False
        current = float(np.mean(losses))
        if self.base_loss is None:
            self.base_loss = current
            return True
        # -1 次方缩放
        self.params.learning_rate = self.base_lr * (current / self.base_loss)
        return True



class InputLearningRate(HyperOptimFunction):
    '''
    每次 optimize 通过 recorder.input_request 询问用户新学习率。
    直接回车（空输入）则保持不变；输入非法则保持不变。
    '''
    def __init__(self):
        super().__init__()

    def optimize(self) -> bool:
        text = self.model.recorder.input_request("请输入新的学习率（直接回车保持不变）：").strip()
        if text == "":
            return False
        new_lr = float(text)
        self.params.learning_rate = new_lr
        return True
