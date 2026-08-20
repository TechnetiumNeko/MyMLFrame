from __future__ import annotations

from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model

class Recorder():
    def __init__(self, model: Model):
        self.model: Model = model
        self.warning_count = 0
        self.saying_count = 0
        self.warning_to_send_endrun: list[str] = []
        self.saying_to_send_endrun: list[str] = []
        self.splitline: str = "========================="
        self.report_interval = -1
        self.report_count = 0
        self.info_record: list[dict] = []

    def warning(self, text: str, send_when_endrun: bool = False) -> None:
        if not self.model.hyperparams.show_warning:
            return
        self.warning_count += 1
        if send_when_endrun:
            self.warning_to_send_endrun.append(text)
        else:
            print(f"【警告】{text}")

    def saying(self, text: str, send_when_endrun: bool = False) -> None:
        if not self.model.hyperparams.show_saying:
            return
        self.saying_count += 1
        if send_when_endrun:
            self.saying_to_send_endrun.append(text)
        else:
            print(f"【提示】{text}")

    def info_startrun(self, time: int, batchsize: int, report_interval: int) -> None:
        dataset_size = self.model.data.dataset_size
        print(f"【信息】模型开始运行。进行批量大小为{batchsize}的{time}次训练，共计{batchsize * time}个样本，相当于训练集的{(batchsize * time / dataset_size):.4f}倍。")
        print(self.splitline)
        self.report_interval = report_interval
        self.report_count = 0
        self.info_record.clear() # 新一轮运行清空历史记录

    def info_inrun(self, data: arr, output: arr, real: arr | None, loss: arr | None, learning_rate: float, render: bool = False) -> None:
        if self.report_interval == -1:
            raise RuntimeError("忘记启动记录器！")
        self.report_count += 1
        if loss is None:
            average_loss = np.nan
        else:
            average_loss: float = float(np.average(loss))
        print(f"【信息】Batch: {self.report_count * self.report_interval}; Loss: {average_loss:.6f}; LearningRate: {learning_rate:.6f}")
        # 汇报记录，供后续复用（如画 loss 曲线）
        self.info_record.append({
            "batch": self.report_count * self.report_interval,
            "loss": average_loss,
            "learning_rate": learning_rate,
        })        
        # 每 report_interval 轮运行中的信息。render 时渲染 batch 里的第一条数据
        if render:
            print(f"【信息】采样数据展示：") 
            print(self.model.data.render_datalike(data[0]))
            print(self.model.data.render_reallike(output[0]))

    def info_endrun(self) -> None:
        print(f"【信息】模型运行完成。")
        self.report_interval = -1
        self.report_count = 0
        for warning in self.warning_to_send_endrun:
            self.warning(warning)
        for saying in self.saying_to_send_endrun:
            self.saying(saying)
        self.warning_to_send_endrun.clear()
        self.saying_to_send_endrun.clear()