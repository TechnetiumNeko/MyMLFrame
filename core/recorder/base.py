from __future__ import annotations

from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model

import time

class Recorder():
    def __init__(self, model: Model):
        self.model: Model = model
        self.warning_count = 0
        self.saying_count = 0
        self.warning_to_send_endrun: list[str] = []
        self.saying_to_send_endrun: list[str] = []
        self.splitline: str = "========================="
        self._clear()

# =============== MESSAGE =============== #

    def warning(self, text: str, send_when_endrun: bool = False) -> None:
        if not self.model.default_hyperparams.show_warning:
            return
        self.warning_count += 1
        if send_when_endrun:
            self.warning_to_send_endrun.append(text)
        else:
            print(f"【警告】{text}")

    def saying(self, text: str, send_when_endrun: bool = False) -> None:
        if not self.model.default_hyperparams.show_saying:
            return
        self.saying_count += 1
        if send_when_endrun:
            self.saying_to_send_endrun.append(text)
        else:
            print(f"【提示】{text}")

    def input_request(self, text: str) -> str:
        print(f"【请输入】{text}")
        return input()

# =============== RUNNING =============== #

    def _clear(self) -> None:
        self.memory: list[dict] = []
        self.train_epoch_count: int = 0
        self.test_epoch_count: int = 0
        self.start_time: float = time.time()
        self.time_cost: float = 0

    def _startrun(self) -> None:
        dataset_size = self.model.data.dataset_size
        print("【信息】模型开始运行。")
        print(self.splitline)
        self._clear() # 新一轮运行清空历史记录

    def _endrun(self) -> None:
        self.time_cost = time.time() - self.start_time
        print(f"【信息】模型运行完成。共运行{self.train_epoch_count + self.test_epoch_count}轮（训练{self.train_epoch_count}、测试{self.test_epoch_count}），总耗时{self.time_cost:.2f}秒。")
        print(self.splitline)
        for warning in self.warning_to_send_endrun:
            self.warning(warning)
        for saying in self.saying_to_send_endrun:
            self.saying(saying)
        self.warning_to_send_endrun.clear()
        self.saying_to_send_endrun.clear()

# =============== RECORD =============== #

    def train_record(self, level: int, loss: arr | None = None, learning_rate: float | None = None, data: arr | None = None, output: arr | None = None, real: arr | None = None) -> None:
        # 每次训练步进都更新训练轮数；level 决定记录/输出/渲染的程度
        self.train_epoch_count += 1
        if level == 0:
            return # 只更新轮数，不记录
        time_cost: float = time.time() - self.start_time # 累计用时
        average_loss = np.nan if loss is None else float(np.average(loss))
        # level 1/2：只记标量（epoch、用时、loss、lr），不要求原始数据
        record: dict = {
            "mode": "train",
            "epoch": self.train_epoch_count,
            "time_cost": time_cost,
            "loss": average_loss,
            "learning_rate": learning_rate,}
        # level 3：额外记 batch 第一条的原始数据（供 render / 复用）
        if level == 3:
            record["data"] = data[0] # type: ignore
            record["output"] = output[0] # type: ignore
            record["real"] = real[0] if real is not None else None
        self.memory.append(record)

        if level >= 2:
            print(f"[TRAIN] Epoch: {self.train_epoch_count}; Loss: {average_loss:.6f}; L.L.R.: {learning_rate:.6f}")
        if level == 3:
            print(self.model.data.render_datalike(data[0], self.model)) # type: ignore
            print(self.model.data.render_reallike(output[0], self.model)) # type: ignore

    def test_record(self, level: int, loss: arr | None = None, data: arr | None = None, output: arr | None = None, real: arr | None = None) -> None:
        self.test_epoch_count += 1
        if level == 0:
            return
        time_cost: float = time.time() - self.start_time
        average_loss = np.nan if loss is None else float(np.average(loss))
        record: dict = {
            "mode": "test",
            "epoch": self.test_epoch_count,
            "time_cost": time_cost,
            "loss": average_loss}
        if level == 3:
            record["data"] = data[0] # type: ignore
            record["output"] = output[0] # type: ignore
            record["real"] = real[0] if real is not None else None
        self.memory.append(record)

        if level >= 2:
            print(f"[TEST] Epoch: {self.test_epoch_count}; Loss: {average_loss:.6f};")
        if level == 3:
            print(self.model.data.render_datalike(data[0], self.model)) # type: ignore
            print(self.model.data.render_reallike(output[0], self.model)) # type: ignore

# =============== SAVING =============== #

    def _save(self, path: str | None = None) -> bool:
        '''
        保存日志到 savings/log/<name>.json。path 为空时用 log_yyyy_mm_dd_hh_mm_ss 命名。
        直接把 _clear 里累积的数据（memory 等）序列化为 json。
        '''
        import os, json
        from datetime import datetime

        name = path if path is not None else 'log_' + datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        save_dir = os.path.join('savings', 'log')
        os.makedirs(save_dir, exist_ok = True)
        filepath = os.path.join(save_dir, name + '.json')

        data = {
            'train_epoch_count': self.train_epoch_count,
            'test_epoch_count': self.test_epoch_count,
            'time_cost': self.time_cost,
            'warning_count': self.warning_count,
            'memory': self.memory,
        }
        try:
            with open(filepath, 'w', encoding = 'utf-8') as f:
                # numpy 标量（如 loss=None 时的 nan）与数组 json 不认，default 转成普通类型
                json.dump(data, f, ensure_ascii = False, indent = 2, default = lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
            return True
        except Exception:
            return False