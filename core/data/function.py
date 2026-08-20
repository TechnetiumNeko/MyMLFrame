from __future__ import annotations
from MyMLFrame.core.utils import *
from MyMLFrame.core.data.base import Data

import json
import os

# 数据集原始文件统一存放目录：MyMLFrame/dataset/
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset')


class Function(Data):
    '''
    由函数图像生成的二维点二分类数据集。
    dataset_generate(func, amount)：生成 amount 个 [-1,1]² 的随机点，
    以 func(x, y) -> bool 判断类别（True → 1，False → 0），并存储为 json。
    标签以 (B, 1) 的 0/1 返回，配合输出层形状 (1,)。
    '''
    def __init__(self, path: str | None = None) -> None:
        super().__init__()
        self._data_dir: str = path if path is not None else DATA_DIR
        self._X: arr | None = None   # (N, 2)
        self._y: arr | None = None   # (N, 1)
        self._train_x: arr | None = None
        self._train_y: arr | None = None
        self._val_x: arr | None = None
        self._val_y: arr | None = None
        self._is_initialized: bool = False

    def dataset_generate(self, func, amount: int, filename: str = 'function_dataset.json') -> tuple[arr, arr]:
        '''
        生成并存储数据集。func 接收 (x, y) 两个标量，返回 bool（或 0/1）。
        '''
        X = np.random.uniform(-1, 1, size=(amount, 2)).astype(np.float32)
        y = np.array(
            [[1.0 if func(float(p[0]), float(p[1])) else 0.0] for p in X],
            dtype = np.float32,
        ) # (N, 1)

        self._X, self._y = X, y
        # 默认不拆分，训练集 = 全部
        self._train_x, self._train_y = X, y
        self._val_x = self._val_y = None
        self.dataset_size: int = amount # 训练集样本总数
        self._is_initialized = True

        # 存储为 json（参考第一版 dataset_generator）
        os.makedirs(self._data_dir, exist_ok = True)
        data = {
            "X": X.tolist(),
            "Y": y.tolist(),
            "amount": amount,
        }
        with open(os.path.join(self._data_dir, filename), "w") as f:
            json.dump(data, f)
        return (X, y)

    def shape(self) -> tuple[int, ...]:
        # 单个样本形状 (2,)
        return (2,)

    def _split(self, training_set_ratio: float) -> None:
        # 将训练集按比例划分成 train / val
        assert self._X is not None and self._y is not None
        n = self._X.shape[0]
        n_train = int(n * training_set_ratio)
        idx = np.random.permutation(n)
        self._train_x = self._X[idx[:n_train]]
        self._train_y = self._y[idx[:n_train]]
        self._val_x = self._X[idx[n_train:]]
        self._val_y = self._y[idx[n_train:]]
        self.dataset_size = n_train # 拆分后训练集变小

    def generate(self, batchsize: int, training: bool, with_real: bool) -> tuple[arr, arr] | tuple[arr, None]:
        if not self._is_initialized:
            raise RuntimeError("请先调用 dataset_generate 生成数据")
        assert self._train_x is not None and self._train_y is not None

        if training:
            X, y = self._train_x, self._train_y
        else:
            if self._val_x is not None and self._val_y is not None:
                X, y = self._val_x, self._val_y
            else:
                assert self._X is not None and self._y is not None
                X, y = self._X, self._y

        n = X.shape[0]
        idx = np.random.choice(n, size = min(batchsize, n), replace = False)
        data = X[idx]
        if not with_real:
            return (data, None)
        real = y[idx] # (B, 1)
        return (data, real)
