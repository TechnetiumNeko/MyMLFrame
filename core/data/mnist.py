from __future__ import annotations
from MyMLFrame.core.utils import *
from MyMLFrame.core.data.base import Data

import os
import struct as _struct

# 数据集原始文件统一存放目录：MyMLFrame/dataset/
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset')

_TRAIN_FILES: tuple[str, str] = ('train-images-idx3-ubyte', 'train-labels-idx1-ubyte')
_TEST_FILES: tuple[str, str] = ('t10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte')


def _read_idx_images(path: str) -> arr:
    # idx 图像文件：magic(4) + n(4) + rows(4) + cols(4) + 像素
    with open(path, 'rb') as f:
        magic = _struct.unpack('>I', f.read(4))[0]
        n, rows, cols = _struct.unpack('>III', f.read(12))
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)
    return data


def _read_idx_labels(path: str) -> arr:
    # idx 标签文件：magic(4) + n(4) + 标签
    with open(path, 'rb') as f:
        magic = _struct.unpack('>I', f.read(4))[0]
        n = _struct.unpack('>I', f.read(4))[0]
        data = np.frombuffer(f.read(), dtype=np.uint8, count=n)
    return data


class MNIST(Data):
    '''
    MNIST 手写数字数据集。
    原始 idx 文件放在 MyMLFrame/dataset/ 下。
    标签以 one-hot (B, 10) 形式返回，配合输出层形状 (10,)。
    '''
    def __init__(self, path: str | None = None, flatten: bool = True, normalize: bool = True) -> None:
        super().__init__()
        self._data_dir: str = path if path is not None else DATA_DIR
        self.flatten: bool = flatten
        self.normalize: bool = normalize

        self._X_train, self._y_train = self._load(_TRAIN_FILES)
        self._X_test, self._y_test = self._load(_TEST_FILES)

        # _split 之前，训练集整体作为训练数据；_val 为 None（未拆分）
        self._train_x: arr = self._X_train
        self._train_y: arr = self._y_train
        self._val_x: arr | None = None
        self._val_y: arr | None = None
        self.dataset_size: int = self._X_train.shape[0] # 训练集样本总数

    def _load(self, files: tuple[str, str]) -> tuple[arr, arr]:
        X = _read_idx_images(os.path.join(self._data_dir, files[0]))
        y = _read_idx_labels(os.path.join(self._data_dir, files[1]))
        if self.normalize:
            X = X.astype(np.float32) / 255.0
        if self.flatten:
            X = X.reshape(X.shape[0], -1) # (N, 784)
        return X, y

    def shape(self) -> tuple[int, ...]:
        # 单个样本形状，如 (784,) 或 (28, 28)
        return self._X_train.shape[1:]

    def _split(self, training_set_ratio: float) -> None:
        # 将训练集按比例划分成 train / val
        n = self._X_train.shape[0]
        n_train = int(n * training_set_ratio)
        idx = np.random.permutation(n)
        self._train_x = self._X_train[idx[:n_train]]
        self._train_y = self._y_train[idx[:n_train]]
        self._val_x = self._X_train[idx[n_train:]]
        self._val_y = self._y_train[idx[n_train:]]
        self.dataset_size = n_train # 拆分后训练集变小

    def generate(self, batchsize: int, training: bool, with_real: bool) -> tuple[arr, arr] | tuple[arr, None]:
        # 从 train 抽（training=True），否则优先 val、再 test
        if training:
            X, y = self._train_x, self._train_y
        else:
            if self._val_x is not None and self._val_y is not None:
                X, y = self._val_x, self._val_y
            else:
                X, y = self._X_test, self._y_test

        n = X.shape[0]
        idx = np.random.choice(n, size=min(batchsize, n), replace=False)
        data = X[idx]
        if not with_real:
            return (data, None)
        # one-hot 标签 (B, 10)
        real = np.zeros((idx.shape[0], 10), dtype=np.float32)
        real[np.arange(idx.shape[0]), y[idx]] = 1.0
        return (data, real)

    def render_datalike(self, data: arr) -> str:
        # 单条数据渲染成字符画（56×28：每像素横向加倍，使字符终端里呈正方形观感）
        # data 可为 (784,) 或 (28, 28)，取值 0~255 或 0~1
        img = np.asarray(data).reshape(28, 28)
        if img.max() > 1.0:
            img = img / 255.0
        chars = " .:-=+*#%@"
        level = len(chars) - 1
        lines = []
        for row in img:
            idx = (np.clip(row, 0.0, 1.0) * level).astype(int)
            lines.append(''.join(chars[i] * 2 for i in idx))
        return '\n'.join(lines)

    def render_reallike(self, data: arr) -> str:
        # 分类向量值表：十行，每行「数字 + 预测概率」。
        # data 可为 (10,) 或 (B, 10)，批量时取第一条
        vec = np.asarray(data)
        if vec.ndim > 1:
            vec = vec.reshape(-1, 10)[0]
        if vec.size != 10:
            raise ValueError(f"MNIST 渲染需要 10 维分类向量，得到 {vec.shape}")
        return '\n'.join(f"{i}: {p:.4f}" for i, p in enumerate(vec))
