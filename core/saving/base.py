from __future__ import annotations
from MyMLFrame.core.utils import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model


class Saving():
    def __init__(self, model: Model) -> None:
        self.model = model

    def _save(self, path: str | None) -> bool:
        '''
        保存权重和超参数到 saved_model_weight/<name>.pkl。
        path 为空时用时间戳 yyyy_mm_dd_hh_mm_ss 命名。
        '''
        import os, pickle
        from datetime import datetime
        from MyMLFrame.core.layer import ParamLayer

        name = path if path is not None else datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        save_dir = os.path.join('savings', 'model_weight')
        os.makedirs(save_dir, exist_ok = True)
        filepath = os.path.join(save_dir, name + '.pkl')

        # 按 ParamLayer 遍历顺序收集权重（与加载时保持同一顺序约定）
        param_layers = [l for l in self.model.layers if isinstance(l, ParamLayer)]
        weights = {i: dict(l.params) for i, l in enumerate(param_layers)}

        data = {
            'weights': weights,
            'hyperparams': self.model.default_hyperparams,
        }
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
            return True
        except Exception:
            return False


    def _load(self, path: str) -> bool:
        '''
        从 saved_model_weight/<path>.pkl 恢复权重和超参数。
        遇到不认识的层或缺失权重记录时照常进行，但抛出 warning。
        '''
        import os, pickle
        from MyMLFrame.core.layer import ParamLayer

        filepath = os.path.join('savings', 'model_weight', path + '.pkl')
        if not os.path.exists(filepath):
            return False
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
        except Exception:
            return False

        param_layers = [l for l in self.model.layers if isinstance(l, ParamLayer)]
        saved_weights: dict = data.get('weights', {})
        for i, layer in enumerate(param_layers):
            if i not in saved_weights:
                self.model.recorder.warning(f"第 {i} 个参数层缺少权重记录，跳过")
                continue
            for name, saved in saved_weights[i].items():
                if name in layer.params:
                    layer.params[name][:] = saved   # 原地写，保持 params 与层属性引用一致
                else:
                    self.model.recorder.warning(f"层 {type(layer).__name__} 无参数 {name}，跳过")
        if 'hyperparams' in data:
            self.model.default_hyperparams = data['hyperparams']
        return True