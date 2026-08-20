from MyMLFrame.core.utils import *

class Init():
    def layer_init(self, layer) -> None:
        '''
        按层的具体类型分派初始化。新增层类型时，在这里加分支并实现对应的 _init_xxx
        '''
        from MyMLFrame.core.layer import Dense
        if isinstance(layer, Dense):
            self._init_dense(layer)
        else:
            raise NotImplementedError(f"new  {type(layer).__name__}")

    def _init_dense(self, layer):
        raise NotImplementedError
            
