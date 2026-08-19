from utils import *
from layer import *
from init import Init
from recorder import Recorder
from dataclasses import dataclass


@dataclass(frozen=True)
class Connection:
    layer_from: Layer
    layer_to: Layer
    data_shape: tuple[int, ...]
    port_from: int = -1
    port_to: int = -1
        


class Model():
    def __init__(self, input_layer: InputLayer, output_layer: OutputLayer, 
                 loss_layer: LossLayer, init: Init,
                 optim, # Optim
                 data, # Data
                ) -> None:
        self.input_layer = input_layer
        self.output_layer = output_layer
        self.loss_layer = loss_layer
        self.init = init
        self.optim = optim
        self.data = data
        # self.graph = Graph()
        self.recorder = Recorder()
        # self.saving = Saving()
        self.connections: set[Connection] = set()
        self.layers: set[Layer] = {input_layer, output_layer, loss_layer}
        # 由于不同模型可能共享层，以下值均没有强制检查，仅使用self.recorder发出警告
        self.is_layers_initialized: bool = False 
        self.is_graph_newest: bool = False # 同上


    def check_connect_legal(self, layer_from: Layer, layer_to: Layer, port_from: int = -1, port_to: int = -1) -> tuple[int ,...]:
        # 检查合法性。失败报错，成功返回 shape
        # 在这里检查 port 和形状是否匹配。跑模型时无此操作，无需优化
        if port_from == -1:
            if not isinstance(layer_from, (UnaryLayer, ConcatLayer)):
                raise ValueError("所连接的前层需要端口")
        else:
            if not isinstance(layer_from, SplitLayer):
                raise ValueError("所连接的前层不可定义端口")
        if port_to == -1:
            if not isinstance(layer_to, (UnaryLayer, SplitLayer)):
                raise ValueError("所连接的后层需要端口")
        else:
            if not isinstance(layer_to, ConcatLayer):
                raise ValueError("所连接的后层不可定义端口")

        shape_from: tuple = ()
        shape_to: tuple = ()
        if port_from == -1:
            assert isinstance(layer_from, (UnaryLayer, ConcatLayer))
            shape_from = layer_from.output_shape
        else:
            assert isinstance(layer_from, SplitLayer)
            if port_from >= layer_from.output_count:
                raise ValueError("不存在的输出端口编号")
            shape_from = layer_from.output_shapes[port_from]
        if port_to == -1:
            assert isinstance(layer_to, (UnaryLayer, SplitLayer))
            shape_to = layer_to.input_shape
        else:
            assert isinstance(layer_to, ConcatLayer)
            if port_to >= layer_to.input_count:
                raise ValueError("不存在的输入端口编号")
            shape_to = layer_to.input_shapes[port_to]

        if shape_from != shape_to:
            raise ValueError("连接的两层形状不匹配")
        return shape_from


    def connect(self, layer_from: Layer, layer_to: Layer, port_from: int = -1, port_to: int = -1) -> None:
        shape = self.check_connect_legal(layer_from, layer_to, port_from, port_to)
        self.layers.add(layer_from)
        self.layers.add(layer_to)
        self.connections.add(Connection(layer_from, layer_to, shape, port_from, port_to))
        self.is_graph_newest = False


    def initialize_params(self):
        # 初始化自己的所有层参数
        if self.is_layers_initialized:
            # 已初始化过，进行警告
            self.recorder.warning("检测到可能的重复参数初始化")
        for layer in self.layers:
            if isinstance(layer, ParamLayer):
                self.init.layer_init(layer)


    def deconnect(self, layer_from: Layer, layer_to: Layer, port_from: int = -1, port_to: int = -1) -> None:
        shape = self.check_connect_legal(layer_from, layer_to, port_from, port_to)
        check = Connection(layer_from, layer_to, shape, port_from, port_to)
        if check in self.connections:
            self.connections.discard(check)
        else:
            self.recorder.warning("消除连接失败，未找到对应的连接")