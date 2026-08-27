from MyMLFrame.core.utils import *
from MyMLFrame.core.layer import *
from MyMLFrame.core.init import Init
from MyMLFrame.core.recorder import Recorder
from MyMLFrame.core.graph import Graph
from MyMLFrame.core.model.struct import Connection, HyperParams
from MyMLFrame.core.saving import Saving
from MyMLFrame.core.data import Data
from MyMLFrame.core.optim import Optim
from MyMLFrame.core.hyperoptim import HyperOptim



class Model():
    def __init__(self, input_layer: InputLayer, output_layer: OutputLayer, 
                 loss_layer: LossLayer, init: Init,
                 optim: Optim, 
                 data: Data,
                ) -> None:
        self.input_layer: InputLayer = input_layer # 约定其不存在前层
        self.output_layer: OutputLayer = output_layer
        self.loss_layer: LossLayer = loss_layer # 约定其不存在后层
        self.init: Init = init
        self.optim = optim  # TO DO
        self.data: Data = data  # TO DO
        self.graph: Graph = Graph(self)
        self.recorder: Recorder = Recorder(self) # TO DO
        self.saving: Saving = Saving(self)
        self.hyperoptim: HyperOptim = HyperOptim(self)
        self.default_hyperparams: HyperParams = HyperParams()
        self.connections: set[Connection] = set()
        self.layers: set[Layer] = {input_layer, output_layer, loss_layer}
        # 由于不同模型可能共享层，以下值均没有强制检查，仅使用self.recorder发出警告
        self.is_layers_initialized: bool = False
        self.is_graph_newest: bool = False # 同上
        self.is_saving_newest: bool = False
        self.is_data_shape_checked: bool = False
        self.is_dataset_initialized: bool = False
        self.is_running: bool = False

# =============== CONNECTION =============== #

    def _check_connect_legal(self, layer_from: Layer, layer_to: Layer, port_from: int = -1, port_to: int = -1) -> tuple[int ,...]:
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
        shape = self._check_connect_legal(layer_from, layer_to, port_from, port_to)
        self.layers.add(layer_from)
        self.layers.add(layer_to)
        self.connections.add(Connection(layer_from, layer_to, shape, port_from, port_to))
        self.is_graph_newest = False
        self.is_saving_newest = False


    def chain(self, *args):
        for i in range(len(args) - 1):
            self.connect(args[i], args[i+1])


    def deconnect(self, layer_from: Layer, layer_to: Layer, port_from: int = -1, port_to: int = -1) -> None:
        shape = self._check_connect_legal(layer_from, layer_to, port_from, port_to)
        check = Connection(layer_from, layer_to, shape, port_from, port_to)
        if check in self.connections:
            self.connections.discard(check)
            self.is_graph_newest = False
            self.is_saving_newest = False
        else:
            self.recorder.warning("消除连接失败，未找到对应的连接")

# =============== INITIALIZATION =============== #

    def initialize_params(self):
        # 初始化自己的所有层参数
        if self.is_layers_initialized:
            # 已初始化过，进行警告
            self.recorder.warning("检测到可能的重复参数初始化")
        for layer in self.layers:
            if isinstance(layer, ParamLayer):
                self.init.layer_init(layer)
        self.is_saving_newest = False
        self.is_layers_initialized = True


    def update_graph(self):
        # 调用 Graph 构造计算图
        self.graph._build()
        self.is_graph_newest = True


    def check_data_shape(self):
        if (self.data.shape() == self.input_layer.input_shape):
            self.is_data_shape_checked = True
        else:
            self.recorder.warning("数据输入端口尺寸不正确！")


    def split_dataset(self, training_set_ratio: float):
        # 拆分数据集（训练/测试）
        self.data._split(training_set_ratio)
        self.is_dataset_initialized = True


    def initialize_all(self, training_set_ratio: float):
        self.check_data_shape()
        self.initialize_params()
        self.update_graph()
        self.split_dataset(training_set_ratio)

# =============== SAVE & LOAD =============== #

    def save_params(self, path: str | None = None):
        # 存储参数和超参数
        if self.saving._save(path=path):
            self.is_saving_newest = True
            self.recorder.saying("已保存参数")
        else:
            self.recorder.warning("保存未成功")


    def load_params(self, path: str):
        if self.saving._load(path = path):
            self.is_layers_initialized = True
            self.is_saving_newest = True
            self.recorder.saying("已从文件加载参数")
        else:
            self.recorder.warning("参数加载未成功")

    def save_log(self, path: str | None = None):
        # 存储日志
        if self.recorder._save(path = path):
            self.recorder.saying("已保存日志")
        else:
            self.recorder.warning("日志保存未成功")        

# =============== RUNNING =============== #

    def start_run(self) -> None:
        if not self.is_layers_initialized:
            self.recorder.warning("运行开始前层可能未初始化！")
        if not self.is_graph_newest:
            self.recorder.warning("计算图可能未更新或初始化！")
        if not self.is_data_shape_checked:
            self.recorder.warning("输入尺寸未检查！")
        if not self.is_dataset_initialized:
            self.recorder.warning("数据集可能未初始化！")
        self.recorder._startrun()
        self.optim._startrun()
        self.hyperoptim._startrun()
        self.is_running = True

    def end_run(self) -> None:
        self.optim._endrun()
        self.hyperoptim._endrun()
        self.recorder._endrun()
        self.is_running = False

    def train(self, supervised: bool = True, report_level: int = 0, ignore_layers: list[Layer] = []):
            assert self.is_running, "模型未启动"
            batchsize = self.hyperoptim.params.batchsize
            learning_rate = self.hyperoptim.params.learning_rate
            # 数据生成
            data, real = self.data.generate(batchsize, training = True, supervised = supervised)
            # 前向传播
            output, loss = self.graph._forward(data, real)
            # 如果有真值且有学习率，后向传播并且优化
            if (learning_rate != 0 and supervised):
                grad_params = self.graph._grad(collect_grad_params = True)
                self.optim.optimize(grad_params, learning_rate, ignore_layers) # type: ignore
            # 报告
            if report_level == 0:
                self.recorder.train_record(level = 0)
            elif report_level == 1:
                self.recorder.train_record(level = 1, loss = loss, learning_rate = learning_rate)
            elif report_level == 2:
                self.recorder.train_record(level = 2, loss = loss, learning_rate = learning_rate)
            elif report_level == 3:
                self.recorder.train_record(level = 3, loss = loss, learning_rate = learning_rate, data = data, real = real, output = output)

    def test(self, supervised: bool = True, report_level: int = 1):
            assert self.is_running, "模型未启动"
            batchsize = self.hyperoptim.params.batchsize
            # 数据生成
            data, real = self.data.generate(batchsize, training = False, supervised = supervised)
            # 前向传播
            output, loss = self.graph._forward(data, real)
            # 报告
            if report_level == 0:
                self.recorder.test_record(level = 0)
            elif report_level == 1:
                self.recorder.test_record(level = 1, loss = loss)
            elif report_level == 2:
                self.recorder.test_record(level = 2, loss = loss)
            elif report_level == 3:
                self.recorder.test_record(level = 3, loss = loss, data = data, real = real, output = output)

    def hyper_optimize(self) -> None:
        self.hyperoptim._optimize()