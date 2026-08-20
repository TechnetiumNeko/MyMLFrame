from __future__ import annotations
from MyMLFrame.core.utils import *
from MyMLFrame.core.layer import ParamLayer
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from MyMLFrame.core.model import Model, Connection
    from MyMLFrame.core.layer import Layer
from MyMLFrame.core.graph.struct import ForwardRule, BackwardRule
from collections import deque



class Graph:
    def __init__(self, model: Model) -> None:
        self.model = model
        self.forward_data: list[arr] = [] # 运行时的前向数据
        self.forward_rules: list[ForwardRule] = [] # 前向规则
        self.grad_data: list[arr] = [] # 运行时的后向数据
        self.grad_rules: list[BackwardRule] = [] # 后向规则
        self.forward_output_index: int = -1 # 加快输出速度
        self.max_forward_index: int = -1
        self.max_grad_index: int = -1

    def _clear(self) -> None:
        self.forward_data.clear()
        self.forward_rules.clear()
        self.grad_data.clear()
        self.grad_rules.clear()
        self.forward_output_index = -1
        self.max_forward_index = -1
        self.max_grad_index = -1   

    def _build(self) -> None:
        '''
        构造计算图，直接给出前向和反向的计算顺序和规则
        '''
        self._clear()

        # 先扫描所有 connections，制作出 layer=inp_conns 和 layer=oup_conns 字典，且按照 port 序排序
        # 由于模型约定，这里的 inp_conns[input_layer], oup_conns[loss_layer] 最后均为 []
        inp_conns: dict[Layer, list[Connection]] = dict((layer, []) for layer in self.model.layers)
        oup_conns: dict[Layer, list[Connection]] = dict((layer, []) for layer in self.model.layers)
        for conn in self.model.connections:
            inp_conns[conn.layer_to].append(conn)
            oup_conns[conn.layer_from].append(conn)
        for conns in inp_conns.values():
            conns.sort(key = lambda x: x.port_to)
        for conns in oup_conns.values():
            conns.sort(key = lambda x: x.port_from)

        # 前向传播：
        # 1. 给每个计算出的数据分配一个列表里的位置（计算时加到末尾）
        # 2. 构造一计算顺序表，每一步都是一 ForwardRule
        # 搜索算法：将所有待选层加入到列表，持续扫描前驱是否满足，如果满足则计算层，将层删除，并将其后驱加入到列表。层数的数量级很小，基本无需优化，能跑就行
        # 如果 model.layers 里面有与 input_layer 分离 (graphically) 的层，不会导致搜索崩溃，它会被忽略。但是如果成环，该算法将一直运行下去无法终止。正常使用中不会出现这种情况，先不管
        conn_to_index: dict[Connection, int] = {}
        index_to_distribute: int = 1 # 第一个会变成 2，0 留给输入,1 留给 loss
        to_explore: deque[Layer] = deque([self.model.input_layer])
        processed_layer: set[Layer] = set()
        while(to_explore):
            layer = to_explore.popleft()
            if all((conn in conn_to_index) for conn in inp_conns[layer]):
                port_now: int = -2
                for conn in oup_conns[layer]:
                    if conn.layer_to not in processed_layer:
                        to_explore.append(conn.layer_to)
                        processed_layer.add(conn.layer_to)
                    if conn.port_from != port_now:
                        port_now = conn.port_from
                        index_to_distribute += 1
                    conn_to_index[conn] = index_to_distribute

                source_index: tuple[int, ...] = tuple(dict.fromkeys(conn_to_index[conn] for conn in inp_conns[layer]))
                destination_index = tuple(dict.fromkeys(conn_to_index[conn] for conn in oup_conns[layer]))
                rule = ForwardRule(lst = self.forward_data, layer = layer, source = source_index, destination = destination_index)
                self.forward_rules.append(rule)
                if layer is self.model.loss_layer:
                    rule.destination = (1,)   # loss 无输出连接，手动固定输出到槽位 1
                if layer is self.model.output_layer:
                    self.forward_output_index = source_index[0] # 按约定，输出是单输入恒等层，所以这样可以
            else:
                to_explore.append(layer)
        self.forward_rules[0].source = (0,) # 手动修改输入层
        
        self.max_forward_index = index_to_distribute

        # 后向传播：类似的，不同在于，如果是一输出被多个输入使用的情况，几处的数据并不一样：对输出的梯度是对这些输入的梯度之和。所以，我的 source_index 得是两层 tuple，外层拼接，内层相加。相加后的数据在运行时计算完就丢掉，不占用 index。由此，connection 和 index 这时候是一一对应的。
        # 这里和前向的 source 和 destination 方向相反
        conn_to_index: dict[Connection, int] = {}
        index_to_distribute: int = 0 # 第一个会变成 1，0 留给 grad_loss 输入（虽然约定没用，但是暂时备用）
        to_explore: deque[Layer] = deque([self.model.loss_layer])
        processed_layer: set[Layer] = set()
        while(to_explore):
            layer = to_explore.popleft()
            if all((conn in conn_to_index) for conn in oup_conns[layer]):
                for conn in inp_conns[layer]:
                    if conn.layer_from not in processed_layer:
                        to_explore.append(conn.layer_from)
                        processed_layer.add(conn.layer_from)
                    index_to_distribute += 1
                    conn_to_index[conn] = index_to_distribute

                # 构造双层的 source_index_dual
                source_groups: list[tuple[int, ...]] = []
                port_now: int = -2
                group: list[int] = []
                for conn in oup_conns[layer]: # 已按 port_from 排序
                    if conn.port_from != port_now:
                        if group:
                            source_groups.append(tuple(group))
                            group = []
                        port_now = conn.port_from
                    group.append(conn_to_index[conn])
                if group:
                    source_groups.append(tuple(group))

                source_index_dual: tuple[tuple[int, ...], ...] = tuple(source_groups)
                destination_index = tuple(conn_to_index[conn] for conn in inp_conns[layer])
                rule = BackwardRule(lst = self.grad_data, layer = layer, source = source_index_dual, destination = destination_index)
                self.grad_rules.append(rule)
            else:
                to_explore.append(layer)
        self.grad_rules[0].source = ((0,),)
        self.max_grad_index = index_to_distribute


    def _forward(self, input: arr, real: arr | None = None, save_data: bool = False) -> tuple[arr, arr] | tuple[arr, None]:
        '''
        单次按图 forward，返回 (output, loss)。仅调用，由 model 管理使用。
        '''
        self.forward_data = [None] * (self.max_forward_index + 1) # type: ignore
        self.forward_data[0] = input
        if real is None:
            rules = self.forward_rules[0:-1] # 如果没有 real，跳过 loss 计算，此时不应进行反向传播
        else:
            self.model.loss_layer.setreal(real)
            rules = self.forward_rules

        for rule in rules:
            if len(rule.source) == 1:
                inp = self.forward_data[rule.source[0]]
            else: 
                inp = tuple(self.forward_data[i] for i in rule.source)

            oup = rule.layer.forward(inp)
            if len(rule.destination) == 1:
                self.forward_data[rule.destination[0]] = oup # type: ignore
            else:
                for i in range(len(rule.destination)):
                    self.forward_data[rule.destination[i]] = oup[i]  # type: ignore  

        to_return_output = self.forward_data[self.forward_output_index].copy()
        to_return_loss = self.forward_data[1].copy() if real is not None else None
        if not save_data:
            self.forward_data.clear()
        return (to_return_output, to_return_loss) # type: ignore


    def _grad(self, collect_grad_params: bool = False, post_real: arr | None = None, save_data: bool = False) -> None | dict[Layer, dict[str, arr]]:
        '''
        单次按图 backward，支持此时重设 real。不管安全性只管跑。可选返回参数梯度字典
        '''
        if post_real is not None:
            self.model.loss_layer.setreal(post_real)
        self.grad_data = [None] * (self.max_grad_index + 1) # type: ignore
        self.grad_data[0] = np.array(1.0)
        if collect_grad_params:
            grad_params: dict[Layer, dict[str, arr]] = {}

        # 由于最先层固定是 input 所以不会出现有参数的层没执行的情况
        for rule in self.grad_rules:
            if len(rule.source) == 1:
                grad_inp = np.add.reduce([self.grad_data[i] for i in rule.source[0]])
            else:
                grad_inp = tuple(np.add.reduce([self.grad_data[i] for i in j]) for j in rule.source)

            oup = rule.layer.grad(grad_inp)
            if (collect_grad_params and isinstance(rule.layer, ParamLayer)):
                grad_params[rule.layer] = rule.layer.grad_params(grad_inp) # type: ignore

            if len(rule.destination) == 1:
                self.grad_data[rule.destination[0]] = oup # type: ignore
            else:
                for i in range(len(rule.destination)):
                    self.grad_data[rule.destination[i]] = oup[i]  # type: ignore  
        if not save_data:
            self.grad_data.clear()
        if collect_grad_params:
            return grad_params # type: ignore