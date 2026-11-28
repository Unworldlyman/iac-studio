import tensorflow as tf

from src.cnn.utils.mixed_operations_3d import MixedOp3D
from src.cnn.utils.operations.consts import Genotype
from src.cnn.utils.operations.modules_3d import DARTS_OPS_3D, PointwiseConv3D


class BaseCell3D:
    def __init__(self, num_filters, name, bottleneck_divisor=1, output_filters=None):
        self.name = name
        self.num_filters = num_filters
        self.bottleneck_divisor = max(1, int(bottleneck_divisor))
        self.output_filters = int(output_filters) if output_filters is not None else self.num_filters * 4
        self._init_preprocessing_ops()
        self._init_main_ops()

    def _bottleneck_filters(self):
        return max(1, self.num_filters // self.bottleneck_divisor)

    def _init_preprocessing_ops(self):
        inner_filters = self._bottleneck_filters()
        self.preprocessing_module_in_0 = PointwiseConv3D(
            num_filters=inner_filters,
            is_normalization=True,
            name=self.name + "_conv_1",
        )
        self.preprocessing_module_in_1 = PointwiseConv3D(
            num_filters=inner_filters,
            is_normalization=True,
            name=self.name + "_conv_2",
        )
        self.postprocessing_module = PointwiseConv3D(
            num_filters=self.output_filters,
            is_normalization=True,
            name=self.name + "_postprocessing",
        )

    def _init_main_ops(self):
        raise NotImplementedError


class AdapterOnlyCell3D(BaseCell3D):
    """IAC ablation retaining only the shared pointwise fusion modules."""

    def _init_main_ops(self):
        pass

    def __call__(self, inputs, *args, **kwargs):
        input_0, input_1 = inputs
        output = tf.keras.layers.Concatenate(
            axis=-1,
            name=self.name + "_concatenate",
        )([
            self.preprocessing_module_in_0(input_0),
            self.preprocessing_module_in_1(input_1),
        ])
        return self.postprocessing_module(output)


class GeneratedCell3D(BaseCell3D):
    def __init__(self, num_filters, genotype, name=None, bottleneck_divisor=1, output_filters=None):
        self.genotype = genotype
        super().__init__(
            num_filters=num_filters,
            name=name,
            bottleneck_divisor=bottleneck_divisor,
            output_filters=output_filters,
        )

    def _get_ops_definition(self):
        genotype = eval(self.genotype)
        op_names, nodes, indices = zip(*genotype.normal)
        return op_names, nodes, indices, genotype.normal_concat

    def _init_main_ops(self):
        op_names, nodes, indices, concat = self._get_ops_definition()
        self._concat = concat
        self.ops = {}
        node_edges = [0, 2, 3, 4]
        for key, name, idx in zip(nodes, op_names, indices):
            op = DARTS_OPS_3D[name](
                num_filters=self._bottleneck_filters(),
                stride=1,
                name=self.name + '_' + str(idx + sum(node_edges[:key + 1])) + '_' + name,
            )
            self.ops.setdefault(str(key), []).append((op, idx))

    def __call__(self, inputs, *args, **kwargs):
        input_0, input_1 = inputs
        states = [
            self.preprocessing_module_in_0(input_0),
            self.preprocessing_module_in_1(input_1),
        ]
        for key, values in self.ops.items():
            node_features = [op(states[index]) for op, index in values]
            states.append(tf.keras.layers.Add()(node_features))
        output = tf.keras.layers.Concatenate(axis=-1)([states[i] for i in self._concat])
        return self.postprocessing_module(output)


class Cell3D(BaseCell3D):
    def __init__(self, num_nodes, num_reduction_nodes, num_filters, name=None, bottleneck_divisor=1, output_filters=None):
        self.ops = []
        self.num_nodes = num_nodes
        self.num_reduction_nodes = num_reduction_nodes
        super().__init__(
            num_filters=num_filters,
            name=name,
            bottleneck_divisor=bottleneck_divisor,
            output_filters=output_filters,
        )

    def _init_main_ops(self):
        offset = 0
        tmp = 2
        for i in range(self.num_nodes):
            for j in range(2 + i):
                self.ops.append(MixedOp3D(
                    num_filters=self._bottleneck_filters(),
                    stride=1,
                    name=self.name + '_' + str(offset + j),
                ))
            offset += tmp
            tmp += 1

    def __call__(self, inputs, *args, **kwargs):
        input_0, input_1, alphas_weights, edge_weights = inputs
        states = [
            self.preprocessing_module_in_0(input_0),
            self.preprocessing_module_in_1(input_1),
        ]
        offset = 0
        for _ in range(self.num_nodes):
            state = tf.keras.layers.Add()([
                self.ops[offset + j]([h, alphas_weights[offset + j]]) * edge_weights[offset + j]
                for j, h in enumerate(states)
            ])
            offset += len(states)
            states.append(state)
        output = tf.keras.layers.Concatenate(axis=-1)(states[-self.num_reduction_nodes:])
        return self.postprocessing_module(output)
