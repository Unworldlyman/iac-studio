import abc
import heapq
import tensorflow as tf

from collections import defaultdict

from src.cnn.utils.mixed_operations import MixedOp
from src.cnn.utils.operations.consts import *
from src.cnn.utils.operations import consts as _consts  # iacstudio
from src.cnn.utils.operations.modules import DARTS_OPS, Convolution2D

# NUM_FILTERS_CELL = 16

class BaseCell():
    def __init__(self, num_filters, name, **kwargs):
        #super(BaseCell, self).__init__(name=name, **kwargs)
        self.name = name
        self.num_filters = num_filters

        self._init_preprocessing_ops()
        self._init_main_ops()

    def _inner_filters(self):
        # iacstudio: inner width of the cell (input adapters and operations); upstream num_filters // 4
        m = getattr(_consts, 'CELL_WIDTH_MULTIPLIER_2D', 1)
        return self.num_filters // 4 if m == 1 else max(1, int(round(self.num_filters * m / 4)))

    """
    def build(self, input_shape):
        super(BaseCell, self).build(input_shape)
        self._init_preprocessing_ops()
        self._init_main_ops()
    """

    def _init_preprocessing_ops(self):
        self.preprocessing_module_in_0 = Convolution2D(
            num_filters=self._inner_filters(),  # iacstudio: was self.num_filters // 4
            kernel_size=1,
            stride=1,
            padding='valid',
            affine=False,
            is_normalization=True,
            name=self.name + "_conv_1"
        )
        self.preprocessing_module_in_1 = Convolution2D(
            num_filters=self._inner_filters(),  # iacstudio: was self.num_filters // 4
            kernel_size=1,
            stride=1,
            padding='valid',
            affine=False,
            is_normalization=True,
            name=self.name + "_conv_2"
        )
        self.postprocessing_module = Convolution2D(
            num_filters=self.num_filters * 4,
            kernel_size=1,
            stride=1,
            padding='valid',
            affine=False,
            is_normalization=True,
            name=self.name + "_postprocessing"
        )

    @abc.abstractmethod
    def _init_main_ops(self):
        pass


class GeneratedCell(BaseCell):
    def __init__(self, num_filters, genotype, name=None, **kwargs):
        self.genotype = genotype
        super(GeneratedCell, self).__init__(num_filters=num_filters, name=name, **kwargs)
        self._init_main_ops()
        """
        self.conv = tf.keras.layers.Conv2D(
            filters=num_filters * 3,
            kernel_size=1,
            strides=1,
            padding='same',
            activation='relu',
            use_bias=False,
            name='{0}_conv'.format(name)
        )
        """

    def _get_ops_definition(self):
        """
        _genotype = eval(self.genotype)
        op_names, indices = zip(*_genotype.normal)
        concat = _genotype.normal_concat
        return op_names, indices, concat
        """
        _genotype = eval(self.genotype)
        op_names, nodes, indices = zip(*_genotype.normal)
        concat = _genotype.normal_concat
        return op_names, nodes, indices, concat

    def _init_main_ops(self):
        """
        op_names, _, indices, concat = self._get_ops_definition()
        self._ops = []
        self._steps = len(op_names) // 2
        self._concat = concat
        self._indices = indices

        offset = 0
        tmp = 2
        for name, index in zip(op_names, indices):
            self._ops.append(DARTS_OPS[name](
                num_filters=self.num_filters,
                stride=1,
                name=self.name + '_' + str(offset + index)
            ))
            offset += tmp
            tmp += 1
        """

        op_names, nodes, indices, concat = self._get_ops_definition()
        self._concat = concat
        self.ops = {}
        self.ops_list = []
        nodes_edges = [0, 2, 3, 4]
        for key, name, idx in zip(nodes, op_names, indices):
            op = DARTS_OPS[name](
                num_filters=self._inner_filters(),  # iacstudio: was self.num_filters // 4
                stride=1,
                name=self.name + '_' + str(idx + sum(nodes_edges[:key+1])) + '_' + name
            )
            key = str(key)
            self.ops_list.append(op)
            if key in self.ops:
                self.ops[key].append((op, idx))
            else:
                self.ops[key] = list([(op, idx), ])

    def __call__(self, inputs, *args, **kwargs):
        input_0, input_1 = inputs
        state_in_0 = self.preprocessing_module_in_0(input_0)
        state_in_1 = self.preprocessing_module_in_1(input_1)

        states = [state_in_0, state_in_1, ]
        for key, values in self.ops.items():
            node_features = []
            for (op, index) in values:
                node_features.append(op(states[index]))
            s = tf.keras.layers.Add()(node_features)
            states.append(s)

        output = tf.keras.layers.Concatenate(axis=-1)([states[i] for i in self._concat])
        output = self.postprocessing_module(output)
        return output


class ResidualAttentionUNetGateCell(BaseCell):
    def __init__(self, num_filters, name=None, **kwargs):
        super(ResidualAttentionUNetGateCell, self).__init__(num_filters=num_filters, name=name + "_res", **kwargs)
        self._init_main_ops()

    def _init_main_ops(self):
        self.gap_high = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name=self.name + '_high_gap')
        self.conv_1 = tf.keras.Sequential([
            tf.keras.layers.Conv2D(self.num_filters, 1, padding='same', name=self.name + '_high_conv'),
            tf.keras.layers.BatchNormalization(name=self.name + '_high_bn'),
            tf.keras.layers.ReLU(name=self.name + '_high_relu')
        ])

        self.gap_low = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name=self.name + '_low_gap')
        self.conv_2 = tf.keras.Sequential([
            tf.keras.layers.Conv2D(self.num_filters, 1, padding='same', name=self.name + '_low_conv'),
            tf.keras.layers.BatchNormalization(name=self.name + '_low_bn'),
            tf.keras.layers.ReLU(name=self.name + '_low_relu')
        ])

        self.conv_3 = tf.keras.Sequential([
            tf.keras.layers.Conv2D(self.num_filters, 1, padding='same', name=self.name + '_combine_conv'),
            tf.keras.layers.Softmax(axis=-1, name=self.name + '_combine_softmax')
        ])

        self.conv_4 = tf.keras.Sequential([
            tf.keras.layers.Conv2D(self.num_filters, 1, padding='same', name=self.name + '_skip_low_conv'),
            tf.keras.layers.BatchNormalization(name=self.name + '_skip_low_bn'),
            tf.keras.layers.ReLU(name=self.name + '_relu')
        ])

        self.conv_0 = tf.keras.layers.Conv2D(self.num_filters, 1, padding='same', name=self.name + '_dim_reduction')

    def __call__(self, inputs, *args, **kwargs):
        # input_0 decoder (high-level features), input_1 skip (low-level features)
        input_0, input_1 = inputs
        input_0 = self.conv_0(input_0)

        mid_high = self.gap_high(input_0)
        weight_high = self.conv_1(mid_high)

        mid_low = self.gap_low(input_1)
        weight_low = self.conv_2(mid_low)

        weight = self.conv_3(weight_low + weight_high)
        low = self.conv_4(input_1)

        return low * weight + input_0


class AttentionUNetGateCell(BaseCell):
    def __init__(self, num_filters, name=None, **kwargs):
        super(AttentionUNetGateCell, self).__init__(num_filters=num_filters, name=name + "_att", **kwargs)
        self._init_main_ops()

    def _init_main_ops(self):
        self.conv_psi = tf.keras.layers.Conv2D(
            filters=1,
            kernel_size=1,
            strides=1,
            padding='same',
            use_bias=False,
            name=self.name + "_conv_psi"
        )
        self.add = tf.keras.layers.Add(name=self.name + '_add')
        self.relu = tf.keras.layers.ReLU(name=self.name + '_relu')
        self.sigmoid = tf.keras.layers.Activation(activation='sigmoid', name=self.name + 'activation')
        self.multiply = tf.keras.layers.Multiply(name=self.name + '_multiply')

        # Setting dimension to fit weights for model without this cell.
        """
        self.conv_out = tf.keras.layers.Conv2D(
            filters=self.num_filters * 3,
            kernel_size=1,
            strides=1,
            padding='same',
            use_bias=False,
            name=self.name + "_conv_out"
        )
        """

    def __call__(self, inputs, *args, **kwargs):
        input_0, input_1 = inputs
        g = self.preprocessing_module_in_0(input_0)
        x = self.preprocessing_module_in_1(input_1)

        psi = self.add([g, x])
        psi = self.relu(psi)
        psi = self.conv_psi(psi)
        psi = self.sigmoid(psi)

        output = self.multiply([input_1, psi])

        return output


class RandomCell:
    def __init__(self, num_nodes, num_reduction_nodes):
        self.num_nodes = num_nodes
        self.num_reduction_nodes = num_reduction_nodes
        self._init_main_ops()

    def _init_main_ops(self):
        import random
        self.ops = [
            (random.choice(list(DARTS_OPS.keys())), 0),
            (random.choice(list(DARTS_OPS.keys())), 1),
        ]
        for i in range(1, self.num_nodes):
            _indices = sorted(random.sample(list(range(0, 2 + i)), 2))
            for idx in _indices:
                op = random.choice(list(DARTS_OPS.keys()))
                if op == 'none':
                    continue
                self.ops.append((op, idx))

    def get_cell_genotype(self):
        result = range(self.num_nodes - self.num_reduction_nodes + 2, self.num_nodes + 2)
        return Genotype(normal=self.ops, normal_concat=result)


class DAGCell(BaseCell):
    def __init__(self, num_nodes, num_reduction_nodes, num_filters, genotype, name=None, **kwargs):
        self.num_nodes = num_nodes
        self.genotype = genotype
        self.num_reduction_nodes = num_reduction_nodes
        super(DAGCell, self).__init__(num_filters=num_filters, name=name, **kwargs)

    def _get_ops_definition(self):
        _genotype = eval(self.genotype)
        op_names, nodes, indices = zip(*_genotype.normal)
        concat = _genotype.normal_concat
        return op_names, nodes, indices, concat

    def _init_main_ops(self):
        op_names, nodes, indices, concat = self._get_ops_definition()
        self._concat = concat
        self.ops = {}
        for key, _, idx in zip(nodes, op_names, indices):
            key = str(key)
            op = MixedOp(
                num_filters=self.num_filters,
                stride=1,
                name=self.name + '_' + key + '_' + str(idx)
            )
            if key in self.ops:
                self.ops[key].append((op, idx))
            else:
                self.ops[key] = list([(op, idx), ])

    def call(self, inputs, *args, **kwargs):
        input_0, input_1, alphas_weights = inputs
        state_in_0 = self.preprocessing_module_in_0(input_0)
        state_in_1 = self.preprocessing_module_in_1(input_1)
        states = [state_in_0, state_in_1, ]
        edge_id = 0
        for key, values in self.ops.items():
            node_features = []
            for (op, index) in values:
                node_features.append(op([states[index], alphas_weights[edge_id]]))
                edge_id += 1
            s = tf.add_n(node_features)
            states.append(s)

        output = tf.concat([states[i] for i in self._concat], axis=-1)
        return output


class Cell(BaseCell):
    def __init__(self, num_nodes, num_reduction_nodes, num_filters, name=None, **kwargs):
        self.ops = []
        self.num_nodes = num_nodes
        self.num_reduction_nodes = num_reduction_nodes
        super(Cell, self).__init__(num_filters=num_filters, name=name, **kwargs)
        """
        self.conv = tf.keras.layers.Conv2D(
            filters=num_filters * 3,
            kernel_size=1,
            strides=1,
            padding='same',
            activation='relu',
            use_bias=False,
            name='{0}_conv'.format(name)
        )
        """

    def _init_main_ops(self):
        offset = 0
        tmp = 2
        for i in range(self.num_nodes):
            for j in range(2 + i):
                self.ops.append(MixedOp(
                    num_filters=self._inner_filters(),  # iacstudio: was self.num_filters // 4
                    stride=1,
                    name=self.name + '_' + str(offset + j)
                ))
            offset += tmp
            tmp += 1

    def __call__(self, inputs, *args, **kwargs):
        input_0, input_1, alphas_weights, edge_weights = inputs
        state_in_0 = self.preprocessing_module_in_0(input_0)
        state_in_1 = self.preprocessing_module_in_1(input_1)
        offset = 0
        states = [state_in_0, state_in_1, ]
        for i in range(self.num_nodes):
            s = tf.keras.layers.Add()(
                [self.ops[offset + j]([h, alphas_weights[offset + j]]) * edge_weights[offset + j] for j, h
                 in
                 enumerate(states)])
            offset += len(states)
            states.append(s)

        features = tf.keras.layers.Concatenate(axis=-1)(states[-self.num_reduction_nodes:])
        features = self.postprocessing_module(features)
        return features


class WeightedGeneratedCell(BaseCell):
    def __init__(self, num_filters, genotype, name=None, **kwargs):
        self.genotype = genotype
        self.threshold = 0.2
        super(WeightedGeneratedCell, self).__init__(num_filters=num_filters, name=name, **kwargs)

    def _get_ops_definition(self):
        _genotype = eval(self.genotype)
        op_names, nodes, indices, betas, alphas, accumulate_weights = zip(*_genotype.normal)
        concat = _genotype.normal_concat
        return op_names, nodes, indices, betas, alphas, accumulate_weights, concat

    def _parse(self, op_names, nodes, indices, betas, alphas):
        grouped_data = self._group_data(nodes, indices, op_names, betas, alphas)
        self._process_grouped_data(grouped_data)

    def _group_data(self, nodes, indices, op_names, betas, alphas):
        grouped_data = defaultdict(lambda: defaultdict(list))
        for node_idx, input_nodes, operation, beta, alpha in zip(nodes, indices, op_names, betas, alphas):
            heapq.heappush(grouped_data[node_idx][beta], (-alpha, beta, alpha, input_nodes, operation))
        return grouped_data

    def _process_grouped_data(self, grouped_data):
        self.ops = {}
        for node_id, betas in grouped_data.items():
            self.ops[node_id] = self._process_betas(node_id, betas)

    def _process_betas(self, node_id, betas):
        processed = []
        for _, ops in sorted(betas.items(), key=lambda x: x[0], reverse=True)[:2]:
            processed.extend(self._process_ops(node_id, ops))
        return processed

    def _process_ops(self, node_id, ops):
        processed_ops = []
        while ops:
            alpha, _, _, input_node, operation = heapq.heappop(ops)
            alpha = -alpha
            if not processed_ops or alpha > self.threshold:
                processed_ops.append((
                    DARTS_OPS[operation](
                        num_filters=self.num_filters,
                        stride=1,
                        name=self.name + '_' + str(node_id) + '_' + str(input_node)
                    ),
                    input_node,
                    alpha
                ))
            else:
                break
        return processed_ops

    @staticmethod
    def _parse_data(op_names, nodes, indices, betas, alphas, threshold=0.2):
        grouped_data = defaultdict(lambda: defaultdict(list))
        for node_idx, input_nodes, operation, beta, alpha in zip(nodes, indices, op_names, betas, alphas):
            heapq.heappush(grouped_data[node_idx][beta], (-alpha, beta, alpha, input_nodes, operation))
        result = []
        for idx, betas in grouped_data.items():
            for beta, ops in sorted(betas.items(), key=lambda x: x[0], reverse=True)[:2]:
                alpha, _, _, input_nodes, operation = heapq.heappop(ops)
                alpha = -alpha
                result.append((beta, alpha, input_nodes, operation))
                while ops:
                    alpha, _, _, input_nodes, operation = heapq.heappop(ops)
                    alpha = -alpha
                    if alpha > threshold:
                        result.append((beta, alpha, idx, input_nodes, operation))
                    else:
                        break
        return result

    def _init_main_ops(self):
        op_names, nodes, indices, betas, alphas, accumulate_weights, self._concat = self._get_ops_definition()
        self._parse(op_names, nodes, indices, betas, alphas)

    def call(self, inputs, *args, **kwargs):
        input_0, input_1 = inputs
        state_in_0 = self.preprocessing_module_in_0(input_0)
        state_in_1 = self.preprocessing_module_in_1(input_1)

        states = [state_in_0, state_in_1, ]
        for _, values in self.ops.items():
            node_features = []
            for (op, index, alpha) in values:
                node_features.append(op(states[index]) * alpha)
            s = tf.add_n(node_features)
            states.append(s)

        output = tf.concat([states[i] for i in self._concat], axis=-1)
        return output
