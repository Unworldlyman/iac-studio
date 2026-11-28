import io
import h5py
import abc

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import tensorflow as tf

from PIL import Image

from src.cnn.utils.cell import (Cell, DAGCell, GeneratedCell, AttentionUNetGateCell, ResidualAttentionUNetGateCell,
                                WeightedGeneratedCell)
from src.cnn.utils.unet.model import BaseUNet
from src.cnn.utils.operations.modules import SplitSoftmax, StrengthOpWeightLayer, CustomMaskedSoftmax
from src.cnn.utils.operations.consts import PRIMITIVES, CELL_OP_THRESHOLD, Genotype, CHANNEL_PROPORTION_COEFFICIENT
from src.cnn.utils.operations import consts as _consts  # iacstudio


def _no_cell_level(backbone_name, i, n):  # iacstudio
    """True for the NO_CELL_TOP_LEVELS_2D highest-resolution skip levels of the 2D nnU-Net (decoder order: deepest
    first); these keep the plain concatenation. 0 (default) = a cell on every level, as the reference code."""
    k = int(getattr(_consts, 'NO_CELL_TOP_LEVELS_2D', 0) or 0)
    return backbone_name == 'nnunet' and i >= n - k

from src.cnn.utils.nnunet.base_model import nnUnet


def _is_cell_name(name):  # iacstudio
    return any(t in (name or "") for t in ("cell", "alphas", "betas"))


def freeze_all_but_cells(layer):  # iacstudio
    """Make every layer that holds no cell / architecture weight non-trainable; layers containing cells are descended."""
    if not _is_cell_name(layer.name) and not any(_is_cell_name(getattr(w, "path", w.name)) for w in layer.weights):
        layer.trainable = False
        return
    for sub in list(getattr(layer, "_layers", None) or getattr(layer, "layers", None) or []):
        if sub is not layer:
            freeze_all_but_cells(sub)


class BaseNetwork:
    def __init__(self, input_shape=(32, 32, 3), num_filters_list=None, num_classes=4, encoder_block_size=2,
                 decoder_block_size=2, activation='relu', output_activation='softmax', batch_normalization=True,
                 pool_method='max', unpool_method='bilinear', backbone_name=None, weights='imagenet',
                 freeze_backbone=True, freeze_bn=True, pass_cells=True, avg_input=True, name="network", init_cells=True,
                 no_betas=False, nested_u_net=False):
        """
        Create a network for architecture search algorithm for symbiosis cells in U-Net models.

        Args:
            input_shape:        The shape of network input e.g. `(240, 240, 4)`.

            *For other arguments, see BaseUNet specification (`src.cnn.utils.unet.model.BaseUNet`).*
        """

        if backbone_name and not avg_input and input_shape[-1] != 3 and weights == 'imagenet':
            raise ValueError('If you want to use some backbone and `imagenet` weights then the number of channels '
                             'must be 3, inputs_size=(*, *, 3).')
        self.name = name
        self.input_shape = input_shape
        self.num_filters_list = num_filters_list
        self.backbone_name = backbone_name
        self.pass_cells = pass_cells
        self.init_cells = init_cells

        self.cells = None
        self.inputs = tf.keras.Input(input_shape, name=self.name + "_input_image")
        if self.init_cells:
            self._init_cells_ops()

        if self.backbone_name == 'nnunet':
            self.u_net = nnUnet(
                num_classes=num_classes,
                num_filters_list=(32, 64, 128, 256, 512, 512),
                strides=(1, 2, 2, 2, 2, 2),
                kernel_size=(3, 3, 3, 3, 3, 3),
                n_conv_per_stage=(2, 2, 2, 2, 2, 2),
                n_conv_per_stage_decoder=(2, 2, 2, 2, 2),
                name="{0}_nn_unet".format(self.name),
                cells=self.cells if self.pass_cells else None
            )
        else:
            self.u_net = BaseUNet(
                num_filters_list=self.num_filters_list,
                num_classes=num_classes,
                encoder_block_size=encoder_block_size,
                decoder_block_size=decoder_block_size,
                activation=activation,
                output_activation=output_activation,
                batch_normalization=batch_normalization,
                pool_method=pool_method,
                unpool_method=unpool_method,
                backbone_name=backbone_name,
                weights=weights,
                freeze_backbone=freeze_backbone,
                freeze_bn=freeze_bn,
                name="{0}_unet".format(self.name),
                cells=self.cells if self.pass_cells else None,
                no_betas=no_betas,
                nested_u_net=nested_u_net
            )
        self.model = self._build_model() if self.pass_cells else self._build_model_without_cells()

    @abc.abstractmethod
    def _init_cells_ops(self):
        pass

    @abc.abstractmethod
    def _build_model(self) -> tf.keras.models.Model:
        pass

    @abc.abstractmethod
    def _build_model_without_cells(self) -> tf.keras.models.Model:
        pass


class GeneratedNetwork(BaseNetwork):
    def __init__(self, input_shape=(240, 240, 4), num_filters_list=None, num_classes=4, cells_genotype=None,
                 encoder_block_size=2, decoder_block_size=2, activation='relu', output_activation='softmax',
                 batch_normalization=True, pool_method='max', unpool_method='bilinear', backbone_name=None,
                 weights='imagenet', freeze_backbone=True, freeze_bn=True, name="network", u_net_weights=None,
                 search_weights_path=None, ignore_cell_weights=False, nested_u_net=False, att_u_net_gate=False, res_att_u_net_gate=False,
                 weighted_cell=False, freeze_u_net=False, evaluation=False):
        self.u_net_weights_path = u_net_weights
        self.search_weights_path = search_weights_path
        self.cells_genotype = cells_genotype
        self.nested_u_net = nested_u_net
        self.att_u_net_gate = att_u_net_gate
        self.res_att_u_net_gate = res_att_u_net_gate
        self.weighted_cell = weighted_cell
        self.freeze_u_net = freeze_u_net
        self.evaluation = evaluation
        self.ignore_cell_weights = ignore_cell_weights
        u_net_weights_dict = {}
        if self.u_net_weights_path:
            if not self.evaluation:
                inputs = tf.keras.Input(input_shape, name=name + "_input_image")
                if backbone_name == 'nnunet':
                    source_u_net = nnUnet(
                        num_classes=num_classes,
                        num_filters_list=(32, 64, 128, 256, 512, 512),
                        strides=(1, 2, 2, 2, 2, 2),
                        kernel_size=(3, 3, 3, 3, 3, 3),
                        n_conv_per_stage=(2, 2, 2, 2, 2, 2),
                        n_conv_per_stage_decoder=(2, 2, 2, 2, 2),
                        name="{0}_nn_unet".format(name),
                        cells=None
                    )
                else:
                    source_u_net = BaseUNet(
                        num_filters_list=num_filters_list,
                        num_classes=num_classes,
                        encoder_block_size=encoder_block_size,
                        decoder_block_size=decoder_block_size,
                        activation=activation,
                        output_activation=output_activation,
                        batch_normalization=batch_normalization,
                        pool_method=pool_method,
                        unpool_method=unpool_method,
                        backbone_name=backbone_name,
                        weights=weights,
                        freeze_backbone=freeze_backbone,
                        freeze_bn=freeze_bn,
                        name="{0}_unet".format(name),
                        cells=None,
                        no_betas=False
                    )
                source_model = tf.keras.models.Model(
                    inputs=inputs,
                    outputs=source_u_net.get_model(inputs)
                )
                source_model.load_weights(self.u_net_weights_path, skip_mismatch=True)
                layers_names = [l.name for l in source_model.layers if len(l.trainable_weights)]
                for layer_name in layers_names:
                    layer_weights = source_model.get_layer(name=layer_name).get_weights()
                    u_net_weights_dict[layer_name] = layer_weights
                del source_model
                tf.keras.backend.clear_session()

        super(GeneratedNetwork, self).__init__(
            input_shape=input_shape,
            num_filters_list=num_filters_list,
            num_classes=num_classes,
            encoder_block_size=encoder_block_size,
            decoder_block_size=decoder_block_size,
            activation=activation,
            output_activation=output_activation,
            batch_normalization=batch_normalization,
            pool_method=pool_method,
            unpool_method=unpool_method,
            backbone_name=backbone_name,
            weights=weights,
            freeze_backbone=False,
            freeze_bn=freeze_bn,
            pass_cells=True,
            avg_input=True,
            name=name,
            init_cells=not self.nested_u_net,
            nested_u_net=self.nested_u_net
        )

        if self.search_weights_path:
            self.load_weights(self.search_weights_path)

        if self.u_net_weights_path:
            if not self.evaluation:
                for layer_name, weights in u_net_weights_dict.items():
                    self.model.get_layer(name=layer_name).set_weights(weights=weights)
            else:
                self.model.load_weights(self.u_net_weights_path, skip_mismatch=True)

        if self.freeze_u_net:
            # iacstudio: freeze every non-cell layer; only the cells (and alphas/betas) stay trainable, and the
            # BatchNormalization layers of the U-Net keep fixed statistics, as in network_3d.py.
            freeze_all_but_cells(self.model)

    def load_weights(self, filepath):
        with h5py.File(filepath, 'r') as f:
            for weight in self.model.weights:
                if self.ignore_cell_weights and 'cell' in weight.path:
                    continue
                try:
                    data = f[weight.path][()]
                    weight.assign(data)
                except KeyError:
                    print(f'Weight {weight.path} not found in file.')
                except ValueError as e:
                    if 'shape' in repr(e) and 'cell' in repr(e):
                        shape = tf.shape(weight)
                        c = 1
                        g = 1
                        if shape[2] > 1:
                            c = shape[2] // CHANNEL_PROPORTION_COEFFICIENT
                        if shape[3] > 1:
                            g = shape[3] // CHANNEL_PROPORTION_COEFFICIENT
                        weight[:, :, :c, :g].assign(data)
                    else:
                        print(e)


    def _init_cells_ops(self):
        self.cells = []
        if self.backbone_name == 'nnunet':
            num_filters_list = self.num_filters_list[:-1][::-1]
            num_filters_list = [n // 2 for n  in num_filters_list]
        else:
            num_filters_list = self.num_filters_list[1:-1][::-1]
        for i, filters in enumerate(num_filters_list):
            if _no_cell_level(self.backbone_name, i, len(num_filters_list)):  # iacstudio
                self.cells.append(None)
                continue
            if self.att_u_net_gate:
                _cell = AttentionUNetGateCell(
                    num_filters=filters,
                    name='{0}_cell_{1}'.format(self.name, i),
                )
            elif self.res_att_u_net_gate:
                _cell = ResidualAttentionUNetGateCell(
                    num_filters=filters,
                    name='{0}_cell_{1}'.format(self.name, i),
                )
            elif self.weighted_cell:
                _cell = WeightedGeneratedCell(
                    num_filters=filters,
                    genotype=self.cells_genotype,
                    name='{0}_cell_{1}'.format(self.name, i)
                )
            elif self.cells_genotype:
                _cell = GeneratedCell(
                    num_filters=filters,
                    genotype=self.cells_genotype,
                    name='{0}_cell_{1}'.format(self.name, i)
                )
            elif self.nested_u_net:
                pass
            self.cells.append((_cell, ))

    def _build_model(self) -> tf.keras.models.Model:
        return self._build_model_without_cells()

    def _build_model_without_cells(self) -> tf.keras.models.Model:
        return tf.keras.models.Model(
            inputs=self.inputs,
            outputs=self.u_net.get_model(self.inputs)
        )


class Network(BaseNetwork):
    def __init__(self, input_shape=(240, 240, 4),  num_filters_list=None, num_classes=4, num_nodes=4,
                 num_reduction_nodes=4, encoder_block_size=2, decoder_block_size=2, activation='relu',
                 output_activation='softmax', batch_normalization=True, pool_method='max', unpool_method='bilinear',
                 backbone_name=None, weights='imagenet', freeze_backbone=True, freeze_bn=True, name="network",
                 initialize_alphas=True, pass_cells=True, freeze_u_net=True, u_net_weights=None, cell_weights=None,
                 avg_input=True, init_cells=True):
        """
                Create a network for architecture search algorithm for symbiosis cells in U-Net models.

                Args:
                    num_nodes:              The number of nodes in one cell.
                                            Default: `4`.
                    num_reduction_nodes:    The number of last nodes in cell taken to concatenate to get one output
                                            tensor from the cell.
                                            Default: `4`.
                    initialize_alphas:      The value responsible for initializing the architecture parameters with
                                            random values (`1e-3 * tf.random_normal_initializer()`).
                                            Usually set to `False` when clone of this network is created.
                                            Default: `True`
                    pass_cells:             If the parameter is `True`, cells are passed to the U-Net model to look up
                                            their architecture.
                                            Default: `True`
                    u_net_weights:          The weights not only for backbone, but for full u-net.
                                            Default: `None`.
                    cell_weights:           The weights not only for cells.
                                            Default: `None`.

                    *For other arguments, see BaseNetwork specification (`src.cnn.utils.network.BaseNetwork`).*
        """
        self._edges_range = range(2, num_nodes + 2)
        self.num_nodes = num_nodes
        self.num_reduction_nodes = num_reduction_nodes
        self.num_edges = sum(self._edges_range)
        self.freeze_u_net = freeze_u_net
        self.u_net_weights_path = u_net_weights
        self.cell_weights_path = cell_weights
        u_net_weights_dict = {}
        if self.u_net_weights_path:
            if init_cells:
                inputs = tf.keras.Input(input_shape, name=name + "_input_image")
                if backbone_name == 'nnunet':
                    source_u_net = nnUnet(
                        num_classes=num_classes,
                        num_filters_list=(32, 64, 128, 256, 512, 512),
                        strides=(1, 2, 2, 2, 2, 2),
                        kernel_size=(3, 3, 3, 3, 3, 3),
                        n_conv_per_stage=(2, 2, 2, 2, 2, 2),
                        n_conv_per_stage_decoder=(2, 2, 2, 2, 2),
                        name="{0}_nn_unet".format(name),
                        cells=None
                    )
                else:
                    source_u_net = BaseUNet(
                        num_filters_list=num_filters_list,
                        num_classes=num_classes,
                        encoder_block_size=encoder_block_size,
                        decoder_block_size=decoder_block_size,
                        activation=activation,
                        output_activation=output_activation,
                        batch_normalization=batch_normalization,
                        pool_method=pool_method,
                        unpool_method=unpool_method,
                        backbone_name=backbone_name,
                        weights=weights,
                        freeze_backbone=freeze_backbone,
                        freeze_bn=freeze_bn,
                        name="{0}_unet".format(name),
                        cells=None,
                        no_betas=False
                    )
                source_model = tf.keras.models.Model(
                    inputs=inputs,
                    outputs=source_u_net.get_model(inputs)
                )
                source_model.load_weights(self.u_net_weights_path, skip_mismatch=True)
                layers_names = [l.name for l in source_model.layers if len(l.weights)]
                for layer_name in layers_names:
                    layer_weights = source_model.get_layer(name=layer_name).get_weights()
                    u_net_weights_dict[layer_name] = layer_weights
                del inputs
                del source_u_net
                del source_model
                tf.keras.backend.clear_session()
        if init_cells:
            self._init_architecture_ops(initialize_alphas, name)
        super(Network, self).__init__(
            input_shape=input_shape,
            num_filters_list=num_filters_list,
            num_classes=num_classes,
            encoder_block_size=encoder_block_size,
            decoder_block_size=decoder_block_size,
            activation=activation,
            output_activation=output_activation,
            batch_normalization=batch_normalization,
            pool_method=pool_method,
            unpool_method=unpool_method,
            backbone_name=backbone_name,
            weights=weights,
            freeze_backbone=False, #freeze_backbone,
            freeze_bn=freeze_bn,
            pass_cells=pass_cells,
            name=name,
            init_cells=init_cells
        )
        if self.u_net_weights_path:
            if init_cells:
                for layer_name, weights in u_net_weights_dict.items():
                    self.model.get_layer(name=layer_name).set_weights(weights=weights)
            else:
                self.model.load_weights(self.u_net_weights_path, skip_mismatch=False)

        self.weights = tuple([v for v in self.model.trainable_variables if ('alphas' not in v.name and 'betas' not in v.name) or (hasattr(v, 'path') and 'alphas' not in v.path and 'betas' not in v.path)])
        self.cell_weights = tuple([v for v in self.model.trainable_variables if 'cell' in v.name or (hasattr(v, 'path') and 'cell' in v.path)])

        if self.cell_weights_path:
            restore = tf.train.Checkpoint()
            restore.mapped = {v.name: v for v in self.cell_weights}
            restore.restore(tf.train.latest_checkpoint(self.cell_weights_path))

        if self.freeze_u_net:
            # iacstudio: freeze every non-cell layer; only the cells (and alphas/betas) stay trainable, and the
            # BatchNormalization layers of the U-Net keep fixed statistics, as in network_3d.py.
            freeze_all_but_cells(self.model)

        if init_cells:
            self.layers_to_save = self.model.layers + [self.alphas_weights_mask, self.alphas_weights, self.betas_weights_mask, self.betas_weights] #[l for l in self.model.layers if 'cell' in l.name]
        else:
            self.layers_to_save = self.model.layers

    def load_weights(self, filepath):
        with h5py.File(filepath, 'r') as f:
            for weight in self.model.weights:
                try:
                    data = f[weight.path][()]
                    weight.assign(data)
                except KeyError:
                    print(f'Weight {weight.path} not found in file.')
            self.alphas_weights.assign(f[self.alphas_weights.name][()])
            self.alphas_weights_mask.assign(f[self.alphas_weights_mask.name][()])
            self.betas_weights.assign(f[self.betas_weights.name][()])
            self.betas_weights_mask.assign(f[self.betas_weights_mask.name][()])

    def _init_architecture_ops(self, initialize_alphas, name):
        self.alphas_weights = None
        self.betas_weights = None
        self.alphas_weights_mask = None
        self.betas_weights_mask = None
        self.architecture_weights = None
        self.architecture_weights_mask = None
        self.alphas_shape = [self.num_edges, len(PRIMITIVES)]
        self.betas_shape = [self.num_edges]
        if initialize_alphas:
            self._init_architecture_weights()
        self.normal_alphas_inputs = tf.keras.layers.Input([None], name=name + "_alphas")
        self.normal_betas_inputs = tf.keras.layers.Input([], name=name + "_betas")

        self.alphas_weights_masked = CustomMaskedSoftmax(
            name="alphas_softmax_masked"
        )(self.normal_alphas_inputs, self.alphas_weights_mask)

        self.betas_weights_masked = SplitSoftmax(
            splits_size=self._edges_range,
            name="betas_split_softmax"
        )(self.normal_betas_inputs, self.betas_weights_mask)

    def _init_cells_ops(self):
        self.cells = []
        if self.backbone_name == 'nnunet':
            num_filters_list = self.num_filters_list[:-1][::-1]
            num_filters_list = [n // 2 for n  in num_filters_list]
        else:
            num_filters_list = self.num_filters_list[1:-1][::-1]
        for i, filters in enumerate(num_filters_list):
            if _no_cell_level(self.backbone_name, i, len(num_filters_list)):  # iacstudio
                self.cells.append(None)
                continue
            _cell = Cell(
                num_nodes=self.num_nodes,
                num_reduction_nodes=self.num_reduction_nodes,
                num_filters=filters,
                name='{0}_cell_{1}'.format(self.name, i)
            )
            self.cells.append((_cell, self.alphas_weights_masked, self.betas_weights_masked))

    def _init_architecture_weights(self):
        self.alphas_weights = tf.Variable(
            #initial_value=1e-3 * tf.random_normal_initializer()(shape=self.alphas_shape, dtype='float32'),
            initial_value=tf.fill(dims=self.alphas_shape, value=1.),
            trainable=True,
            name="alphas"
        )
        self.betas_weights = tf.Variable(
            #initial_value=1e-3 * tf.random_normal_initializer()(shape=self.betas_shape, dtype='float32'),
            initial_value=tf.fill(dims=self.betas_shape, value=1.),
            trainable=True,
            name="betas"
        )
        self.architecture_weights = tuple([self.alphas_weights, self.betas_weights])

        self.alphas_weights_mask = tf.Variable(
            initial_value=tf.fill(dims=self.alphas_shape, value=1),
            trainable=False,
            name="alphas_mask"
        )
        self.betas_weights_mask = tf.Variable(
            initial_value=tf.fill(dims=self.betas_shape, value=1),
            trainable=False,
            name="betas_mas"
        )
        self.architecture_weights_mask = tuple([self.alphas_weights_mask, self.betas_weights_mask])

    def _build_model(self) -> tf.keras.models.Model:
        return tf.keras.models.Model(
            inputs=(self.inputs, self.normal_alphas_inputs, self.normal_betas_inputs),
            outputs=self.u_net.get_model(self.inputs)
        )

    def _build_model_without_cells(self) -> tf.keras.models.Model:
        return tf.keras.models.Model(
            inputs=self.inputs,
            outputs=self.u_net.get_model(self.inputs)
        )

    def get_expanded_genotype(self):
        def _parse(alphas, betas, alphas_mask, betas_mask):
            n = 2
            start = 0
            gene = []
            for i in range(self.num_nodes):
                end = start + n
                alphas_weights = alphas[start:end].copy()
                betas_weights = betas[start:end].copy()
                alphas_weights_mask = alphas_mask[start:end].copy()
                betas_weights_mask = betas_mask[start:end].copy()
                weights = alphas_weights * betas_weights[:, None]

                edges = sorted(range(i + 2), key=lambda x: -max(
                    weights[x][_k] for _k in range(len(weights[x]))))
                for j in edges:
                    for k in range(len(weights[j])):
                        gene.append((
                            PRIMITIVES[k], i, j, betas_weights[j], alphas_weights[j][k], weights[j][k],
                            betas_weights_mask[j], alphas_weights_mask[j][k],
                            betas_weights[j] * betas_weights_mask[j],
                            alphas_weights[j][k] * alphas_weights_mask[j][k],
                            0. if (not betas_weights_mask[j]) or (not alphas_weights_mask[j][k]) else weights[j][k]
                        ))
                start = end
                n += 1
            return gene

        gene_normal = _parse(
            tf.nn.softmax(self.alphas_weights).numpy(),
            SplitSoftmax(self._edges_range)(self.betas_weights, self.betas_weights_mask).numpy(),
            self.alphas_weights_mask.numpy(),
            self.betas_weights_mask.numpy()
        )

        result = range(self.num_nodes - self.num_reduction_nodes + 2, self.num_nodes + 2)
        return Genotype(normal=gene_normal, normal_concat=result)

    def get_genotype(self):
        def _parse(alphas, betas):
            n = 2
            start = 0
            gene = []
            for i in range(self.num_nodes):
                end = start + n
                weights = alphas[start:end].copy()
                betas_weights = betas[start:end].copy()
                weights = weights * betas_weights[:, None]

                edges = sorted(range(i + 2), key=lambda x: -max(
                    weights[x][_k] for _k in range(len(weights[x]))))[:2]
                for j in edges:
                    tmp = []
                    for k in range(len(weights[j])):
                        if weights[j][k] > CELL_OP_THRESHOLD:
                            tmp.append((PRIMITIVES[k], i, j))
                    if len(tmp):
                        gene.extend(tmp)
                    else:
                        k_best = None
                        for k in range(len(weights[j])):
                            if k_best is None or weights[j][k] > weights[j][k_best]:
                                k_best = k
                        gene.append((PRIMITIVES[k_best], i, j))
                start = end
                n += 1
            return gene

        gene_normal = _parse(
            tf.nn.softmax(self.alphas_weights).numpy(),
            SplitSoftmax(self._edges_range)(self.betas_weights, self.betas_weights_mask).numpy()
        )

        result = range(self.num_nodes - self.num_reduction_nodes + 2, self.num_nodes + 2)
        return Genotype(normal=gene_normal, normal_concat=result)


    def get_genotype_shapley(self):
        edge_to_node = {
            0: 0,
            1: 0,
            2: 1,
            3: 1,
            4: 1,
            5: 2,
            6: 2,
            7: 2,
            8: 2,
            9: 3,
            10: 3,
            11: 3,
            12: 3,
            13: 3
        }
        edges_from_which_node = {
            0: 0,
            1: 1,
            2: 0,
            3: 1,
            4: 2,
            5: 0,
            6: 1,
            7: 2,
            8: 3,
            9: 0,
            10: 1,
            11: 2,
            12: 3,
            13: 4
        }
        def _parse(alphas, betas):
            gene = []
            for i, v in enumerate(betas):
                if v:
                    gene.append((PRIMITIVES[np.argmax(alphas[i])], edge_to_node[i], edges_from_which_node[i]))
            return gene

        gene_normal = _parse(
            self.alphas_weights_mask.numpy(),
            self.betas_weights_mask.numpy(),
        )

        result = range(self.num_nodes - self.num_reduction_nodes + 2, self.num_nodes + 2)
        return Genotype(normal=gene_normal, normal_concat=result)


    def get_genotype_image(self):
        def generate_edges(_nodes):
            _node = 2
            _edges = {}
            _genotype = self.get_genotype().normal
            """
            for i in range(0, self.num_nodes * 2, 2):
                _edges[(_genotype[i][1], _node)] = _genotype[i][0]
                _edges[(_genotype[i + 1][1], _node)] = _genotype[i + 1][0]
                _node += 1
            """
            for i in range(len(_genotype)):
                _edges[(_genotype[i][2], _genotype[i][1] + 2)] = _genotype[i][0]
            """
            Needs update cell reconstruction for above. operation, input_node_id -> output_node_id 
            """
            _node_id = _nodes[-2]
            for _ in range(self.num_reduction_nodes):
                _edges[(_node_id, _nodes[-1])] = 'concat'
                _node_id -= 1
            return _edges

        def generate_di_graph(_nodes, _edges):
            _g = nx.DiGraph()
            _g.add_nodes_from(_nodes)
            _g.add_edges_from(_edges)
            return _g

        def draw_di_graph(_g, _labels, _edges):
            _pos = nx.drawing.nx_agraph.graphviz_layout(
                _g,
                prog='dot',
                args='-Gsplines=true -Gnodesep=0.6 -Goverlap=scalexy'
            )
            nx.draw_networkx(_g, _pos, labels=_labels, with_labels=True, node_size=1000)
            nx.draw_networkx_edge_labels(_g, _pos, edge_labels=_edges, font_color='red')

        normal_buffer = io.BytesIO()
        nodes = list(range(self.num_nodes + 3))  # +2 - input cell / states, +1 - cell result
        labels = ['cell_(k-2)', 'cell_(k-1)'] + [str(i) for i in range(self.num_nodes)] + ['cell_(k)']
        nodes_map = {k: v for k, v in zip(nodes, labels)}

        # Plot cells
        plt.figure(figsize=(14, 14))

        # Normal Cell
        n_edges = generate_edges(nodes)
        n_g = generate_di_graph(nodes_map, n_edges)
        draw_di_graph(n_g, nodes_map, n_edges)
        plt.axis('off')
        plt.savefig(normal_buffer, format='png')
        plt.clf()

        return np.array(Image.open(normal_buffer))
