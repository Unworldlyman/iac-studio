import os

import h5py
import tensorflow as tf
import numpy as np

from PIL import Image, ImageDraw

from src.cnn.utils.cell_3d import AdapterOnlyCell3D, Cell3D, GeneratedCell3D
from src.cnn.utils.nnunet.base_model_3d import build_nnunet_3d, nnUnet3D
from src.cnn.utils.operations.consts import CELL_OP_THRESHOLD, Genotype, PRIMITIVES
from src.cnn.utils.operations.modules import CustomMaskedSoftmax, SplitSoftmax


class GeneratedNetwork3D:
    def __init__(self, input_shape, num_classes, genotype, num_nodes=4, num_reduction_nodes=4, name="network_3d",
                 u_net_weights=None, search_weights_path=None, freeze_u_net=True, bottleneck_divisor=1,
                 cell_width_mode="skip"):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.backbone_name = 'nnunet'
        self.genotype = genotype
        self.num_nodes = num_nodes
        self.num_reduction_nodes = num_reduction_nodes
        self.name = name
        self.bottleneck_divisor = max(1, int(bottleneck_divisor))
        self.cell_width_mode = str(cell_width_mode).lower()
        self.search_weights_path = search_weights_path
        self.cells = self._init_generated_cells()
        self.model = build_nnunet_3d(
            input_shape=input_shape,
            num_classes=num_classes,
            name=name,
            cells=self.cells,
        )
        if self.search_weights_path:
            self.load_weights(self.search_weights_path)
        if u_net_weights:
            self.model.load_weights(u_net_weights, skip_mismatch=True)
        if freeze_u_net:
            for layer in self.model.layers:
                if 'cell' not in layer.name:
                    layer.trainable = False

    def _init_generated_cells(self):
        num_filters_list = self._decoder_filters()
        cells = []
        for idx, filters in enumerate(num_filters_list):
            cell_filters, output_filters = self._cell_filter_spec(filters)
            cells.append((
                GeneratedCell3D(
                    num_filters=cell_filters,
                    genotype=self.genotype,
                    name=f'{self.name}_cell_{idx}',
                    bottleneck_divisor=self.bottleneck_divisor,
                    output_filters=output_filters,
                ),
            ))
        return cells

    def _cell_filter_spec(self, decoder_filters):
        if self.cell_width_mode in {"skip", "no_bottleneck", "full_skip"}:
            return decoder_filters, decoder_filters * 2
        if self.cell_width_mode == "legacy":
            return decoder_filters // 2, None
        raise ValueError(f"Unsupported iac_3d_cell_width_mode={self.cell_width_mode}. Use skip or legacy.")

    def _decoder_filters(self):
        min_dim = min(self.input_shape[:3])
        depth = max(5, min(6, min_dim.bit_length()))
        base = [32, 64, 128, 256, 320, 320][:depth]
        return base[:-1][::-1]

    def load_weights(self, filepath):
        with h5py.File(filepath, 'r') as f:
            for weight in self.model.weights:
                try:
                    data = f[weight.path][()]
                    weight.assign(data)
                except KeyError:
                    pass


class AdapterOnlyNetwork3D(GeneratedNetwork3D):
    """Frozen nnU-Net with pointwise input/output adapters in each skip path."""

    def __init__(self, input_shape, num_classes, name="adapter_only_network_3d", u_net_weights=None,
                 freeze_u_net=True, bottleneck_divisor=1, cell_width_mode="skip"):
        super().__init__(
            input_shape=input_shape,
            num_classes=num_classes,
            genotype=None,
            name=name,
            u_net_weights=u_net_weights,
            search_weights_path=None,
            freeze_u_net=freeze_u_net,
            bottleneck_divisor=bottleneck_divisor,
            cell_width_mode=cell_width_mode,
        )

    def _init_generated_cells(self):
        cells = []
        for idx, filters in enumerate(self._decoder_filters()):
            cell_filters, output_filters = self._cell_filter_spec(filters)
            cells.append((
                AdapterOnlyCell3D(
                    num_filters=cell_filters,
                    name=f"{self.name}_cell_{idx}",
                    bottleneck_divisor=self.bottleneck_divisor,
                    output_filters=output_filters,
                ),
            ))
        return cells


class SearchNetwork3D:
    def __init__(self, input_shape, num_classes, num_nodes=4, num_reduction_nodes=4, name="search_network_3d",
                 initialize_alphas=True, freeze_u_net=True, u_net_weights=None, bottleneck_divisor=1,
                 cell_width_mode="skip"):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.backbone_name = 'nnunet'
        self.num_nodes = num_nodes
        self.num_reduction_nodes = num_reduction_nodes
        self.name = name
        self.bottleneck_divisor = max(1, int(bottleneck_divisor))
        self.cell_width_mode = str(cell_width_mode).lower()
        self._edges_range = range(2, num_nodes + 2)
        self.num_edges = sum(self._edges_range)
        self.alphas_shape = [self.num_edges, len(PRIMITIVES)]
        self.betas_shape = [self.num_edges]
        self._init_architecture_ops(initialize_alphas)
        self.cells = self._init_search_cells()

        self.inputs = tf.keras.Input(shape=input_shape, name=self.name + "_input_image")
        self.normal_alphas_inputs = tf.keras.layers.Input([None], name=name + "_alphas")
        self.normal_betas_inputs = tf.keras.layers.Input([], name=name + "_betas")

        self.alphas_weights_masked = CustomMaskedSoftmax(
            name=self.name + "_alphas_softmax_masked"
        )(self.normal_alphas_inputs, self.alphas_weights_mask)
        self.betas_weights_masked = SplitSoftmax(
            splits_size=self._edges_range,
            name=self.name + "_betas_split_softmax"
        )(self.normal_betas_inputs, self.betas_weights_mask)

        cells = [(cell, self.alphas_weights_masked, self.betas_weights_masked) for cell in self.cells]
        min_dim = min(input_shape[:3])
        num_stages = max(5, min(6, min_dim.bit_length()))
        num_filters_list = (32, 64, 128, 256, 320, 320)[:num_stages]
        strides = ((1, 1, 1),) + ((2, 2, 2),) * (num_stages - 1)
        builder = nnUnet3D(
            num_classes=num_classes,
            num_filters_list=num_filters_list,
            strides=strides,
            kernel_size=((3, 3, 3),) * num_stages,
            n_conv_per_stage=(2,) * num_stages,
            n_conv_per_stage_decoder=(2,) * (num_stages - 1),
            name=name,
            cells=cells,
        )
        outputs = builder.get_model(self.inputs)
        self.model = tf.keras.Model(
            inputs=(self.inputs, self.normal_alphas_inputs, self.normal_betas_inputs),
            outputs=outputs,
        )
        if u_net_weights:
            self.model.load_weights(u_net_weights, skip_mismatch=True)
        if freeze_u_net:
            for layer in self.model.layers:
                if 'cell' not in layer.name and 'alphas' not in layer.name and 'betas' not in layer.name:
                    layer.trainable = False

        cell_layers = [layer for layer in self.model.layers if 'cell' in layer.name]
        cell_weight_ids = {id(var) for layer in cell_layers for var in layer.trainable_variables}
        self.cell_weights = tuple([
            var for var in self.model.trainable_variables
            if id(var) in cell_weight_ids
        ])
        self.weights = tuple([
            var for var in self.model.trainable_variables
            if id(var) not in {id(self.alphas_weights), id(self.betas_weights)}
        ])
        self.architecture_weights = tuple([self.alphas_weights, self.betas_weights])
        self.layers_to_save = self.model.layers + [
            self.alphas_weights_mask, self.alphas_weights, self.betas_weights_mask, self.betas_weights
        ]

    def _cell_filter_spec(self, decoder_filters):
        if self.cell_width_mode in {"skip", "no_bottleneck", "full_skip"}:
            return decoder_filters, decoder_filters * 2
        if self.cell_width_mode == "legacy":
            return decoder_filters // 2, None
        raise ValueError(f"Unsupported iac_3d_cell_width_mode={self.cell_width_mode}. Use skip or legacy.")

    def _decoder_filters(self):
        min_dim = min(self.input_shape[:3])
        depth = max(5, min(6, min_dim.bit_length()))
        base = [32, 64, 128, 256, 320, 320][:depth]
        return base[:-1][::-1]

    def _init_search_cells(self):
        cells = []
        for idx, filters in enumerate(self._decoder_filters()):
            cell_filters, output_filters = self._cell_filter_spec(filters)
            cells.append(Cell3D(
                num_nodes=self.num_nodes,
                num_reduction_nodes=self.num_reduction_nodes,
                num_filters=cell_filters,
                name=f'{self.name}_cell_{idx}',
                bottleneck_divisor=self.bottleneck_divisor,
                output_filters=output_filters,
            ))
        return cells

    def _init_architecture_ops(self, initialize_alphas):
        if initialize_alphas:
            self.alphas_weights = tf.Variable(
                initial_value=tf.fill(dims=self.alphas_shape, value=1.),
                trainable=True,
                name="alphas",
            )
            self.betas_weights = tf.Variable(
                initial_value=tf.fill(dims=self.betas_shape, value=1.),
                trainable=True,
                name="betas",
            )
        else:
            self.alphas_weights = tf.Variable(tf.zeros(self.alphas_shape), trainable=True, name="alphas")
            self.betas_weights = tf.Variable(tf.zeros(self.betas_shape), trainable=True, name="betas")
        self.alphas_weights_mask = tf.Variable(
            initial_value=tf.fill(dims=self.alphas_shape, value=1),
            trainable=False,
            name="alphas_mask",
        )
        self.betas_weights_mask = tf.Variable(
            initial_value=tf.fill(dims=self.betas_shape, value=1),
            trainable=False,
            name="betas_mask",
        )

    def load_weights(self, filepath):
        with h5py.File(filepath, 'r') as f:
            for weight in self.model.weights:
                try:
                    data = f[weight.path][()]
                    weight.assign(data)
                except KeyError:
                    pass
            self.alphas_weights.assign(f[self.alphas_weights.name][()])
            self.alphas_weights_mask.assign(f[self.alphas_weights_mask.name][()])
            self.betas_weights.assign(f[self.betas_weights.name][()])
            self.betas_weights_mask.assign(f[self.betas_weights_mask.name][()])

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
                edges = sorted(range(i + 2), key=lambda x: -max(weights[x][_k] for _k in range(len(weights[x]))))[:2]
                for j in edges:
                    picked = []
                    for k in range(len(weights[j])):
                        if weights[j][k] > CELL_OP_THRESHOLD:
                            picked.append((PRIMITIVES[k], i, j))
                    if picked:
                        gene.extend(picked)
                    else:
                        k_best = max(range(len(weights[j])), key=lambda k: weights[j][k])
                        gene.append((PRIMITIVES[k_best], i, j))
                start = end
                n += 1
            return gene

        gene_normal = _parse(
            tf.nn.softmax(self.alphas_weights).numpy(),
            SplitSoftmax(self._edges_range)(self.betas_weights, self.betas_weights_mask).numpy(),
        )
        result = range(self.num_nodes - self.num_reduction_nodes + 2, self.num_nodes + 2)
        return Genotype(normal=gene_normal, normal_concat=result)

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
                    weights[x][_k] for _k in range(len(weights[x]))
                ))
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
            self.betas_weights_mask.numpy(),
        )
        result = range(self.num_nodes - self.num_reduction_nodes + 2, self.num_nodes + 2)
        return Genotype(normal=gene_normal, normal_concat=result)

    def get_genotype_image(self):
        genotype_lines = [str(item) for item in self.get_genotype().normal]
        width = 1200
        line_height = 28
        height = max(200, 40 + line_height * (len(genotype_lines) + 2))
        image = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(image)
        draw.text((20, 20), "3D Search Genotype", fill=(0, 0, 0))
        for idx, line in enumerate(genotype_lines):
            draw.text((20, 60 + idx * line_height), line, fill=(0, 0, 0))
        return np.array(image)

    def get_genotype_shapley(self):
        edge_to_node = {
            0: 0, 1: 0,
            2: 1, 3: 1, 4: 1,
            5: 2, 6: 2, 7: 2, 8: 2,
            9: 3, 10: 3, 11: 3, 12: 3, 13: 3,
        }
        edges_from_which_node = {
            0: 0, 1: 1,
            2: 0, 3: 1, 4: 2,
            5: 0, 6: 1, 7: 2, 8: 3,
            9: 0, 10: 1, 11: 2, 12: 3, 13: 4,
        }

        def _parse(alphas, betas):
            gene = []
            for i, value in enumerate(betas):
                if value:
                    gene.append((PRIMITIVES[np.argmax(alphas[i])], edge_to_node[i], edges_from_which_node[i]))
            return gene

        gene_normal = _parse(
            self.alphas_weights_mask.numpy(),
            self.betas_weights_mask.numpy(),
        )
        result = range(self.num_nodes - self.num_reduction_nodes + 2, self.num_nodes + 2)
        return Genotype(normal=gene_normal, normal_concat=result)
