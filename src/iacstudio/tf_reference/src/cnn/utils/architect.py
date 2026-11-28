import os
import csv
import json

import h5py
import math

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from fontTools.misc.bezierTools import epsilon
from tensorflow.python.tpu.tpu import prune_unconnected_ops_from_xla

from src.cnn.utils.utils import cosine_power_annealing, get_best_search_weights_path
from src.cnn.utils.network import Network
from src.cnn.utils.progress_bar import SimpleProgressBar
from src.cnn.utils.dataset.consts import RESULTS_PATH
from src.cnn.utils.operations.consts import PRIMITIVES


class Architect:
    def __init__(self, batch_size, num_epochs, network, architecture_optimizer, optimizer, loss_fn, results_path,
                 learning_rate, min_learning_rate, cos_power=True, profiler=False, monte_carlo_samples=10,
                 loss_fns=None, loss_weights=None):
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.network = network
        self.architecture_optimizer = architecture_optimizer
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.loss_weights = loss_weights
        if self.loss_weights:
            self.loss_fns = [self.loss_fn] * len(self.loss_weights) if loss_fns is None else loss_fns
        else:
            self.loss_fns = None
        self.results_path = results_path or RESULTS_PATH
        self.learning_rate = learning_rate
        self.initial_learning_rate = learning_rate
        self.min_learning_rate = min_learning_rate
        self.profiler = profiler
        self.cos_power = cos_power
        self.cosine_power_annealing_arr = cosine_power_annealing(num_epochs=self.num_epochs)
        self.monte_carlo_samples = monte_carlo_samples

    @staticmethod
    def _deep_supervision_loss(targets, results, loss_fns, loss_weights):
        targets = tuple(tf.nest.map_structure(lambda x: tf.cast(x, tf.float32), tuple(targets)))
        results = tuple(results)
        per_head_losses = []
        for target, prediction, loss_fn, weight in zip(targets, results, tuple(loss_fns), tuple(loss_weights)):
            per_head_losses.append(loss_fn(target, prediction) * weight)
        return tf.add_n(per_head_losses)

    @staticmethod
    def _search_loss(targets, results, loss_fn, loss_fns=None, loss_weights=None):
        if loss_weights:
            return Architect._deep_supervision_loss(targets, results, loss_fns, loss_weights)
        if isinstance(targets, (tuple, list)):
            targets = targets[-1]
        if isinstance(results, (tuple, list)):
            results = results[-1]
        return loss_fn(tf.cast(targets, tf.float32), results)

    @staticmethod
    def _update_dice_accumulators(targets, results, intersection, union):
        if isinstance(targets, (tuple, list)):
            targets = targets[-1]
        if isinstance(results, (tuple, list)):
            results = results[-1]
        targets = tf.cast(targets, tf.float32)
        results = tf.round(tf.cast(results, tf.float32))
        intersection += float(tf.reduce_sum(targets * results).numpy())
        union += float((tf.reduce_sum(targets) + tf.reduce_sum(results)).numpy())
        return intersection, union

    @staticmethod
    def _split_at_cells(network):
        """iacstudio: (encoder, rest) models that share the layers of ``network.model``.

        The encoder maps the image to the tensors the cells and the first decoder stage read from the frozen backbone
        (the decoder input of the first cell and every skip input); the rest maps those tensors plus the alpha/beta
        inputs to the outputs. Used by the Shapley Monte Carlo passes, where the encoder result is the same for every
        coalition. Returns None when the graph cannot be split this way.
        """
        try:
            model = network.model
            cells = [c[0] for c in network.cells]
            # a cell is not a Keras layer; its two feature inputs enter through its 1x1 preprocessing layers
            features = [cells[0].preprocessing_module_in_0._inbound_nodes[0].input_tensors[0]]
            features += [c.preprocessing_module_in_1._inbound_nodes[0].input_tensors[0] for c in cells]
            image, alphas, betas = model.inputs
            encoder = tf.keras.Model(inputs=image, outputs=features, name='iacstudio_shapley_encoder')
            rest = tf.keras.Model(inputs=[*features, alphas, betas], outputs=model.outputs,
                                  name='iacstudio_shapley_rest')
            return encoder, rest
        except Exception as exc:  # any other architecture: use the whole model
            print('Shapley: encoder features are not reused ({0})'.format(exc))
            return None

    @staticmethod
    def _evaluate_search_dataset(network, dataset, loss_fn, loss_fns=None, loss_weights=None):
        loss_metric = tf.keras.metrics.Mean()
        intersection = 0.0
        union = 0.0
        # iacstudio: the forward pass runs as one compiled graph, built once per network. Called eagerly, the supernet
        # was dispatched op by op from one Python thread (about 30 s per validation pass on 2D ACDC, GPU mostly idle).
        forward = getattr(network, '_iacstudio_eval_forward', None)
        if forward is None:
            forward = tf.function(lambda x: network.model((x, *network.architecture_weights), training=False),
                                  reduce_retracing=True)
            network._iacstudio_eval_forward = forward
        for step, (images, labels) in enumerate(dataset()):
            if step >= len(dataset):
                break
            outputs = forward(images)
            loss = Architect._search_loss(labels, outputs, loss_fn, loss_fns, loss_weights)
            loss_metric.update_state(loss)
            intersection, union = Architect._update_dice_accumulators(labels, outputs, intersection, union)
        dice = (2.0 * intersection) / (union + float(tf.keras.backend.epsilon()))
        return float(loss_metric.result().numpy()), float(dice)

    @staticmethod
    def _topk_ops_text(alphas_weights, betas_weights, alphas_weights_mask=None, top_k=3):
        values = np.asarray(betas_weights)[..., np.newaxis] * np.asarray(alphas_weights)
        if alphas_weights_mask is not None:
            values = values * np.asarray(alphas_weights_mask)
        rows = []
        for edge_idx, edge_values in enumerate(values):
            order = np.argsort(edge_values)[::-1][:top_k]
            ops = [
                f"{PRIMITIVES[op_idx]}={float(edge_values[op_idx]):.6f}"
                for op_idx in order
            ]
            rows.append(f"edge_{edge_idx}: " + ", ".join(ops))
        return "\n".join(rows)

    @staticmethod
    def _architecture_weights_text(alphas_weights, betas_weights, alphas_weights_mask=None):
        alphas = np.asarray(alphas_weights)
        betas = np.asarray(betas_weights)
        products = betas[..., np.newaxis] * alphas
        mask = None if alphas_weights_mask is None else np.asarray(alphas_weights_mask)
        rows = ["edge,op,alpha,beta,alpha_beta,mask"]
        for edge_idx in range(alphas.shape[0]):
            beta_value = float(betas[edge_idx])
            for op_idx, op_name in enumerate(PRIMITIVES):
                mask_value = "" if mask is None else int(mask[edge_idx][op_idx])
                rows.append(
                    f"{edge_idx},{op_name},{float(alphas[edge_idx][op_idx]):.8f},"
                    f"{beta_value:.8f},{float(products[edge_idx][op_idx]):.8f},{mask_value}"
                )
        return "\n".join(rows)

    def fast_simple_search(self, train_dataset, warming_up_epochs, validation_dataset=None):
        @tf.function(reduce_retracing=True)
        def weights_step(inputs, targets):
            with tf.GradientTape() as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = self.loss_fn(targets, results)
            grads = tape.gradient(loss, self.network.cell_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            return results

        @tf.function(reduce_retracing=True)
        def search_step(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = self.loss_fn(targets, results)
            grads = tape.gradient(loss, self.network.cell_weights)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        @tf.function(reduce_retracing=True)
        def weights_step_with_ds(inputs, targets):
            with tf.GradientTape() as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)
            grads = tape.gradient(loss, self.network.cell_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            return results

        @tf.function(reduce_retracing=True)
        def search_step_with_ds(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)
            grads = tape.gradient(loss, self.network.cell_weights)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        class CustomModelCheckpoint:
            def __init__(self, filepath_pattern):
                super(CustomModelCheckpoint, self).__init__()
                self.filepath_pattern = filepath_pattern
                self.best_acc = 0.

            @staticmethod
            def delete_old_weights(dirname):
                items = os.listdir(dirname)
                for item in items:
                    if item.endswith('h5'):
                        os.remove(os.path.join(dirname, item))

            def save_weights(self, epoch, current_acc, layers_to_save):
                # if current_acc >= self.best_acc:
                self.best_acc = current_acc
                filepath = self.filepath_pattern.format(acc=current_acc, epoch=epoch)
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                if epoch % 5:
                    CustomModelCheckpoint.delete_old_weights(os.path.dirname(filepath))
                with h5py.File(filepath, 'w') as f:
                    for layer in layers_to_save:
                        if hasattr(layer, 'weights'):
                            for weight in layer.weights:
                                f.create_dataset(weight.path, data=weight)
                        else:
                            f.create_dataset(layer.name, data=layer.numpy())
                print('\nEpoch %05d: saving weights to %s' % (epoch, filepath))

        class DiceCoefficient(tf.keras.metrics.Metric):
            def __init__(self, name='dice_coefficient', **kwargs):
                super(DiceCoefficient, self).__init__(name=name, **kwargs)
                self.intersection = self.add_weight(name='intersection', initializer='zeros')
                self.union = self.add_weight(name='union', initializer='zeros')

            def update_state(self, y_true, y_pred, sample_weight=None):
                if isinstance(y_true, (tuple, list)):
                    y_true = y_true[-1]
                if isinstance(y_pred, (tuple, list)):
                    y_pred = y_pred[-1]
                y_true = tf.cast(y_true, self.dtype)
                y_pred = tf.cast(y_pred, self.dtype)
                y_pred = tf.round(y_pred)

                intersection = tf.reduce_sum(y_true * y_pred)
                union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)

                self.intersection.assign_add(intersection)
                self.union.assign_add(union)

            def result(self):
                dice = (2 * self.intersection) / (self.union + tf.keras.backend.epsilon())
                return dice

            def reset_states(self):
                self.intersection.assign(0.0)
                self.union.assign(0.0)

        def pruning_ops_on_edge(values, edge_id):
            def calculate_zscore(data, mask, mean, std_dev):
                z_scores = np.zeros(len(data))
                for i, x in enumerate(data):
                    if not mask[i]:
                        z_scores[i] = 0.
                    else :
                        z_scores[i] = (x - mean) / std_dev
                return z_scores

            def detect_outliers_below_mean(data, mask, threshold=2):
                tmp = [data[i] for i in range(len(PRIMITIVES)) if mask[i]]
                mean = np.mean(tmp)
                std_dev = np.std(tmp)
                z_scores = calculate_zscore(data, mask, mean, std_dev)
                outlier_indices = [i for i in range(len(z_scores)) if
                                   abs(z_scores[i]) > threshold and data[i] < mean and mask[i]]
                return outlier_indices

            def prune(values, edge_id):
                alphas_weights_mask = self.network.alphas_weights_mask.numpy()
                num_ops_outliers = 0
                if sum(alphas_weights_mask[edge_id]) > 1:
                    ops_importance = values * alphas_weights_mask[edge_id]
                    ops_outliers = detect_outliers_below_mean(ops_importance, alphas_weights_mask[edge_id])
                    num_ops_outliers += len(ops_outliers)
                    for idx in ops_outliers:
                        alphas_weights_mask[edge_id][idx] = 0.

                    if not num_ops_outliers:
                        m = math.inf
                        mi = 0
                        for i, v in enumerate(values):
                            if alphas_weights_mask[edge_id][i] and v < m:
                                mi = i
                                m = v
                        alphas_weights_mask[edge_id][mi] = 0.

                return alphas_weights_mask

            alphas_weights_mask = prune(values, edge_id)
            self.network.alphas_weights_mask.assign(alphas_weights_mask)
            return np.sum(alphas_weights_mask) == self.network.num_edges

        def prune_edges(values):
            alphas_weights_mask = self.network.alphas_weights_mask.numpy()
            betas_weights_mask = self.network.betas_weights_mask.numpy()
            for (s, e, c) in [(2, 4, 1), (5, 8, 2), (9, 13, 3)]:
                edges_to_prune = np.argsort(values[s:e+1])[:c]
                for edge_id in edges_to_prune:
                    betas_weights_mask[edge_id + s] = 0.
                    for i in range(len(PRIMITIVES)):
                        alphas_weights_mask[edge_id + s][i] = 0.
            return alphas_weights_mask, betas_weights_mask

        def compute_js(old, new, eps=1e-12):
            p = np.clip(np.abs(old), eps, None)
            p /= np.sum(p)
            q = np.clip(np.abs(new), eps, None)
            q /= np.sum(q)
            m = 0.5 * (p + q)
            return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))

        filename, initial_epoch = get_best_search_weights_path([f for f in os.listdir(self.results_path) if f.endswith('.h5')])
        if filename:
            weights_path = os.path.join(self.results_path, filename)
            self.network.load_weights(weights_path)

        ckpt = CustomModelCheckpoint(
            filepath_pattern=os.path.join(self.results_path, '{acc:.3f}_{epoch:02d}.weights.h5')
        )
        init_ckpt = CustomModelCheckpoint(
            filepath_pattern=os.path.join(self.results_path, 'init_weights', '{acc:.3f}_{epoch:02d}.weights.h5')
        )
        init_ckpt.save_weights(
            0,
            1,
            self.network.layers_to_save
        )
        writer_tf = tf.summary.create_file_writer(os.path.join(self.results_path, 'logs'))
        num_steps_per_epoch = len(train_dataset)
        train_dice_coef_metric = DiceCoefficient()
        train_loss_metric = tf.keras.metrics.Mean()

        ops_names = []
        for edge in range(14):
            for op in PRIMITIVES:
                ops_names.append('edge_{0}_{1}'.format(edge, op))
        header = ['Epoch'] + ops_names
        if not initial_epoch:
            with open(os.path.join(self.results_path, 'alphas_betas_values.csv'), mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(header)
        epsilon_value = 1e-6
        factor_value = 2
        eps = [epsilon_value] * self.network.num_edges
        is_finished = False
        for epoch in range(initial_epoch, self.num_epochs + 1):
            prog = SimpleProgressBar(name="Epoch {0}/{1}:".format(epoch, self.num_epochs), total=num_steps_per_epoch, training=True)
            is_search_step = (epoch - 1) >= warming_up_epochs
            is_pruning_step = (epoch - 2) >= warming_up_epochs
            old = self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy() * self.network.alphas_weights_mask.numpy()
            for step, (train_images, train_labels) in enumerate(train_dataset()):
                if self.network.backbone_name == 'nnunet':
                    if is_search_step:
                        results_labels = search_step_with_ds(train_images, train_labels)
                    else:
                        results_labels = weights_step_with_ds(train_images, train_labels)
                else:
                    if len(train_labels) > 1:
                        train_labels = train_labels[0]
                    if is_search_step:
                        results_labels = search_step(train_images, train_labels)
                    else:
                        results_labels = weights_step(train_images, train_labels)
                train_dice_coef_metric.update_state(train_labels, results_labels)
                train_loss_metric.update_state(
                    Architect._search_loss(train_labels, results_labels, self.loss_fn, self.loss_fns,
                                           self.loss_weights)
                )
                prog.next_simple()
            if is_pruning_step:
                new = self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy() * self.network.alphas_weights_mask.numpy()
                for i in range(self.network.num_edges):
                    js = compute_js(old[i], new[i])
                    if js <= eps[i]:
                        is_finished = pruning_ops_on_edge(new[i], i)
                        eps[i] = epsilon_value
                    else:
                        eps[i] *= factor_value
            print("\n")
            print(self.network.alphas_weights_mask.numpy())
            train_dice_coef_value = train_dice_coef_metric.result()
            train_loss_value = train_loss_metric.result()
            train_dice_coef_metric.reset_states()
            train_loss_metric.reset_state()
            val_loss_value, val_dice_coef_value = None, None
            if validation_dataset is not None:
                val_loss_value, val_dice_coef_value = Architect._evaluate_search_dataset(
                    self.network, validation_dataset, self.loss_fn, self.loss_fns, self.loss_weights
                )

            if is_finished:
                values = np.sum(self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy() * self.network.alphas_weights_mask.numpy(), axis=-1)
                alphas_weights_mask, betas_weights_mask = prune_edges(values)
                self.network.alphas_weights_mask.assign(alphas_weights_mask)
                self.network.betas_weights_mask.assign(betas_weights_mask)
                print("\n")
                print(self.network.betas_weights_mask.numpy())

            with writer_tf.as_default():
                Architect.epoch_simple_summary(
                    train_dice_coef=train_dice_coef_value,
                    epoch=epoch,
                    genotype=self.network.get_genotype(),
                    expanded_genotype=self.network.get_expanded_genotype(),
                    alphas_weights_mask=self.network.alphas_weights_mask.numpy(),
                    betas_weights_mask=self.network.betas_weights_mask.numpy(),
                    alphas_weights=self.network.alphas_weights.numpy(),
                    betas_weights=self.network.betas_weights.numpy(),
                    alphas_betas_values=(self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy()),
                    ops_mask=self.network.alphas_weights_mask.numpy(),
                    train_loss=train_loss_value,
                    val_loss=val_loss_value,
                    val_dice_coef=val_dice_coef_value,
                    topk_ops_text=Architect._topk_ops_text(
                        self.network.alphas_weights.numpy(),
                        self.network.betas_weights.numpy(),
                        self.network.alphas_weights_mask.numpy(),
                    ),
                )

            with open(os.path.join(self.results_path, 'alphas_betas_values.csv'), mode='a+', newline='') as f:
                writer = csv.writer(f)
                row = [epoch] + list((self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy()).flatten())
                writer.writerow(row)

            ckpt.save_weights(
                epoch,
                train_dice_coef_value,
                self.network.layers_to_save
            )

            if is_finished:
                break


        chart_betas_weights_mask = self.network.betas_weights_mask.numpy()
        chart_alphas_weights_mask = self.network.alphas_weights_mask.numpy()
        plt.imshow(chart_alphas_weights_mask, cmap='Greens', aspect='auto')
        plt.colorbar()
        plt.savefig(os.path.join(self.results_path, 'ops_selection_proces.png'), dpi=300, bbox_inches='tight')
        plt.close()

        chart_betas_weights_mask = np.expand_dims(chart_betas_weights_mask, axis=0)
        plt.imshow(chart_betas_weights_mask, cmap='Greens', aspect='auto')
        plt.colorbar()
        plt.savefig(os.path.join(self.results_path, 'edges_selection_proces.png'), dpi=300, bbox_inches='tight')
        plt.close()

        data_list = chart_alphas_weights_mask.tolist()
        with open(os.path.join(self.results_path, 'ops_selection_proces.json'), 'w') as f:
            json.dump(data_list, f, indent=4)

        data_list = chart_betas_weights_mask.tolist()
        with open(os.path.join(self.results_path, 'edges_selection_proces.json'), 'w') as f:
            json.dump(data_list, f, indent=4)

        return self.num_epochs

    def fast_simple_search_shapley(self, train_dataset, validation_dataset, warming_up_epochs):
        @tf.function(reduce_retracing=True)
        def weights_step(inputs, targets):
            with tf.GradientTape() as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = self.loss_fn(targets, results)
            grads = tape.gradient(loss, self.network.cell_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            return results

        @tf.function(reduce_retracing=True)
        def search_step(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = self.loss_fn(targets, results)
            grads = tape.gradient(loss, self.network.cell_weights)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        @tf.function(reduce_retracing=True)
        def weights_step_with_ds(inputs, targets):
            with tf.GradientTape() as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)
            grads = tape.gradient(loss, self.network.cell_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            return results

        @tf.function(reduce_retracing=True)
        def search_step_with_ds(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)
            grads = tape.gradient(loss, self.network.cell_weights)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        class CustomModelCheckpoint:
            def __init__(self, filepath_pattern):
                super(CustomModelCheckpoint, self).__init__()
                self.filepath_pattern = filepath_pattern
                self.best_acc = 0.

            @staticmethod
            def delete_old_weights(dirname):
                items = os.listdir(dirname)
                for item in items:
                    if item.endswith('h5'):
                        os.remove(os.path.join(dirname, item))

            def save_weights(self, epoch, current_acc, layers_to_save):
                # if current_acc >= self.best_acc:
                self.best_acc = current_acc
                filepath = self.filepath_pattern.format(acc=current_acc, epoch=epoch)
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                if epoch % 5:
                    CustomModelCheckpoint.delete_old_weights(os.path.dirname(filepath))
                with h5py.File(filepath, 'w') as f:
                    for layer in layers_to_save:
                        if hasattr(layer, 'weights'):
                            for weight in layer.weights:
                                f.create_dataset(weight.path, data=weight)
                        else:
                            f.create_dataset(layer.name, data=layer.numpy())
                print('\nEpoch %05d: saving weights to %s' % (epoch, filepath))

        class DiceCoefficient(tf.keras.metrics.Metric):
            def __init__(self, name='dice_coefficient', **kwargs):
                super(DiceCoefficient, self).__init__(name=name, **kwargs)
                self.intersection = self.add_weight(name='intersection', initializer='zeros')
                self.union = self.add_weight(name='union', initializer='zeros')

            def update_state(self, y_true, y_pred, sample_weight=None):
                if isinstance(y_true, (tuple, list)):
                    y_true = y_true[-1]
                if isinstance(y_pred, (tuple, list)):
                    y_pred = y_pred[-1]
                y_true = tf.cast(y_true, self.dtype)
                y_pred = tf.cast(y_pred, self.dtype)
                y_pred = tf.round(y_pred)

                intersection = tf.reduce_sum(y_true * y_pred)
                union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)

                self.intersection.assign_add(intersection)
                self.union.assign_add(union)

            def result(self):
                dice = (2 * self.intersection) / (self.union + tf.keras.backend.epsilon())
                return dice

            def reset_states(self):
                self.intersection.assign(0.0)
                self.union.assign(0.0)

        # iacstudio: optional reuse of the frozen encoder in the Monte Carlo passes (set by the IAC Studio driver;
        # off by default, so the reference behaviour is unchanged).
        shapley_split = None
        if getattr(self, 'shapley_cache_encoder', False) and self.network.backbone_name == 'nnunet':
            shapley_split = Architect._split_at_cells(self.network)
            print('Shapley: encoder features reused across coalitions: {0}'.format(shapley_split is not None))

        # iacstudio: the Shapley functions are built once per search instead of in every epoch.
        # Created inside pruning_by_shapley_values, each epoch made new tf.function objects and
        # TensorFlow re-traced the whole supernet (single-threaded, GPU idle). The bodies are unchanged;
        # the masks are read from the network variables at call time, as before.
        max_zeros_per_segment = {
            (0, 1): 0,
            (2, 4): 1,
            (5, 8): 2,
            (9, 13): 3
        }

        @tf.function
        def random_edges_tf(mask):
            arr = tf.zeros_like(mask, dtype=tf.int32)
            arr = tf.tensor_scatter_nd_update(arr, [[0], [1]], [1, 1])

            def set_values(start, end):
                nonlocal arr
                indices = tf.where(mask[start:end + 1] == 1)[:, 0] + start
                ones = tf.random.uniform((), minval=2, maxval=tf.size(indices) + 1, dtype=tf.int32)
                current_zeros = tf.reduce_sum(1 - mask[start:end + 1])
                max_zeros = tf.constant(max_zeros_per_segment[(start, end)])

                def preserve_mask():
                    updated_arr = tf.cast(tf.tensor_scatter_nd_update(
                        arr,
                        tf.cast(tf.range(start, end + 1)[:, tf.newaxis], dtype=tf.int32),
                        tf.cast(mask[start:end + 1], dtype=tf.int32)
                    ), dtype=tf.int32)
                    return updated_arr

                def randomize_values():
                    selected_indices = tf.random.shuffle(indices)[:ones]
                    selected_indices_expanded = tf.expand_dims(selected_indices, axis=-1)
                    updated_arr = tf.cast(tf.tensor_scatter_nd_update(
                        arr,
                        tf.cast(selected_indices_expanded, dtype=tf.int32),
                        tf.ones_like(selected_indices, dtype=tf.int32)
                    ), dtype=tf.int32)
                    return updated_arr

                arr = tf.cond(current_zeros >= max_zeros, preserve_mask, randomize_values)

            set_values(2, 4)
            set_values(5, 8)
            set_values(9, 13)
            return arr

        @tf.function
        def random_operations_tf(op_mask, edges):
            arr = tf.zeros_like(op_mask, dtype=tf.int32)
            for i in tf.range(tf.shape(op_mask)[0]):
                if edges[i] == 1:
                    indices = tf.where(op_mask[i] == 1)[:, 0]
                    if tf.size(indices) > 1:
                        ones = tf.random.uniform((), minval=1, maxval=tf.size(indices) + 1, dtype=tf.int32)
                        shuffled_indices = tf.random.shuffle(indices)
                        selected_indices = shuffled_indices[:ones]
                        row_indices = tf.fill((tf.size(selected_indices),), i)
                        full_indices = tf.stack(
                            [tf.cast(row_indices, tf.int32), tf.cast(selected_indices, tf.int32)], axis=-1)
                        updates = tf.ones_like(selected_indices, dtype=tf.int32)
                        arr = tf.tensor_scatter_nd_update(
                            arr,
                            tf.cast(full_indices, dtype=tf.int32),
                            tf.cast(updates, dtype=tf.int32),
                        )
                    else:
                        arr = tf.tensor_scatter_nd_update(
                            arr,
                            tf.cast(tf.expand_dims(tf.range(i, i + 1), axis=-1), dtype=tf.int32),
                            tf.cast(tf.expand_dims(op_mask[i], axis=0), dtype=tf.int32)
                        )
            return arr

        @tf.function
        def compute_shapley_for_operation_tf(inputs, val_images, val_labels):
            val_images = tf.cast(val_images, tf.float32)
            val_labels = tf.cast(val_labels, tf.int32)

            edge = tf.cast(inputs[0], dtype=tf.int32)
            op = tf.cast(inputs[1], dtype=tf.int32)

            selected_edges = random_edges_tf(self.network.betas_weights_mask)
            selected_operations = random_operations_tf(self.network.alphas_weights_mask, selected_edges)

            selected_operations = tf.tensor_scatter_nd_update(
                selected_operations,
                tf.cast([[edge, op]], dtype=tf.int32),
                tf.constant([0], dtype=tf.int32)
            )
            selected_edges = tf.tensor_scatter_nd_update(
                selected_edges,
                tf.cast([[edge]], dtype=tf.int32),
                tf.cast([tf.reduce_any(tf.cast(selected_operations[edge], tf.bool))], dtype=tf.int32)
            )
            results = self.network.model((val_images, selected_operations, selected_edges), training=False)
            without_op_loss = self.loss_fn(val_labels, results)

            selected_operations = tf.tensor_scatter_nd_update(
                selected_operations,
                tf.cast([[edge, op]], dtype=tf.int32),
                tf.constant([1], dtype=tf.int32)
            )
            selected_edges = tf.tensor_scatter_nd_update(
                selected_edges,
                tf.cast([[edge]], dtype=tf.int32),
                tf.constant([1], dtype=tf.int32)
            )
            results = self.network.model((val_images, selected_operations, selected_edges), training=False)
            with_op_loss = self.loss_fn(val_labels, results)

            return without_op_loss - with_op_loss

        @tf.function
        def compute_shapley_for_operation_tf_with_ds(inputs, val_images, val_labels):
            def _multi_head_loss(images, targets, so, se):
                if shapley_split is not None:  # iacstudio: `images` holds the cached encoder features
                    results = shapley_split[1]([*images, so, se], training=False)
                else:
                    results = self.network.model((images, so, se), training=False)
                return Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)


            # iacstudio: map_structure, since `val_images` may be the list of cached encoder features
            val_images = tf.nest.map_structure(lambda x: tf.cast(x, tf.float32), val_images)
            val_labels = tf.nest.map_structure(lambda x: tf.cast(x, tf.int32), val_labels)

            edge = tf.cast(inputs[0], dtype=tf.int32)
            op = tf.cast(inputs[1], dtype=tf.int32)

            selected_edges = random_edges_tf(self.network.betas_weights_mask)
            selected_operations = random_operations_tf(self.network.alphas_weights_mask, selected_edges)

            selected_operations = tf.tensor_scatter_nd_update(
                selected_operations,
                tf.cast([[edge, op]], dtype=tf.int32),
                tf.constant([0], dtype=tf.int32)
            )
            selected_edges = tf.tensor_scatter_nd_update(
                selected_edges,
                tf.cast([[edge]], dtype=tf.int32),
                tf.cast([tf.reduce_any(tf.cast(selected_operations[edge], tf.bool))], dtype=tf.int32)
            )
            # results = self.network.model((val_images, selected_operations, selected_edges), training=False)
            # without_op_loss = self.loss_fn(val_labels, results)
            without_op_loss = _multi_head_loss(val_images, val_labels, selected_operations, selected_edges)

            selected_operations = tf.tensor_scatter_nd_update(
                selected_operations,
                tf.cast([[edge, op]], dtype=tf.int32),
                tf.constant([1], dtype=tf.int32)
            )
            selected_edges = tf.tensor_scatter_nd_update(
                selected_edges,
                tf.cast([[edge]], dtype=tf.int32),
                tf.constant([1], dtype=tf.int32)
            )
            # results = self.network.model((val_images, selected_operations, selected_edges), training=False)
            # with_op_loss = self.loss_fn(val_labels, results)
            with_op_loss = _multi_head_loss(val_images, val_labels, selected_operations, selected_edges)

            return without_op_loss - with_op_loss

        # iacstudio: one Monte Carlo sample (all analysed operations) runs as one graph instead of an eager map_fn
        # that called the per-operation function from Python, one operation after another.
        @tf.function(reduce_retracing=True)
        def shapley_sample_tf(ops, val_images, val_labels):
            return tf.map_fn(lambda x: compute_shapley_for_operation_tf(x, val_images, val_labels), ops,
                             fn_output_signature=tf.float32)

        @tf.function(reduce_retracing=True)
        def shapley_sample_tf_with_ds(ops, val_images, val_labels):
            if shapley_split is not None:  # iacstudio: frozen encoder evaluated once for all coalitions of the sample
                val_images = shapley_split[0](tf.cast(val_images, tf.float32), training=False)
            return tf.map_fn(lambda x: compute_shapley_for_operation_tf_with_ds(x, val_images, val_labels), ops,
                             fn_output_signature=tf.float32)

        def pruning_by_shapley_values(shapley_values, val_dataset, chart_betas_weights_mask, chart_alphas_weights_mask):

            def calculate_zscore(data):
                mean = np.mean(data)
                std_dev = np.std(data)
                z_scores = [(x - mean) / std_dev for x in data]
                return z_scores

            def detect_outliers_below_mean(data, mask, threshold=2):
                mean = np.mean(data)
                z_scores = calculate_zscore(data)
                outlier_indices = [i for i in range(len(z_scores)) if
                                   abs(z_scores[i]) > threshold and data[i] < mean and mask[i]]
                return outlier_indices

            def prune(values, mask_edges, mask_ops):
                alphas_weights_mask = self.network.alphas_weights_mask.numpy()
                betas_weights_mask = self.network.betas_weights_mask.numpy()
                edges_importance = [0] * self.network.num_edges
                ops_importance = [[0] * len(PRIMITIVES)] * self.network.num_edges
                num_ops_outliers = 0
                num_beta_outliers = 0
                for i, v in enumerate(mask_edges):
                    if v and sum(mask_ops[i]) > 1:
                        edges_importance[i] += np.sum(values[i])
                        ops_importance[i] += values[i] * mask_ops[i]
                        ops_outliers = detect_outliers_below_mean(ops_importance[i], mask_ops[i])
                        if sum(mask_ops[i]) > 1:
                            num_ops_outliers += len(ops_outliers)
                            for idx in ops_outliers:
                                alphas_weights_mask[i][idx] = 0.

                for (s, e) in [(2, 4), (5, 8), (9, 13)]:
                    if sum(mask_edges[s:e + 1]) > 2:
                        edges_outliers = detect_outliers_below_mean(edges_importance[s:e + 1], mask_edges[s:e + 1])
                        for idx in edges_outliers:
                            if s <= idx <= e and sum(mask_edges[s:e + 1]) > 2:
                                betas_weights_mask[idx] = 0.
                                num_beta_outliers += 1
                                for j in range(len(PRIMITIVES)):
                                    alphas_weights_mask[idx][j] = 0.

                def sorted_coordinates(matrix):
                    flattened_indices = np.argsort(matrix.flatten())
                    coordinates = np.unravel_index(flattened_indices, matrix.shape)
                    sorted_coordinates = list(zip(coordinates[0], coordinates[1]))
                    return sorted_coordinates

                if not num_ops_outliers:
                    print('No ops outliers detected')
                    ops_importance = np.array(ops_importance)
                    masked_ops_importance = np.where(mask_ops == 1, ops_importance, np.inf)
                    sorted_coordinates_ops = sorted_coordinates(masked_ops_importance)
                    for x, y in sorted_coordinates_ops:
                        non_zeros_on_edge = sum(mask_ops[x])
                        is_something_changed = False
                        if non_zeros_on_edge == 1:
                            for (s, e) in [(0, 1), (2, 4), (5, 8), (9, 13)]:
                                if s <= x <= e and sum(mask_edges[s:e + 1]) > 2:
                                    alphas_weights_mask[x][y] = 0.
                                    betas_weights_mask[x] = 0.
                                    num_beta_outliers += 1
                                    is_something_changed = True
                                    break
                        else:
                            is_something_changed = True
                            alphas_weights_mask[x][y] = 0.
                        mask_ops[x][y] = 0.

                        if is_something_changed:
                            break

                return alphas_weights_mask, betas_weights_mask

            alphas_weights_mask_np = self.network.alphas_weights_mask.numpy()
            betas_weights_mask_np = self.network.betas_weights_mask.numpy()

            ops_to_analyze = []
            for edge in range(2):
                if sum(alphas_weights_mask_np[edge]) > 1:
                    for op in range(len(PRIMITIVES)):
                        if alphas_weights_mask_np[edge][op]:
                            ops_to_analyze.append((edge, op))
                        else:
                            shapley_values[edge][op] = 0
                else:
                    for op in range(len(PRIMITIVES)):
                        if not alphas_weights_mask_np[edge][op]:
                            shapley_values[edge][op] = 0.

            for (s, e) in [(2, 4), (5, 8), (9, 13)]:
                for edge in range(s, e + 1):
                    if sum(betas_weights_mask_np[s:e + 1]) > 2:
                        for op in range(len(PRIMITIVES)):
                            if alphas_weights_mask_np[edge][op]:
                                ops_to_analyze.append((edge, op))
                            else:
                                shapley_values[edge][op] = 0.
                    else:
                        if sum(alphas_weights_mask_np[edge]) > 1:
                            for op in range(len(PRIMITIVES)):
                                if alphas_weights_mask_np[edge][op]:
                                    ops_to_analyze.append((edge, op))
                                else:
                                    shapley_values[edge][op] = 0.
                        else:
                            for op in range(len(PRIMITIVES)):
                                if not alphas_weights_mask_np[edge][op]:
                                    shapley_values[edge][op] = 0.

            tmp = []
            prog = SimpleProgressBar(
                name="Shapley for {0} operations:".format(len(ops_to_analyze)),
                total=self.monte_carlo_samples,
                training=False
            )
            for _ in range(self.monte_carlo_samples):
                val_images, val_labels = next(val_dataset)
                if self.network.backbone_name == 'nnunet':
                    results = shapley_sample_tf_with_ds(  # iacstudio: compiled sample (was an eager tf.map_fn)
                        tf.convert_to_tensor(ops_to_analyze), val_images, val_labels)
                else:
                    if len(val_labels) > 1:
                        val_labels = val_labels[0]
                    results = shapley_sample_tf(  # iacstudio: compiled sample (was an eager tf.map_fn)
                        tf.convert_to_tensor(ops_to_analyze), val_images, val_labels)
                tmp.extend(list(zip(ops_to_analyze, results)))
                prog.next_simple()
            prog.end_simple()
            results = {}
            for (node, op), value in tmp:
                if (node, op) not in results:
                    results[(node, op)] = []
                results[(node, op)].append(value)
            for (node, op), values in results.items():
                shapley_values[node][op] += np.mean(np.array(values), axis=0)
            alphas_weights_mask, betas_weights_mask = prune(shapley_values, self.network.betas_weights_mask.numpy(),
                                                            self.network.alphas_weights_mask.numpy())
            print("\n")
            print(betas_weights_mask)
            print(alphas_weights_mask)
            chart_betas_weights_mask += betas_weights_mask
            chart_alphas_weights_mask += alphas_weights_mask
            self.network.alphas_weights_mask.assign(alphas_weights_mask)
            self.network.betas_weights_mask.assign(betas_weights_mask)
            return np.sum(alphas_weights_mask) == self.network.num_nodes * 2, shapley_values

        filename, initial_epoch = get_best_search_weights_path(
            [f for f in os.listdir(self.results_path) if f.endswith('.h5')])
        if filename:
            weights_path = os.path.join(self.results_path, filename)
            self.network.load_weights(weights_path)

        ckpt = CustomModelCheckpoint(
            filepath_pattern=os.path.join(self.results_path, '{acc:.3f}_{epoch:02d}.weights.h5')
        )
        writer = tf.summary.create_file_writer(os.path.join(self.results_path, 'logs'))
        num_steps_per_epoch = len(train_dataset)
        search_finished = False
        test_dice_coef_value = 0
        train_dice_coef_metric, val_dice_coef_metric, test_dice_coef_metric = DiceCoefficient(), DiceCoefficient(), DiceCoefficient()
        train_loss_metric = tf.keras.metrics.Mean()

        ops_names = []
        for edge in range(14):
            for op in PRIMITIVES:
                ops_names.append('edge_{0}_{1}'.format(edge, op))
        header = ['Epoch'] + ops_names
        if not initial_epoch:
            with open(os.path.join(self.results_path, 'alphas_betas_values.csv'), mode='w', newline='') as file:
                csv_writer = csv.writer(file)
                csv_writer.writerow(header)

        val_dataset = iter(validation_dataset())
        shapley_values = None
        tmp_shapley_values = np.zeros((self.network.num_edges, len(PRIMITIVES)), dtype=np.float32)
        chart_betas_weights_mask = self.network.betas_weights_mask.numpy()
        chart_alphas_weights_mask = self.network.alphas_weights_mask.numpy()
        chart_shapley_values_start = np.zeros((self.network.num_edges, len(PRIMITIVES)), dtype=np.float32)
        chart_shapley_values_sum = np.zeros((self.network.num_edges, len(PRIMITIVES)), dtype=np.float32)
        chart_alphas_start = None
        chart_alphas_and_betas_start = None
        for epoch in range(initial_epoch, self.num_epochs + 1):
            prog = SimpleProgressBar(name="Epoch {0}/{1}:".format(epoch, self.num_epochs), total=num_steps_per_epoch,
                                     training=True)
            is_search_step = (epoch - 1) >= warming_up_epochs
            for step, (train_images, train_labels) in enumerate(train_dataset()):
                if self.network.backbone_name == 'nnunet':
                    if is_search_step:
                        results_labels = search_step_with_ds(train_images, train_labels)
                    else:
                        results_labels = weights_step_with_ds(train_images, train_labels)
                else:
                    if len(train_labels) > 1:
                        train_labels = train_labels[0]
                    if is_search_step:
                        results_labels = search_step(train_images, train_labels)
                    else:
                        results_labels = weights_step(train_images, train_labels)
                train_dice_coef_metric.update_state(train_labels, results_labels)
                train_loss_metric.update_state(
                    Architect._search_loss(train_labels, results_labels, self.loss_fn, self.loss_fns,
                                           self.loss_weights)
                )
                prog.next_simple()
            train_dice_coef_value = train_dice_coef_metric.result()
            train_loss_value = train_loss_metric.result()
            train_dice_coef_metric.reset_states()
            train_loss_metric.reset_state()
            val_loss_value, val_dice_coef_value = Architect._evaluate_search_dataset(
                self.network, validation_dataset, self.loss_fn, self.loss_fns, self.loss_weights
            )
            prog.end_simple(is_search_step, train_dice_coef_value, val_dice_coef_value, test_dice_coef_value, num_steps_per_epoch)
            if is_search_step:
                if epoch < 50 or shapley_values is None:
                    shapley_values = np.array([[0] * len(PRIMITIVES)] * self.network.num_edges, dtype=np.float32)
                search_finished, shapley_values = pruning_by_shapley_values(shapley_values, val_dataset,
                                                                            chart_betas_weights_mask,
                                                                            chart_alphas_weights_mask)
                tmp_shapley_values = shapley_values.copy()
                chart_shapley_values_sum += tmp_shapley_values
                if epoch - 1 == warming_up_epochs:
                    chart_shapley_values_start += tmp_shapley_values
                    chart_alphas_start = self.network.alphas_weights_mask.numpy()
                    chart_alphas_and_betas_start = self.network.betas_weights_mask.numpy()[:,
                                                   np.newaxis] * self.network.alphas_weights_mask.numpy()
                shapley_values *= 0.3  # alpha
            with writer.as_default():
                normal_cell = self.network.get_genotype_image()
                Architect.epoch_simple_summary_shapley(
                    train_dice_coef=train_dice_coef_value,
                    val_dice_coef=val_dice_coef_value,
                    test_dice_coef=test_dice_coef_value,
                    epoch=epoch,
                    genotype=self.network.get_genotype(),
                    expanded_genotype=self.network.get_expanded_genotype(),
                    shapley_genotype=self.network.get_genotype_shapley(),
                    shapley_values=tmp_shapley_values,
                    ops_mask=self.network.alphas_weights_mask.numpy(),
                    normal_cell=normal_cell,
                    train_loss=train_loss_value,
                    val_loss=val_loss_value,
                    alphas_weights=self.network.alphas_weights.numpy(),
                    betas_weights=self.network.betas_weights.numpy(),
                    alphas_betas_values=(self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy()),
                    topk_ops_text=Architect._topk_ops_text(
                        self.network.alphas_weights.numpy(),
                        self.network.betas_weights.numpy(),
                        self.network.alphas_weights_mask.numpy(),
                    ),
                )

            with open(os.path.join(self.results_path, 'alphas_betas_values.csv'), mode='a+', newline='') as f:
                csv_writer = csv.writer(f)
                row = [epoch] + list((self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy()).flatten())
                csv_writer.writerow(row)

            ckpt.save_weights(
                epoch,
                train_dice_coef_value,
                self.network.layers_to_save
            )
            if search_finished:
                plt.imshow(chart_alphas_weights_mask, cmap='Greens', aspect='auto')
                plt.colorbar()
                plt.savefig(os.path.join(self.results_path, 'ops_selection_proces.png'), dpi=300, bbox_inches='tight')
                plt.close()

                chart_betas_weights_mask = np.expand_dims(chart_betas_weights_mask, axis=0)
                plt.imshow(chart_betas_weights_mask, cmap='Greens', aspect='auto')
                plt.colorbar()
                plt.savefig(os.path.join(self.results_path, 'edges_selection_proces.png'), dpi=300, bbox_inches='tight')
                plt.close()

                data_list = chart_alphas_weights_mask.tolist()
                with open(os.path.join(self.results_path, 'ops_selection_proces.json'), 'w') as f:
                    json.dump(data_list, f, indent=4)

                data_list = chart_betas_weights_mask.tolist()
                with open(os.path.join(self.results_path, 'edges_selection_proces.json'), 'w') as f:
                    json.dump(data_list, f, indent=4)

                plt.imshow(chart_shapley_values_sum, cmap='Greens', aspect='auto')
                plt.colorbar()
                plt.savefig(os.path.join(self.results_path, 'shapley_values_sum.png'), dpi=300, bbox_inches='tight')
                plt.close()

                plt.imshow(chart_shapley_values_start, cmap='Greens', aspect='auto')
                plt.colorbar()
                plt.savefig(os.path.join(self.results_path, 'shapley_values_start.png'), dpi=300, bbox_inches='tight')
                plt.close()

                plt.imshow(chart_alphas_start, cmap='Greens', aspect='auto')
                plt.colorbar()
                plt.savefig(os.path.join(self.results_path, 'alphas_start.png'), dpi=300, bbox_inches='tight')
                plt.close()

                plt.imshow(chart_alphas_and_betas_start, cmap='Greens', aspect='auto')
                plt.colorbar()
                plt.savefig(os.path.join(self.results_path, 'alphas_and_betas_start.png'), dpi=300, bbox_inches='tight')
                plt.close()

                return epoch

    def fast_simple_search_base(self, train_dataset, validation_dataset, warming_up_epochs):
        @tf.function(reduce_retracing=True)
        def weights_step(inputs, targets):
            with tf.GradientTape() as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = self.loss_fn(targets, results)
            grads = tape.gradient(loss, self.network.cell_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            return results

        @tf.function(reduce_retracing=True)
        def search_step(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = self.loss_fn(targets, results)
            grads = tape.gradient(loss, self.network.cell_weights)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        @tf.function(reduce_retracing=True)
        def arch_step(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = self.loss_fn(targets, results)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        @tf.function(reduce_retracing=True)
        def weights_step_with_ds(inputs, targets):
            with tf.GradientTape() as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)
            grads = tape.gradient(loss, self.network.cell_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            return results

        @tf.function(reduce_retracing=True)
        def search_step_with_ds(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)
            grads = tape.gradient(loss, self.network.cell_weights)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.optimizer.apply_gradients(zip(grads, self.network.cell_weights))
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        @tf.function(reduce_retracing=True)
        def arch_step_with_ds(inputs, targets):
            with tf.GradientTape(persistent=True) as tape:
                results = self.network.model((inputs, *self.network.architecture_weights), training=True)
                loss = Architect._deep_supervision_loss(targets, results, self.loss_fns, self.loss_weights)
            grads_arch = tape.gradient(loss, self.network.architecture_weights)
            del tape
            self.architecture_optimizer.apply_gradients(zip(grads_arch, self.network.architecture_weights))
            return results

        class CustomModelCheckpoint:
            def __init__(self, filepath_pattern):
                super(CustomModelCheckpoint, self).__init__()
                self.filepath_pattern = filepath_pattern
                self.best_acc = 0.

            @staticmethod
            def delete_old_weights(dirname):
                items = os.listdir(dirname)
                for item in items:
                    if item.endswith('h5'):
                        os.remove(os.path.join(dirname, item))

            def save_weights(self, epoch, current_acc, layers_to_save):
                # if current_acc >= self.best_acc:
                self.best_acc = current_acc
                filepath = self.filepath_pattern.format(acc=current_acc, epoch=epoch)
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                if epoch % 5:
                    CustomModelCheckpoint.delete_old_weights(os.path.dirname(filepath))
                with h5py.File(filepath, 'w') as f:
                    for layer in layers_to_save:
                        if hasattr(layer, 'weights'):
                            for weight in layer.weights:
                                f.create_dataset(weight.path, data=weight)
                        else:
                            f.create_dataset(layer.name, data=layer.numpy())
                print('\nEpoch %05d: saving weights to %s' % (epoch, filepath))

        class DiceCoefficient(tf.keras.metrics.Metric):
            def __init__(self, name='dice_coefficient', **kwargs):
                super(DiceCoefficient, self).__init__(name=name, **kwargs)
                self.intersection = self.add_weight(name='intersection', initializer='zeros')
                self.union = self.add_weight(name='union', initializer='zeros')

            def update_state(self, y_true, y_pred, sample_weight=None):
                if isinstance(y_true, (tuple, list)):
                    y_true = y_true[-1]
                if isinstance(y_pred, (tuple, list)):
                    y_pred = y_pred[-1]
                y_true = tf.cast(y_true, self.dtype)
                y_pred = tf.cast(y_pred, self.dtype)
                y_pred = tf.round(y_pred)

                intersection = tf.reduce_sum(y_true * y_pred)
                union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred)

                self.intersection.assign_add(intersection)
                self.union.assign_add(union)

            def result(self):
                dice = (2 * self.intersection) / (self.union + tf.keras.backend.epsilon())
                return dice

            def reset_states(self):
                self.intersection.assign(0.0)
                self.union.assign(0.0)

        filename, initial_epoch = get_best_search_weights_path([f for f in os.listdir(self.results_path) if f.endswith('.h5')])
        if filename:
            weights_path = os.path.join(self.results_path, filename)
            self.network.load_weights(weights_path)

        ckpt = CustomModelCheckpoint(
            filepath_pattern=os.path.join(self.results_path, '{acc:.3f}_{epoch:02d}.weights.h5')
        )
        writer_tf = tf.summary.create_file_writer(os.path.join(self.results_path, 'logs'))
        num_steps_per_epoch = len(train_dataset)
        train_dice_coef_metric = DiceCoefficient()
        train_loss_metric = tf.keras.metrics.Mean()

        ops_names = []
        for edge in range(14):
            for op in PRIMITIVES:
                ops_names.append('edge_{0}_{1}'.format(edge, op))
        header = ['Epoch'] + ops_names
        if not initial_epoch:
            with open(os.path.join(self.results_path, 'alphas_betas_values.csv'), mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(header)

        val_dataset = iter(validation_dataset())
        for epoch in range(initial_epoch, self.num_epochs + 1):
            prog = SimpleProgressBar(name="Epoch {0}/{1}:".format(epoch, self.num_epochs), total=num_steps_per_epoch, training=True)
            is_search_step = (epoch - 1) >= warming_up_epochs
            for step, (train_images, train_labels) in enumerate(train_dataset()):
                if self.network.backbone_name == 'nnunet':
                    if is_search_step:
                        try:
                            val_images, val_labels = next(val_dataset)
                        except StopIteration:
                            prog.next_simple()
                            continue
                        _ = arch_step_with_ds(val_images, val_labels)
                        results_labels = weights_step_with_ds(train_images, train_labels)
                    else:
                        results_labels = weights_step_with_ds(train_images, train_labels)
                else:
                    if len(train_labels) > 1:
                        train_labels = train_labels[0]
                    if is_search_step:
                        try:
                            val_images, val_labels = next(val_dataset)
                            if len(val_labels) > 1:
                                val_labels = val_labels[0]
                        except StopIteration:
                            prog.next_simple()
                            continue
                        _ = arch_step(val_images, val_labels)
                        results_labels = weights_step(train_images, train_labels)
                    else:
                        results_labels = weights_step(train_images, train_labels)
                train_dice_coef_metric.update_state(train_labels, results_labels)
                train_loss_metric.update_state(
                    Architect._search_loss(train_labels, results_labels, self.loss_fn, self.loss_fns,
                                           self.loss_weights)
                )
                prog.next_simple()
            train_dice_coef_value = train_dice_coef_metric.result()
            train_loss_value = train_loss_metric.result()
            train_dice_coef_metric.reset_states()
            train_loss_metric.reset_state()
            val_loss_value, val_dice_coef_value = Architect._evaluate_search_dataset(
                self.network, validation_dataset, self.loss_fn, self.loss_fns, self.loss_weights
            )

            with writer_tf.as_default():
                Architect.epoch_simple_summary(
                    train_dice_coef=train_dice_coef_value,
                    epoch=epoch,
                    genotype=self.network.get_genotype(),
                    expanded_genotype=self.network.get_expanded_genotype(),
                    alphas_weights_mask=self.network.alphas_weights_mask.numpy(),
                    betas_weights_mask=self.network.betas_weights_mask.numpy(),
                    alphas_weights=self.network.alphas_weights.numpy(),
                    betas_weights=self.network.betas_weights.numpy(),
                    alphas_betas_values=(self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy()),
                    ops_mask=self.network.alphas_weights_mask.numpy(),
                    train_loss=train_loss_value,
                    val_loss=val_loss_value,
                    val_dice_coef=val_dice_coef_value,
                    topk_ops_text=Architect._topk_ops_text(
                        self.network.alphas_weights.numpy(),
                        self.network.betas_weights.numpy(),
                        self.network.alphas_weights_mask.numpy(),
                    ),
                )

            with open(os.path.join(self.results_path, 'alphas_betas_values.csv'), mode='a+', newline='') as f:
                writer = csv.writer(f)
                row = [epoch] + list((self.network.betas_weights.numpy()[..., np.newaxis] * self.network.alphas_weights.numpy()).flatten())
                writer.writerow(row)

            ckpt.save_weights(
                epoch,
                train_dice_coef_value,
                self.network.layers_to_save
            )

        return self.num_epochs

    @staticmethod
    def epoch_simple_summary(train_dice_coef, epoch, genotype, expanded_genotype, alphas_weights_mask,
                             betas_weights_mask, alphas_betas_values, ops_mask, cell_weights=None, train_loss=None,
                             val_loss=None, val_dice_coef=None, alphas_weights=None, betas_weights=None,
                             topk_ops_text=None):
        tf.summary.scalar('darts-search/epoch/train_dice_coef', train_dice_coef, step=epoch)
        if val_dice_coef is not None:
            tf.summary.scalar('darts-search/epoch/val_dice_coef', val_dice_coef, step=epoch)
        if train_loss is not None:
            tf.summary.scalar('darts-search/epoch/train_loss', train_loss, step=epoch)
        if val_loss is not None:
            tf.summary.scalar('darts-search/epoch/val_loss', val_loss, step=epoch)
        tf.summary.text('darts-search/epoch/genotype', str(genotype), step=epoch)
        tf.summary.text('darts-search/epoch/extended-genotype', str(expanded_genotype), step=epoch)
        if topk_ops_text is not None:
            tf.summary.text('darts-search/epoch/topk_ops', str(topk_ops_text), step=epoch)
        if alphas_weights is not None and betas_weights is not None:
            tf.summary.text(
                'darts-search/epoch/architecture_weights',
                Architect._architecture_weights_text(alphas_weights, betas_weights, alphas_weights_mask),
                step=epoch,
            )
        tf.summary.histogram('darts-search/epoch/alphas_mask', alphas_weights_mask, step=epoch)
        tf.summary.histogram('darts-search/epoch/betas_mask', betas_weights_mask, step=epoch)
        if alphas_weights is not None:
            tf.summary.histogram('darts-search/epoch/alphas', np.asarray(alphas_weights).reshape((-1)), step=epoch)
        if betas_weights is not None:
            tf.summary.histogram('darts-search/epoch/betas', np.asarray(betas_weights).reshape((-1)), step=epoch)
        tf.summary.histogram('darts-search/epoch/alphas_betas_values', alphas_betas_values.reshape((-1)), step=epoch)
        tf.summary.image('darts-search/epoch/alphas_betas_matrix',
                         np.expand_dims(np.expand_dims(alphas_betas_values, axis=0), axis=-1), step=epoch)
        tf.summary.image('darts-search/epoch/ops_mask', np.expand_dims(np.expand_dims(ops_mask, axis=0), axis=-1),
                         step=epoch)
        if cell_weights:
            for v in cell_weights:
                tf.summary.histogram(v.name, v, step=epoch)

    @staticmethod
    def epoch_simple_summary_shapley(train_dice_coef, val_dice_coef, test_dice_coef, epoch, genotype, expanded_genotype,
                             shapley_genotype, shapley_values, ops_mask, normal_cell, cell_weights=None,
                             train_loss=None, val_loss=None, alphas_weights=None, betas_weights=None,
                             alphas_betas_values=None, topk_ops_text=None):
        tf.summary.scalar('darts-search/epoch/train_dice_coef', train_dice_coef, step=epoch)
        tf.summary.scalar('darts-search/epoch/val_dice_coef', val_dice_coef, step=epoch)
        tf.summary.scalar('darts-search/epoch/test_dice_coef', test_dice_coef, step=epoch)
        if train_loss is not None:
            tf.summary.scalar('darts-search/epoch/train_loss', train_loss, step=epoch)
        if val_loss is not None:
            tf.summary.scalar('darts-search/epoch/val_loss', val_loss, step=epoch)
        tf.summary.text('darts-search/epoch/genotype', str(genotype), step=epoch)
        tf.summary.text('darts-search/epoch/extended-genotype', str(expanded_genotype), step=epoch)
        tf.summary.text('darts-search/epoch/shapley-genotype', str(shapley_genotype), step=epoch)
        if topk_ops_text is not None:
            tf.summary.text('darts-search/epoch/topk_ops', str(topk_ops_text), step=epoch)
        if alphas_weights is not None and betas_weights is not None:
            tf.summary.text(
                'darts-search/epoch/architecture_weights',
                Architect._architecture_weights_text(alphas_weights, betas_weights, ops_mask),
                step=epoch,
            )
        tf.summary.image('darts-search/epoch/normal_cell', data=normal_cell[tf.newaxis, ...], step=epoch)
        tf.summary.histogram('darts-search/epoch/shapley_values', shapley_values, step=epoch)
        if alphas_weights is not None:
            tf.summary.histogram('darts-search/epoch/alphas', np.asarray(alphas_weights).reshape((-1)), step=epoch)
        if betas_weights is not None:
            tf.summary.histogram('darts-search/epoch/betas', np.asarray(betas_weights).reshape((-1)), step=epoch)
        if alphas_betas_values is not None:
            tf.summary.histogram('darts-search/epoch/alphas_betas_values', alphas_betas_values.reshape((-1)), step=epoch)
            tf.summary.image('darts-search/epoch/alphas_betas_matrix',
                             np.expand_dims(np.expand_dims(alphas_betas_values, axis=0), axis=-1), step=epoch)
        tf.summary.image('darts-search/epoch/ops_mask', np.expand_dims(np.expand_dims(ops_mask, axis=0), axis=-1),
                         step=epoch)
        if cell_weights:
            for v in cell_weights:
                tf.summary.histogram(v.name, v, step=epoch)
