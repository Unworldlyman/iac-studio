import os

import tensorflow as tf

from src.cnn.utils.utils import get_best_weights_path, get_weights_in_dir


class KeepBestCheckpointOnly(tf.keras.callbacks.Callback):
    def __init__(self, checkpoints_dir, cleanup_interval=5):
        super().__init__()
        self.checkpoints_dir = checkpoints_dir
        self.cleanup_interval = int(cleanup_interval)

    def on_epoch_end(self, epoch, logs=None):
        if self.cleanup_interval <= 0:
            return
        if (epoch + 1) % self.cleanup_interval != 0:
            return
        self._cleanup()

    def on_train_end(self, logs=None):
        self._cleanup()

    def _cleanup(self):
        if not os.path.isdir(self.checkpoints_dir):
            return

        filenames = get_weights_in_dir(self.checkpoints_dir)
        if len(filenames) <= 1:
            return

        valid_filenames = []
        for filename in filenames:
            try:
                get_best_weights_path([filename])
                valid_filenames.append(filename)
            except Exception:
                continue

        if len(valid_filenames) <= 1:
            return

        best_filename = get_best_weights_path(valid_filenames)
        for filename in valid_filenames:
            if filename == best_filename:
                continue
            os.remove(os.path.join(self.checkpoints_dir, filename))
