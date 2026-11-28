import os

import tensorflow as tf


def build_training_log_callbacks_3d(result_path):
    csv_path = os.path.join(result_path, "training_log.csv")
    return [
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(result_path, "logs"),
            histogram_freq=0,
            write_graph=False,
            update_freq="epoch",
        ),
        tf.keras.callbacks.CSVLogger(
            filename=csv_path,
            append=os.path.exists(csv_path),
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
