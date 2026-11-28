"""TensorFlow implementation of compound Dice + Cross‑Entropy loss used in nnU‑Net v2.

Changes (2025‑07‑28)
--------------------
*   Added public alias **`compound_loss`** that instantiates :class:`CompoundLoss`,
    so that `from nnunet_v2_tf_losses import compound_loss` works as in PyTorch
    version.
*   Added explicit re‑export of :class:`CompoundLoss` in ``__all__``.

Features
--------
* **Soft‑Dice** computed on *probabilities* (after Softmax) for each class except background.
* **Categorical Cross‑Entropy** added with a tunable weight.
* **Deep‑supervision (DS)**: arbitrary number of auxiliary outputs, with automatically
  generated weights that follow the nnU‑Net v2 scheme `[1, 1/2, 1/4, ...]` and are
  normalised to sum to 1.
* **Masking pustych klas** – Dice i CE dla klasy, która nie występuje w batchu, nie
  wpływają na średnią (tak samo jak w nnU‑Necie; w oryginalnym kodzie Dice
  takiej klasy jest = 1, ale w uśrednieniu stoi zerowa waga).
* **Mixed precision friendly** (`eps = 1e‑5`).

Public API
----------
``build_nnunet_loss`` – returns lists ready for ``model.compile``.
``compound_loss``    – factory function returning a single :class:`CompoundLoss`.
``CompoundLoss``     – loss class itself (advanced use).

Example
~~~~~python
from nnunet_v2_tf_losses import build_nnunet_loss

losses, loss_weights, metrics = build_nnunet_loss(num_classes=4, ds_depth=4)
model.compile(optimizer=Adam(1e-4, clipnorm=1.),
              loss=losses,
              loss_weights=loss_weights,
              metrics=metrics)
~~~~~
"""
from __future__ import annotations

from typing import Callable, List

import tensorflow as tf

__all__ = [
    "soft_dice",
    "categorical_ce",
    "CompoundLoss",
    "compound_loss",  # public factory alias
    "build_nnunet_loss",
]


def soft_dice(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    eps: float = 1e-5,
    exclude_background: bool = True,
) -> tf.Tensor:
    """Soft‑Dice metric *per sample*, averaged over present classes."""
    y_pred = tf.cast(y_pred, y_true.dtype)  # iacstudio: float16 outputs under the mixed_float16 policy
    if exclude_background:
        y_true = y_true[..., 1:]
        y_pred = y_pred[..., 1:]

    axes = tf.range(1, tf.rank(y_true) - 1)  # sum over spatial dims
    tp = tf.reduce_sum(y_true * y_pred, axis=axes)
    fp = tf.reduce_sum(y_pred, axis=axes) - tp
    fn = tf.reduce_sum(y_true, axis=axes) - tp

    denom = 2.0 * tp + fp + fn
    dice = (2.0 * tp + eps) / (denom + eps)

    non_empty_cls = tf.cast(denom > 0., tf.float32)  # (B, C-1)
    non_empty_batch = tf.cast(tf.reduce_sum(non_empty_cls, axis=1) > 0., tf.float32)  # (B,)

    dice = tf.where(non_empty_cls > 0., dice, tf.zeros_like(dice))
    dice_per_batch = tf.reduce_sum(dice, axis=1) / tf.maximum(tf.reduce_sum(non_empty_cls, axis=1), 1)

    return tf.reduce_sum(dice_per_batch * non_empty_batch) / tf.maximum(tf.reduce_sum(non_empty_batch), 1)


def categorical_ce(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_pred = tf.cast(y_pred, y_true.dtype)  # iacstudio: float16 outputs under the mixed_float16 policy
    loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    return tf.reduce_mean(loss)


class CompoundLoss(tf.keras.losses.Loss):
    """Dice + Cross‑Entropy loss used in nnU‑Net v2 (single output)."""

    def __init__(self, num_classes: int, w_dice: float = 0.5, eps: float = 1e-5):
        super().__init__(reduction=tf.keras.losses.Reduction.SUM)
        self.num_classes = num_classes
        self.w_dice = w_dice
        self.eps = eps

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor):  # noqa: N802
        dice_val = soft_dice(y_true, y_pred, eps=self.eps)
        ce_val = categorical_ce(y_true, y_pred)
        return self.w_dice * (1.0 - dice_val) + (1.0 - self.w_dice) * ce_val

    def get_config(self):
        return {"num_classes": self.num_classes, "w_dice": self.w_dice, "eps": self.eps}


def compound_loss(num_classes: int, w_dice: float = 0.5, eps: float = 1e-5) -> CompoundLoss:
    """Factory alias for Keras API parity with nnU‑Net v2."""
    return CompoundLoss(num_classes, w_dice=w_dice, eps=eps)


def _ds_weights(n: int) -> List[float]:
    w = [1 / (2 ** i) for i in range(n)]
    s = sum(w)
    return [vi / s for vi in w]


def build_nnunet_loss(
    num_classes: int,
    ds_depth: int,
    w_dice: float = 0.5,
    eps: float = 1e-5,
):
    """Return ``losses, loss_weights, metrics`` lists for ``model.compile``."""
    losses = [CompoundLoss(num_classes, w_dice=w_dice, eps=eps)] * ds_depth
    loss_weights = _ds_weights(ds_depth)[::-1]
    dice_metric = lambda y_true, y_pred: soft_dice(y_true, y_pred, eps=eps)
    metrics = [["accuracy", dice_metric] for _ in range(ds_depth)]

    return losses, loss_weights, metrics
