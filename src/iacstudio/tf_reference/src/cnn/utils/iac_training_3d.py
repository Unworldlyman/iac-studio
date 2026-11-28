import tensorflow as tf


def _resolve_lr_schedule(runtime):
    lr_schedule = str(runtime.get("iac_train_lr_schedule", "plateau")).lower()
    if lr_schedule not in {"constant", "cosine", "plateau"}:
        raise ValueError(
            f"Unsupported iac_train_lr_schedule={lr_schedule}. "
            "Use one of: constant, cosine, plateau."
        )
    return lr_schedule


class WarmUpThenCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_lr, min_lr, warmup_steps, total_steps):
        super().__init__()
        self.initial_lr = float(initial_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(max(0, warmup_steps))
        self.total_steps = int(max(1, total_steps))
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        self.cosine_fn = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=self.initial_lr,
            decay_steps=decay_steps,
            alpha=self.min_lr / max(self.initial_lr, 1e-12),
        )

    def __call__(self, step):
        step_i = tf.cast(step, tf.int32)
        step_f = tf.cast(step, tf.float32)
        if self.warmup_steps <= 0:
            return self.cosine_fn(step_i)
        warmup_lr = (step_f / float(self.warmup_steps)) * self.initial_lr
        cosine_lr = self.cosine_fn(tf.maximum(step_i - self.warmup_steps, 0))
        return tf.where(step_i < self.warmup_steps, warmup_lr, cosine_lr)

    def get_config(self):
        return {
            "initial_lr": self.initial_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
        }


def build_iac_train_optimizer_3d(runtime, steps_per_epoch):
    initial_lr = float(runtime.get("iac_train_learning_rate", 1e-4))
    min_lr = float(runtime.get("iac_train_min_learning_rate", 1e-5))
    weight_decay = float(runtime.get("iac_train_weight_decay", 0.0))
    epochs = int(runtime["epochs"])
    total_steps = max(1, epochs * max(1, int(steps_per_epoch)))
    warmup_fraction = float(runtime.get("iac_train_warmup_fraction", 0.1))
    warmup_steps = int(total_steps * max(0.0, min(1.0, warmup_fraction)))
    lr_schedule = _resolve_lr_schedule(runtime)

    if lr_schedule == "cosine" or (
        "iac_train_lr_schedule" not in runtime and bool(runtime.get("iac_train_use_cosine_decay", True))
    ):
        learning_rate = WarmUpThenCosine(
            initial_lr=initial_lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        )
    else:
        learning_rate = initial_lr

    if bool(runtime.get("iac_train_use_adamw", False)):
        return tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            clipnorm=1.0,
        )

    return tf.keras.optimizers.Adam(
        learning_rate=learning_rate,
        clipnorm=1.0,
    )


def build_iac_train_callbacks_3d(runtime):
    callbacks = []
    lr_schedule = _resolve_lr_schedule(runtime)
    if lr_schedule == "plateau":
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=float(runtime.get("iac_train_plateau_factor", 0.5)),
                patience=int(runtime.get("iac_train_plateau_patience", 20)),
                min_delta=float(runtime.get("iac_train_plateau_min_delta", 1e-4)),
                min_lr=float(runtime.get("iac_train_min_learning_rate", 1e-5)),
                verbose=1,
            )
        )
    if bool(runtime.get("iac_train_early_stopping", True)):
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=int(runtime.get("iac_train_early_stopping_patience", 60)),
            restore_best_weights=True,
            verbose=1,
        ))
    return callbacks


def describe_iac_train_optimizer_3d(runtime, steps_per_epoch):
    epochs = int(runtime["epochs"])
    total_steps = max(1, epochs * max(1, int(steps_per_epoch)))
    warmup_fraction = float(runtime.get("iac_train_warmup_fraction", 0.1))
    return {
        "optimizer": "AdamW" if bool(runtime.get("iac_train_use_adamw", False)) else "Adam",
        "learning_rate": float(runtime.get("iac_train_learning_rate", 1e-4)),
        "min_learning_rate": float(runtime.get("iac_train_min_learning_rate", 1e-5)),
        "weight_decay": float(runtime.get("iac_train_weight_decay", 0.0)),
        "lr_schedule": _resolve_lr_schedule(runtime),
        "cosine_decay": bool(runtime.get("iac_train_use_cosine_decay", True)),
        "warmup_fraction": warmup_fraction,
        "warmup_steps": int(total_steps * max(0.0, min(1.0, warmup_fraction))),
        "total_steps": total_steps,
        "plateau_factor": float(runtime.get("iac_train_plateau_factor", 0.5)),
        "plateau_patience": int(runtime.get("iac_train_plateau_patience", 20)),
        "plateau_min_delta": float(runtime.get("iac_train_plateau_min_delta", 1e-4)),
        "early_stopping": bool(runtime.get("iac_train_early_stopping", True)),
        "early_stopping_patience": int(runtime.get("iac_train_early_stopping_patience", 60)),
    }
