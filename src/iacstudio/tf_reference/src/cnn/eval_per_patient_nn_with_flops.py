import collections, numpy as np, pandas as pd
import tensorflow as tf
from typing import Dict
from src.cnn.utils.dataset.consts import TFRecordFields
from src.cnn.utils.progress_bar import SimpleProgressBar

import os
import time
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph
from tensorflow.python.profiler.model_analyzer import profile
from tensorflow.python.profiler.option_builder import ProfileOptionBuilder


def eval_per_patient_nn(
    dataset_iter_fn,
    model,
    num_classes: int,
    dataset_name: str,
    method_name: str,
    bg_class: int = 0,
    save_csv_path: str = None,
    model_stats_csv_path: str = None,
    measure_latency_runs: int = 50,
):
    """
    Zbiera statystyki per pacjent: TP_c, A_c, B_c (po wszystkich próbkach pacjenta),
    liczy Dice per-klasa (bez tła) i mean-foreground Dice per pacjent.
    Zwraca DataFrame z wierszami: (dataset, patient_id, method, class, dice) + (class='fg_mean').

    Dodatkowo (opcjonalnie):
    - zapisuje statystyki modelu (liczba parametrów, FLOPs, latency) do CSV,
      jeśli podano `model_stats_csv_path`.
    """

    # ---------------------------------------------------------
    # NOWE: statystyki modelu (parametry, FLOPs, latency)
    # ---------------------------------------------------------
    if model_stats_csv_path is not None:
        # Pobierz jedną paczkę bez meta, żeby mieć przykładowe wejście
        ds_no_meta = dataset_iter_fn(meta=False)
        x0 = None
        for batch in ds_no_meta:
            # Zakładam, że batch = (x, y) lub (x, y, ...)
            if isinstance(batch, (tuple, list)):
                x0 = batch[0]
            else:
                x0 = batch
            break

        if x0 is None:
            raise RuntimeError("Nie udało się pobrać przykładowej paczki do statystyk modelu.")

        # Upewnij się, że mamy tensora
        x0 = tf.convert_to_tensor(x0)

        # Liczba parametrów
        try:
            num_params = int(model.count_params())
        except Exception:
            num_params = 0
            for v in model.trainable_variables + model.non_trainable_variables:
                num_params += int(np.prod(v.shape))

        # FLOPs – zamrażamy model do grafu
        flops = None
        try:
            input_spec = tf.TensorSpec(shape=x0.shape, dtype=x0.dtype)
            concrete_func = tf.function(model).get_concrete_function(input_spec)

            # zamiana zmiennych na stałe + dostęp do grafu
            frozen_func, _ = convert_variables_to_constants_v2_as_graph(concrete_func)

            run_meta = tf.compat.v1.RunMetadata()
            opts = ProfileOptionBuilder.float_operation()

            flops_res = profile(
                graph=frozen_func.graph,
                run_meta=run_meta,
                cmd="scope",  # albo "op"
                options=opts,
            )
            flops = int(flops_res.total_float_ops)
        except Exception as e:
            # Jak coś pójdzie nie tak, po prostu zostawiamy flops = None
            flops = None

        # Latency – używamy tego samego infer_argmax co w eval (z warmupem)
        @tf.function(jit_compile=False)
        def infer_argmax_latency(x):
            y = model(x, training=False)
            if isinstance(y, (tuple, list)):
                y = y[-1]
            return tf.argmax(y, axis=-1)

        # Warmup – wyrzucamy overhead pierwszych przebiegów
        for _ in range(10):
            _ = infer_argmax_latency(x0)

        # Pomiar
        t0 = time.time()
        for _ in range(measure_latency_runs):
            _ = infer_argmax_latency(x0)
        t1 = time.time()

        latency_batch = (t1 - t0) / float(measure_latency_runs)  # sekundy na batch
        bs = int(x0.shape[0])
        latency_per_sample = latency_batch / float(bs) if bs > 0 else float("nan")

        # Zapis do CSV
        stats_row = {
            "dataset": dataset_name,
            "method": method_name,
            "batch_size": bs,
            "num_params": num_params,
            "flops": flops,
            "latency_batch_sec": latency_batch,
            "latency_sample_sec": latency_per_sample,
        }
        df_stats = pd.DataFrame([stats_row])

        # append z nagłówkiem tylko, gdy plik nie istnieje
        header = not os.path.exists(model_stats_csv_path)
        df_stats.to_csv(model_stats_csv_path, mode="a", header=header, index=False)

    # ---------------------------------------------------------
    # Oryginalna część: akumulacja statystyk per pacjent
    # ---------------------------------------------------------

    Acc = collections.defaultdict(lambda: {
        "tp": np.zeros(num_classes, dtype=np.float64),
        "a":  np.zeros(num_classes, dtype=np.float64),
        "b":  np.zeros(num_classes, dtype=np.float64),
    })

    prog = SimpleProgressBar(
        name="Eval {0}/{1}/{2}:".format(dataset_name, 'nnunet', method_name),
        total=len(dataset_iter_fn) + 1,
        training=False
    )

    @tf.function(jit_compile=False)
    def infer_argmax(x):
        y = model(x, training=False)
        if isinstance(y, (tuple, list)):
            y = y[-1]
        return tf.argmax(y, axis=-1)

    for x, y_true, meta in dataset_iter_fn(meta=True):
        pred_lbl = infer_argmax(x)  # (N,H,W) int
        y_true_oh = y_true[-1] if isinstance(y_true, (tuple, list)) else y_true  # (N,H,W,C)
        y_pred_oh = tf.one_hot(pred_lbl, depth=num_classes, dtype=y_true_oh.dtype)

        tp = tf.reduce_sum(y_true_oh * y_pred_oh, axis=[1, 2])  # (N,C)
        a = tf.reduce_sum(y_true_oh, axis=[1, 2])                # (N,C)
        b = tf.reduce_sum(y_pred_oh, axis=[1, 2])                # (N,C)

        tp_np, a_np, b_np = tp.numpy(), a.numpy(), b.numpy()
        pids = [p.decode("utf-8") for p in meta[TFRecordFields.filename].numpy()]

        for i, pid in enumerate(pids):
            Acc[pid]["tp"] += tp_np[i]
            Acc[pid]["a"] += a_np[i]
            Acc[pid]["b"] += b_np[i]

        prog.next()
    prog.end()

    rows = []
    eps = 1e-7
    for pid, d in Acc.items():
        tp = d["tp"]
        a = d["a"]
        b = d["b"]
        """
        denom = a + b
        dice_c = (2.0 * tp + eps) / (denom + eps)

        fg_mask = np.ones(num_classes, dtype=bool)
        fg_mask[bg_class] = False
        valid = fg_mask & (denom > 0)
        fg_mean = float(np.mean(dice_c[valid])) if np.any(valid) else float("nan")
        """
        denom = a + b
        dice_c = (2.0 * tp + eps) / (denom + eps)

        fg_mask = np.ones(num_classes, dtype=bool)
        fg_mask[bg_class] = False

        # foreground definiujemy WYŁĄCZNIE po GT:
        gt_present = fg_mask & (a > 0)

        if np.any(gt_present):
            fg_mean = float(np.mean(dice_c[gt_present]))
        else:
            fg_mean = float("nan")  # pacjent bez żadnego foregroundu w GT

        for c in range(num_classes):
            if c == bg_class:
                continue
            rows.append({
                "dataset": dataset_name,
                "patient_id": pid,
                "method": method_name,
                "class": c,
                "dice": float(dice_c[c])
            })

        rows.append({
            "dataset": dataset_name,
            "patient_id": pid,
            "method": method_name,
            "class": "fg_mean",
            "dice": fg_mean
        })

    df = pd.DataFrame(rows)
    if save_csv_path:
        df.to_csv(save_csv_path, index=False)
    return df
