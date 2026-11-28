import collections
import numpy as np
import pandas as pd
import tensorflow as tf
import os

try:
    from medpy.metric.binary import hd95
except ImportError:
    hd95 = None
    print("UWAGA: Zainstaluj pakiet medpy (pip install medpy), aby liczyć HD95!")

from src.cnn.utils.dataset.consts import TFRecordFields
from src.cnn.utils.progress_bar import SimpleProgressBar

def eval_per_patient_hd95_only(
        dataset_iter_fn,
        model,
        num_classes: int,
        dataset_name: str,
        method_name: str,
        bg_class: int = 0,
        save_csv_path: str = None,
):
    """
    Zbiera predykcje i ground truth per pacjent, składa je w pełne wolumeny 3D
    i liczy wyłącznie metrykę HD95 (per klasa oraz fg_mean).
    Zwraca DataFrame z wierszami: (dataset, patient_id, method, class, hd95).
    """

    # Słownik do zbierania plasterków pacjentów w celu odtworzenia wolumenu 3D
    Acc = collections.defaultdict(lambda: {
        "pred_slices": [],
        "gt_slices": []
    })

    prog = SimpleProgressBar(
        name="Eval HD95 {0}/{1}:".format(dataset_name, method_name),
        total=len(dataset_iter_fn) + 1,
        training=False
    )

    @tf.function(jit_compile=False)
    def infer_argmax(x):
        y = model(x, training=False)
        if isinstance(y, (tuple, list)):
            y = y[-1]
        return tf.argmax(y, axis=-1)

    # ---------------------------------------------------------
    # 1. PĘTLA INFERENCYJNA (Zbieranie plasterków)
    # ---------------------------------------------------------
    for x, y_true, meta in dataset_iter_fn(meta=True):
        pred_lbl = infer_argmax(x)  # (N,H,W) int
        y_true_oh = y_true[-1] if isinstance(y_true, (tuple, list)) else y_true  # (N,H,W,C)

        # Konwersja z one-hot do zintegrowanych labeli (N,H,W)
        y_true_lbl_np = tf.argmax(y_true_oh, axis=-1).numpy()
        pred_lbl_np = pred_lbl.numpy()

        # Pobranie ID pacjentów
        pids = [p.decode("utf-8") for p in meta[TFRecordFields.filename].numpy()]

        # Zapisanie plasterków do słownika
        for i, pid in enumerate(pids):
            Acc[pid]["pred_slices"].append(pred_lbl_np[i])
            Acc[pid]["gt_slices"].append(y_true_lbl_np[i])

        prog.next()
    prog.end()

    # ---------------------------------------------------------
    # 2. OBLICZANIE HD95 NA WOLUMENACH 3D
    # ---------------------------------------------------------
    rows = []

    for pid, d in Acc.items():
        full_pred = np.array(d["pred_slices"]) # (Num_Slices, H, W)
        full_gt = np.array(d["gt_slices"])     # (Num_Slices, H, W)

        hd95_vals = {}
        valid_hds = []

        for c in range(num_classes):
            if c == bg_class:
                continue

            pred_c = (full_pred == c)
            gt_c = (full_gt == c)

            # Sprawdzenie, czy klasa fizycznie występuje w Ground Truth u tego pacjenta
            gt_present = np.any(gt_c)

            # Logika dla HD95
            if np.sum(pred_c) == 0 and np.sum(gt_c) == 0:
                h_val = 0.0 # Obie maski puste = idealne dopasowanie (brak błędu)
            elif np.sum(pred_c) == 0 or np.sum(gt_c) == 0:
                h_val = float("nan") # Jedna maska pusta = brak punktów wspólnych do policzenia dystansu
            else:
                if hd95 is not None:
                    h_val = float(hd95(pred_c, gt_c))
                else:
                    h_val = float("nan")

            hd95_vals[c] = h_val

            # Jeśli klasa była w GT i udało się policzyć HD95, dodaj do puli do uśrednienia
            if gt_present and not np.isnan(h_val):
                valid_hds.append(h_val)

            # Zapisz wiersz dla konkretnej klasy
            rows.append({
                "dataset": dataset_name,
                "patient_id": pid,
                "method": method_name,
                "class": c,
                "hd95": h_val
            })

        # Obliczenie fg_mean dla HD95 po klasach obecnych w Ground Truth
        fg_mean_hd95 = float(np.mean(valid_hds)) if len(valid_hds) > 0 else float("nan")

        # Zapisz wiersz dla średniej foreground (fg_mean)
        rows.append({
            "dataset": dataset_name,
            "patient_id": pid,
            "method": method_name,
            "class": "fg_mean",
            "hd95": fg_mean_hd95
        })

    # ---------------------------------------------------------
    # 3. ZAPIS DO CSV
    # ---------------------------------------------------------
    df = pd.DataFrame(rows)
    if save_csv_path:
        os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
        df.to_csv(save_csv_path, index=False)

    return df