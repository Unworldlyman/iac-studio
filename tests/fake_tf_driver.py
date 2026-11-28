"""Stand-in for ``iacstudio/tf_bridge/driver.py`` used by the tests (no TensorFlow needed).

It writes the files that the TF reference implementation produces (weights, genotype.txt, alphas_betas_values.csv,
training_log.csv, per-patient CSVs, model stats) in the same layout, so that the bridge runner, the result import and
the summary are exercised end to end.
"""

import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iacstudio.tf_bridge.driver import DONE, RUNNING, _split_ids  # noqa: E402

GENO = ("Genotype(normal=[('sep_conv_3x3', 0, 0), ('dil_conv_3x3', 0, 1), ('sep_conv_5x5', 1, 2), ('skip_connect', 1, 0), "
        "('max_pool_3x3', 2, 1), ('dil_conv_5x5', 2, 3), ('avg_pool_3x3', 3, 1), ('sep_conv_3x3', 3, 4)], "
        "normal_concat=range(2, 6))")
OPS = ["skip_connect", "max_pool_3x3", "avg_pool_3x3", "dil_conv_3x3", "dil_conv_5x5", "sep_conv_3x3", "sep_conv_5x5"]


def model_dir(job, *parts):
    return os.path.join(job["results_path"], job["dataset_name"], "nnunet3d" if job["dim"] == 3 else "nnunet", *parts)


def weights(path, loss=0.5):
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, f"{loss:.3f}_02.weights.h5"), "w").close()


def training_log(path, epochs):
    with open(os.path.join(path, "training_log.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "loss", "val_loss", "val_ds_0_dice_coef"])
        for e in range(epochs):
            w.writerow([e, 1.0 / (e + 1), 1.1 / (e + 1), 0.5 + 0.1 * e])


def main():
    job = json.load(open(sys.argv[1]))
    stage = job["stage"]
    md = job.get("marker_dir")
    if md:
        os.makedirs(md, exist_ok=True)
        open(os.path.join(md, RUNNING.format(stage=stage)), "w").write("{}")
    if os.environ.get("FAKE_TF_SLEEP") and stage == "search":
        time.sleep(float(os.environ["FAKE_TF_SLEEP"]))
    result = {}
    if stage == "info":
        result = {"tensorflow": "fake", "gpus": [], "python": sys.version.split()[0]}
    elif stage == "build":
        cases = sorted(os.listdir(job["data_dir"]))
        tr, ev, te = _split_ids(cases, job)
        sub = "tfrecords-3d" if job["dim"] == 3 else "tfrecords"
        out = os.path.join(job["tfrecords_path"], job["dataset_name"], sub)
        for d in (out, out + "-search"):
            os.makedirs(d, exist_ok=True)
            for k in ("train", "eval", "test"):
                open(os.path.join(d, k + ".tfrecords"), "w").close()
        json.dump({"train": tr, "eval": ev, "test": te}, open(os.path.join(out, "cases.json"), "w"))
        result = {"case_ids": {"train": tr, "eval": ev, "test": te}}
    elif stage == "reference":
        d = model_dir(job, "trained-u-net")
        weights(d)
        training_log(d, job["epochs"])
    elif stage == "search":
        d = model_dir(job, f"search-iac-{job['mode']}")
        os.makedirs(os.path.join(d, "init_weights"), exist_ok=True)
        open(os.path.join(d, "init_weights", "1.000_00.weights.h5"), "w").close()
        epochs = job["epochs"] if job["mode"] == "base" else max(2, job["epochs"] // 2)
        with open(os.path.join(d, "alphas_betas_values.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Epoch"] + [f"edge_{e}_{o}" for e in range(14) for o in OPS])
            for ep in range(1, epochs + 1):
                w.writerow([ep] + [0.1 + 0.01 * ((e * 7 + o) % 5) for e in range(14) for o in range(7)])
        open(os.path.join(d, "genotype.txt"), "w").write(GENO + "\n")
    elif stage == "export_search":
        d = job["search_dir"]
        rows = list(csv.reader(open(os.path.join(d, "alphas_betas_values.csv"))))[1:]
        hist = [{"epoch": int(r[0]), "genotype": GENO.replace("sep_conv_3x3', 0, 0", f"{OPS[int(r[0]) % 7]}', 0, 0"),
                 "val_loss": 1.0 / int(r[0])} for r in rows]
        json.dump(hist, open(os.path.join(d, "iacstudio_search_history.json"), "w"))
    elif stage == "train":
        d = model_dir(job, "trained-with-cell", job["tf_name"])
        weights(d, 0.4)
        if job.get("genotype"):
            open(os.path.join(d, "genotype.txt"), "w").write(job["genotype"] + "\n")
        training_log(d, job["epochs"])
    elif stage == "eval":
        name = job["tf_name"]
        d = model_dir(job, "evaluation", name)
        os.makedirs(d, exist_ok=True)
        cases = json.load(open(os.path.join(job["tfrecords_path"], job["dataset_name"],
                                            "tfrecords-3d" if job["dim"] == 3 else "tfrecords", "cases.json")))["test"]
        bonus = 0.0 if name == "reference" else 0.02
        with open(os.path.join(d, f"{name}_per_patient.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "patient_id", "method", "class", "dice", "hd95", "inference_time_sec"])
            for i, c in enumerate(cases):
                for k in (1, 2, 3):
                    w.writerow([job["dataset_name"], c, name, k, 0.7 + 0.01 * i + bonus, 5.0 - i, 0.1])
                w.writerow([job["dataset_name"], c, name, "fg_mean", 0.7 + 0.01 * i + bonus, 5.0 - i, 0.1])
        with open(os.path.join(d, f"{name}_model_stats.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "method", "num_params", "flops", "latency_sample_sec"])
            w.writerow([job["dataset_name"], name, 1000 if name == "reference" else 1250, 1e9, 0.01])
    result = {"stage": stage, "seconds": 1.5, **result}
    if md:
        os.remove(os.path.join(md, RUNNING.format(stage=stage)))
        json.dump(result, open(os.path.join(md, DONE.format(stage=stage)), "w"))
    if job.get("result_file"):
        json.dump(result, open(job["result_file"], "w"))
    print(f"[iacstudio] fake {stage} done", flush=True)


if __name__ == "__main__":
    main()
