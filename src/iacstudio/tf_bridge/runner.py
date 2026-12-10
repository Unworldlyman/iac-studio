"""Study runner of the TensorFlow backend.

Runs (or imports) the TF reference implementation stage by stage through ``driver.py`` executed with the TF
interpreter, streams progress as the usual JSONL events and converts the TF outputs into the study layout of the
PyTorch backend (``reference/``, ``seed_<s>/<variant>/result.json``, ``eval/per_case.csv``), so that the GUI results
page, ``summary.json`` and the paired patient-level statistics work unchanged for both backends.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from iacstudio.config import CellMethod, StudyConfig
from iacstudio.engine.events import EventLogger
from iacstudio.engine.train import StudyCancelled
from iacstudio.search_space.genotype import Genotype
from iacstudio.search_space.primitives import DEFAULT_PRIMITIVES
from iacstudio.tf_bridge.driver import DONE, RUNNING, tf_case_group
from iacstudio.tf_bridge.plan import (
    TFPlan,
    TFVariant,
    build_plan,
    cell_width_multiplier_2d,
    no_cell_top_levels_2d,
    tf_paths,
)
from iacstudio.tf_reference import UPSTREAM_COMMIT, is_bundled, resolve_repo

WEIGHTS_RE = re.compile(r"(?P<loss>\d+\.\d+)_(?P<epoch>\d+)\.weights\.h5$")
_PROGRESS_RE = re.compile(r"(^\s*\d+/\d+\s)|━|█|\[=+|ETA|\r")
# TF profiler reports (FLOP counting in the evaluation) and per-epoch mask dumps stay in the log file only.
_NOISE_RE = re.compile(r"flops\)|Profile:|of Report|node name \||^\s*[\[\]\d\s.]+$|Instructions for updating|"
                       r"This API was designed|tensorflow.org/guide/migrate")


def best_weights(path: Path) -> Path | None:
    best = None
    for f in path.glob("*.weights.h5") if path.is_dir() else []:
        m = WEIGHTS_RE.search(f.name)
        if m and (best is None or float(m["loss"]) < best[0]):
            best = (float(m["loss"]), f)
    return best[1] if best else None


def _float(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


class TFStudyRunner:
    poll_seconds = float(os.environ.get("IACSTUDIO_TF_POLL", "5"))

    def __init__(self, cfg: StudyConfig, output_dir: str | Path | None = None, events: EventLogger | None = None,
                 only_variants: list[str] | None = None, stages: list[str] | None = None):
        self.cfg = cfg
        self.out = Path(output_dir or cfg.output_dir).expanduser().resolve()  # TF processes run in another cwd
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "STOP").unlink(missing_ok=True)
        self.events = events or EventLogger(self.out / "events.jsonl")
        self.only = set(only_variants) if only_variants else None
        self.stages = set(stages or ("preprocess", "reference", "search", "train", "eval"))
        self.tfc = cfg.backend.tensorflow
        self.base = self.out / "tensorflow"
        self.plan: TFPlan | None = None
        # job files are numbered across invocations (a resumed study keeps the log of the previous ones)
        self._job = max([int(f.name[:3]) for f in (self.base / "jobs").glob("[0-9][0-9][0-9]_*.json")], default=0)
        self._ref_total_params: int | None = None

    # ------------------------------------------------------------------ process handling
    def should_stop(self) -> bool:
        return (self.out / "STOP").exists()

    def _driver_cmd(self, job_path: Path) -> list[str]:
        driver = os.environ.get("IACSTUDIO_TF_DRIVER") or str(Path(__file__).with_name("driver.py"))
        return [os.path.expanduser(self.tfc.python), driver, str(job_path)]

    def _env(self, paths) -> dict:
        env = dict(os.environ)
        repo = str(paths["repo"])
        env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.update({"RESULTS_PATH": str(paths["results"]), "U_NET_WEIGHTS_PATH": str(paths["results"]),
                    "TFRECORDS_PATH": str(paths["tfrecords"]), "DATA_PATH": str(paths["data"]),
                    "PYTHONUNBUFFERED": "1", "TF_CPP_MIN_LOG_LEVEL": env.get("TF_CPP_MIN_LOG_LEVEL", "1")})
        dev = self.cfg.runtime.device
        if dev.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = dev.split(":", 1)[1]
        elif dev == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        env.update({k: str(v) for k, v in self.tfc.env.items()})
        return env

    def _call(self, stage: str, job: dict, paths, ev: EventLogger, watch: list[tuple[str, Path]] | None = None) -> dict:
        """Run one driver stage; returns the driver result. ``watch``: (kind, file) pairs polled for progress."""
        self._job += 1
        jobs = self.base / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        tag = f"{self._job:03d}_{stage}_{job.get('tf_name') or job.get('mode') or ''}".rstrip("_")
        job = {"stage": stage, "repo": str(paths["repo"]), "dim": self.cfg.dataset.dimensionality,
               "pc_k": self.cfg.cell.partial_channels, "beta_normalization": self.cfg.cell.beta_normalization,
               "cell_width_multiplier_2d": cell_width_multiplier_2d(self.cfg),
               "no_cell_top_levels_2d": no_cell_top_levels_2d(self.cfg),
               "mixed_precision": bool(self.cfg.runtime.amp), "train_crop": self.cfg.dataset.train_crop,
               "gpu_memory_limit_mb": self.cfg.runtime.gpu_memory_limit_mb,
               "foreground_probability": self.cfg.dataset.foreground_probability,
               "dataset_name": self.plan.dataset_name, "dataset_kind": self.cfg.dataset.kind,
               "tfrecords_path": str(paths["tfrecords"]), "results_path": str(paths["results"]),
               "result_file": str(jobs / f"{tag}.result.json"), **job}
        job_path = jobs / f"{tag}.json"
        job_path.write_text(json.dumps(job, indent=2))
        log_path = self.base / "logs" / f"{tag}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self._driver_cmd(job_path)
        ev.log(f"TF {stage}: {' '.join(cmd)}")
        work = self.base / "work"
        work.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(cmd, cwd=str(work), env=self._env(paths),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        tail: list[str] = []

        def pump():
            with log_path.open("wb") as fh:
                for raw in iter(proc.stdout.readline, b""):
                    fh.write(raw)
                    fh.flush()
                    line = raw.decode("utf-8", "replace").rstrip("\n")
                    tail.append(line)
                    del tail[:-40]
                    if line.strip() and not _PROGRESS_RE.search(line) and not _NOISE_RE.search(line) and len(line) < 400:
                        ev.log(line.strip())

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        seen: dict[Path, int] = {}
        cancelled = False
        while proc.poll() is None:
            time.sleep(self.poll_seconds)
            for kind, path in watch or []:
                self._poll(kind, path, seen, ev)
            if self.should_stop() and not cancelled:
                cancelled = True
                ev.log("STOP requested: interrupting the TF process")
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
        reader.join(timeout=10)
        for kind, path in watch or []:
            self._poll(kind, path, seen, ev)
        if cancelled:
            raise StudyCancelled()
        if proc.returncode != 0:
            raise RuntimeError(f"TF stage {stage!r} failed (exit {proc.returncode}); log: {log_path}\n" + "\n".join(tail[-15:]))
        rf = Path(job["result_file"])
        return json.loads(rf.read_text()) if rf.exists() else {}

    def _poll(self, kind: str, path: Path, seen: dict, ev: EventLogger) -> None:
        if not path.exists():
            return
        try:
            with path.open(newline="") as fh:
                rows = list(csv.reader(fh))
        except OSError:
            return
        if len(rows) < 2:
            return
        header, data = rows[0], rows[1:]
        start = seen.get(path, 0)
        for row in data[start:]:
            if len(row) != len(header):
                break  # row still being written: read it at the next poll
            seen[path] = start = start + 1
            if kind == "search":
                epoch = int(float(row[0]))
                theta = np.abs(np.asarray([float(x) for x in row[1:]], dtype=float))
                n_ops = len(DEFAULT_PRIMITIVES)
                theta = theta.reshape(-1, n_ops) if theta.size % n_ops == 0 else theta.reshape(1, -1)
                norm = (theta / np.maximum(theta.sum(1, keepdims=True), 1e-12)).tolist()
                ev.emit("epoch", stage="search", epoch=epoch,
                        groups={"tf": {"method": "tensorflow", "normalized_importance": norm}})
            else:
                rec = dict(zip(header, row))
                val_dice = next((_float(v) for k, v in rec.items() if k.startswith("val_") and "dice" in k), None)
                ev.emit("epoch", stage=kind, epoch=int(float(rec.get("epoch", 0))) + 1, train_loss=_float(rec.get("loss")),
                        val_loss=_float(rec.get("val_loss")), val_dice=val_dice)

    # ------------------------------------------------------------------ stage bookkeeping
    def _done(self, stage: str, marker_dir: Path, outputs_exist: bool) -> bool:
        if (marker_dir / DONE.format(stage=stage)).exists():
            return True
        if (marker_dir / RUNNING.format(stage=stage)).exists():
            return False  # interrupted run of the bridge: redo (TF stages resume from their checkpoints)
        return bool(self.tfc.reuse_existing and outputs_exist)

    def _sub(self, paths, *parts) -> Path:
        sub = "nnunet3d" if self.cfg.dataset.dimensionality == 3 else "nnunet"
        return paths["results"] / self.plan.dataset_name / sub / Path(*parts)

    def _common_flags(self, paths) -> dict:
        f = {"results_path": str(paths["results"]), "tfrecords_path": str(paths["tfrecords"]),
             "dataset_names": self.plan.dataset_name, "num_nodes": self.cfg.cell.num_nodes,
             "num_reduction_nodes": self.cfg.cell.num_concat}
        if self.cfg.dataset.dimensionality == 3:
            ratio = 1.0 if self.cfg.cell.width_ratio == "auto" else float(self.cfg.cell.width_ratio)
            f.update({"tfrecords_3d_subdir": "tfrecords-3d", "use_dataset_3d_config": False,
                      "iac_3d_cell_width_mode": "skip", "iac_3d_bottleneck_divisor": max(1, round(1 / ratio))})
        return f

    @staticmethod
    def _patch_flags(patch) -> dict:
        return {"patch_depth": patch[0], "patch_height": patch[1], "patch_width": patch[2]} if len(patch) == 3 else {}

    # ------------------------------------------------------------------ main
    def run(self) -> dict:
        from iacstudio.engine.common import environment_info
        from iacstudio.engine.study import summarize_study, variant_order

        cfg, ev = self.cfg, self.events
        cfg.save(self.out / "study.yaml")
        self.base.mkdir(parents=True, exist_ok=True)
        self.plan = build_plan(cfg)
        (self.base / "compat.json").write_text(json.dumps(self.plan.to_dict(), indent=2))
        (self.base / "compat.txt").write_text(self.plan.format() + "\n")
        ev.emit("study_start", name=cfg.name, backend="tensorflow", output_dir=str(self.out),
                variants=[v.name for v in variant_order(cfg)], seeds=cfg.runtime.seeds)
        ev.emit("tf_compat", items=[i.__dict__ for i in self.plan.items])
        from iacstudio.experimental import experimental_usage

        for msg in experimental_usage(cfg):
            ev.emit("experimental", message=msg)
            ev.log(f"WARNING: {msg}")
        t0 = time.time()
        try:
            if self.plan.errors:
                raise ValueError("The study cannot run on the TensorFlow backend:\n" +
                                 "\n".join(f"  {i.field}: {i.message}" for i in self.plan.errors))
            for i in self.plan.items:
                if i.level == "warning":
                    ev.log(f"TF backend ignores {i.field}: {i.message}")
            env_info = environment_info()
            paths0 = tf_paths(cfg, self.out, cfg.runtime.seeds[0])
            if not (paths0["repo"] / "src" / "cnn").is_dir():
                raise FileNotFoundError(f"TF reference code not found at {paths0['repo']} "
                                        "(backend.tensorflow.repo, on the execution host)")
            env_info["tensorflow"] = self._call("info", {}, paths0, ev.child(stage="preprocess"))
            (self.out / "environment.json").write_text(json.dumps(env_info, indent=2))
            self._build(paths0)
            ref_dir0 = self._reference(paths0)
            for seed in cfg.runtime.seeds:
                paths = tf_paths(cfg, self.out, seed)
                if seed != cfg.runtime.seeds[0]:
                    self._link_reference(ref_dir0, paths)
                for v in self.plan.variants:
                    if self.only and v.name not in self.only:
                        continue
                    self._variant(v, seed, paths)
            summary = summarize_study(cfg, self.out, ev)
            ev.emit("study_end", status="completed", seconds=time.time() - t0)
            return summary
        except StudyCancelled:
            ev.emit("study_end", status="cancelled", seconds=time.time() - t0)
            raise
        except Exception as exc:
            ev.emit("error", message=f"{type(exc).__name__}: {exc}")
            ev.emit("study_end", status="failed", seconds=time.time() - t0)
            raise

    # ------------------------------------------------------------------ data
    def _build(self, paths) -> None:
        cfg = self.cfg
        ev = self.events.child(stage="preprocess")
        ev.emit("stage_start")
        sub = "tfrecords-3d" if cfg.dataset.dimensionality == 3 else "tfrecords"
        rec_dir = paths["tfrecords"] / self.plan.dataset_name / sub
        marker = paths["tfrecords"] / self.plan.dataset_name
        exists = (rec_dir / "test.tfrecords").exists() and (Path(str(rec_dir) + "-search") / "train.tfrecords").exists()
        job = {"data_dir": str(paths["data"]), "marker_dir": str(marker)}
        if self.tfc.use_app_split:
            from iacstudio.data.preprocess import study_split

            records, _, assign = study_split(cfg.dataset, cfg.split)
            job["split"] = assign
            (self.base / "split.json").write_text(json.dumps(assign, indent=2, sort_keys=True))
        if not self._done("build", marker, exists):
            if "preprocess" not in self.stages and not exists:
                raise RuntimeError("TFRecords are missing and the preprocess stage is disabled")
            res = self._call("build", job, paths, ev)
            (self.base / "tfrecords_cases.json").write_text(json.dumps(res.get("case_ids", {}), indent=2))
        else:
            ev.log(f"reusing TFRecords in {rec_dir}")
        ev.emit("stage_end", tfrecords=str(rec_dir))

    # ------------------------------------------------------------------ reference
    def _reference(self, paths) -> Path:
        cfg = self.cfg
        ev = self.events.child(stage="reference", variant="reference")
        ref_dir = self._sub(paths, "trained-u-net")
        r = cfg.reference
        if not self._done("reference", ref_dir, best_weights(ref_dir) is not None):
            if "reference" not in self.stages:
                raise RuntimeError(f"No TF reference weights in {ref_dir} and the reference stage is disabled")
            ev.emit("stage_start")
            flags = {**self._common_flags(paths), **self._patch_flags(cfg.stage_patch("reference")),
                     "batch_size": r.batch_size, "epochs": r.epochs}
            res = self._call("reference", {"flags": flags, "batch_size": r.batch_size, "epochs": r.epochs,
                                           "seed": cfg.runtime.seeds[0], "marker_dir": str(ref_dir)},
                             paths, ev, watch=[("reference", ref_dir / "training_log.csv")])
            ev.emit("stage_end", train_time_s=res.get("seconds"))
        else:
            ev.log(f"using TF reference weights {best_weights(ref_dir)}")
        self._evaluate("reference", paths, ev, self.out / "reference" / "eval", cfg.runtime.seeds[0])
        return ref_dir

    def _link_reference(self, ref_dir0: Path, paths) -> None:
        target = self._sub(paths, "trained-u-net")
        if target.exists() or target.is_symlink() or target.resolve() == ref_dir0.resolve():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(ref_dir0.resolve(), target_is_directory=True)

    # ------------------------------------------------------------------ evaluation + import
    def _evaluate(self, tf_name: str, paths, ev: EventLogger, app_eval_dir: Path, seed: int) -> dict | None:
        cfg = self.cfg
        if not cfg.evaluation.enabled:
            return None
        if cfg.dataset.dimensionality == 2 and self.tfc.evaluation == "volumes":
            return self._evaluate_volumes(tf_name, paths, ev, app_eval_dir, seed)
        eval_dir = self._sub(paths, "evaluation", tf_name)
        csv_path = eval_dir / f"{tf_name}_per_patient.csv"
        volumes = cfg.dataset.dimensionality == 3 and self.tfc.evaluation == "volumes"
        vol_dir = eval_dir / "iacstudio_volumes"
        cases_json = vol_dir / "cases.json"
        if not self._done("eval", eval_dir, csv_path.exists() and (cases_json.exists() or not volumes)):
            if "eval" not in self.stages:
                return None
            ev.child(stage="eval").emit("stage_start")
            flags = {**self._common_flags(paths), **self._patch_flags(cfg.stage_patch("train")),
                     "eval_overlap": cfg.evaluation.sliding_window_overlap, "eval_latency_runs": 10,
                     "batch_size": cfg.evaluation.batch_size}
            batch = max(cfg.evaluation.batch_size, 32) if cfg.dataset.dimensionality == 2 else 1
            job = {"flags": flags, "tf_name": tf_name, "batch_size": batch, "seed": seed, "marker_dir": str(eval_dir)}
            if volumes:
                job["volumes_dir"] = str(vol_dir)
            res = self._call("eval", job, paths, ev.child(stage="eval"))
            if volumes:
                vol_dir.mkdir(parents=True, exist_ok=True)
                cases_json.write_text(json.dumps(res, indent=2))
        if not csv_path.exists():
            raise FileNotFoundError(f"TF evaluation output missing: {csv_path}")
        res = json.loads(cases_json.read_text()) if volumes and cases_json.exists() else {}
        if volumes and not res.get("cases"):
            ev.log("WARNING: the TF evaluation saved no label volumes (external checkout or older results); "
                   "importing the metrics of the TF evaluation script instead")
        if res.get("cases"):  # 3D: same sliding-window predictions as the TF script, metrics from the shared code
            summary = self._volume_summary(res, tf_name, app_eval_dir, vol_dir, _model_stats(eval_dir, tf_name))
        else:
            summary = import_per_patient(csv_path, cfg.dataset.kind, app_eval_dir, tf_name, cfg.evaluation.hd95,
                                         _model_stats(eval_dir, tf_name))
        ev.emit("eval_summary", stage="eval", label=tf_name, summary=summary)
        if tf_name == "reference":
            self._ref_total_params = summary.get("tf_num_params")
        return summary

    def _evaluate_volumes(self, tf_name: str, paths, ev: EventLogger, app_eval_dir: Path, seed: int) -> dict | None:
        """2D: TF predictions on whole test volumes, metrics computed here with the PyTorch evaluation code."""
        cfg = self.cfg
        pred_dir = self._sub(paths, "evaluation", tf_name, "iacstudio_volumes")
        cases_json = pred_dir / "cases.json"
        if not self._done("predict_2d", pred_dir, cases_json.exists()):
            if "eval" not in self.stages:
                return None
            pred_dir.mkdir(parents=True, exist_ok=True)
            eev = ev.child(stage="eval")
            eev.emit("stage_start")
            job = {"flags": self._common_flags(paths), "tf_name": tf_name, "seed": seed, "marker_dir": str(pred_dir),
                   "out_dir": str(pred_dir), "data_dir": str(paths["data"]),
                   "batch_size": max(cfg.evaluation.batch_size, 32),
                   "overlap": cfg.evaluation.sliding_window_overlap, "gaussian": cfg.evaluation.gaussian_weighting}
            split = self.base / "split.json"
            if split.exists():
                job["split"] = json.loads(split.read_text())
            else:
                job["case_ids"] = json.loads((self.base / "tfrecords_cases.json").read_text()).get("test", [])
            res = self._call("predict_2d", job, paths, eev)
            cases_json.write_text(json.dumps(res, indent=2))
        res = json.loads(cases_json.read_text())
        summary = self._volume_summary(res, tf_name, app_eval_dir, pred_dir, {"tf_num_params": res.get("num_params")})
        ev.emit("eval_summary", stage="eval", label=tf_name, summary=summary)
        if tf_name == "reference":
            self._ref_total_params = summary.get("tf_num_params")
        return summary

    def _volume_summary(self, res: dict, tf_name: str, app_eval_dir: Path, source: Path, extra: dict) -> dict:
        """Metrics of saved TF label volumes, computed with the PyTorch evaluation code."""
        from iacstudio.engine.evaluate import case_row, write_eval_outputs
        from iacstudio.engine.metrics import case_metrics

        ev_cfg = self.cfg.evaluation
        rows = []
        for c in res["cases"]:
            with np.load(c["file"]) as d:
                m = case_metrics(d["pred"], d["gt"], int(res["num_classes"]), tuple(float(v) for v in d["spacing"]),
                                 ev_cfg.hd95, ev_cfg.hd95_empty, ev_cfg.classes)
            rows.append(case_row(c["case_id"], c["group"], m, c.get("seconds")))
        seconds = [c["seconds"] for c in res["cases"] if c.get("seconds") is not None]
        return write_eval_outputs(rows, app_eval_dir, tf_name, ev_cfg.hd95, float(np.mean(seconds)) if seconds else None,
                                  {"backend": "tensorflow", "tf_evaluation": "volumes", "tf_source": str(source),
                                   **{k: v for k, v in extra.items() if v is not None}})

    # ------------------------------------------------------------------ variants
    def _variant(self, v: TFVariant, seed: int, paths) -> None:
        cfg = self.cfg
        out = self.out / f"seed_{seed}" / v.name
        rp = out / "result.json"
        if rp.exists() and json.loads(rp.read_text()).get("complete"):
            return
        ev = self.events.child(variant=v.name, seed=seed)
        ev.emit("variant_start", backend="tensorflow", tf_name=v.tf_name)
        result: dict = {"variant": v.name, "seed": seed, "backend": "tensorflow", "tf_name": v.tf_name,
                        "tf_results": str(paths["results"]), "complete": False}

        # ---- search
        search: dict = {}
        if v.mode:
            sdir = self._sub(paths, f"search-iac-{v.mode}")
            sev = ev.child(stage="search")
            if not self._done("search", sdir, (sdir / "genotype.txt").exists()):
                if "search" not in self.stages:
                    ev.log("search stage disabled and no TF search results found; skipping variant")
                    return
                sev.emit("stage_start")
                s = cfg.search
                epochs = {CellMethod.IAC_LTH: s.lth_max_epochs, CellMethod.IAC_SHAPLEY: s.shapley_max_epochs}.get(
                    v.method, s.iac_epochs)
                flags = {**self._common_flags(paths), **self._patch_flags(cfg.stage_patch("search")),
                         "batch_size": s.batch_size, "epochs": epochs, "search_warmup_epochs": s.warmup_epochs,
                         "search_mode": v.mode}
                self._call("search", {"flags": flags, "mode": v.mode, "batch_size": s.batch_size, "epochs": epochs,
                                      "warmup_epochs": s.warmup_epochs, "seed": seed, "marker_dir": str(sdir),
                                      "shapley_batch_size": s.shapley_batch_size,
                                      "shapley_mc_samples": s.shapley_mc_samples,
                                      "shapley_cache_encoder": s.shapley_cache_encoder,
                                      "reference_weights": str(best_weights(self._sub(paths, "trained-u-net")))},
                           paths, sev, watch=[("search", sdir / "alphas_betas_values.csv")])
            if not (sdir / "iacstudio_search_history.json").exists():
                try:
                    self._call("export_search", {"search_dir": str(sdir), "mode": v.mode}, paths, sev)
                except RuntimeError as exc:
                    ev.log(f"could not export the TF search history: {exc}")
            search = {"tf": search_record(sdir, v.method)}
            sev.emit("stage_end", results=search)
        result["search"] = search

        # ---- genotype
        genotype = self._genotype(v, seed, search)
        result["genotypes"] = {"all": genotype.to_string() if genotype else None}
        ev.emit("genotypes", genotypes=result["genotypes"])

        # ---- train
        tdir = self._sub(paths, "trained-with-cell", v.tf_name)
        gfile = self.base / "genotypes" / f"seed_{seed}_{v.name}.txt"
        if genotype is not None:
            gfile.parent.mkdir(parents=True, exist_ok=True)
            gfile.write_text(genotype.to_string() + "\n")
        existing = (tdir / "genotype.txt").read_text().strip() if (tdir / "genotype.txt").exists() else None
        if existing and genotype is not None and Genotype.parse(existing).canonical() != genotype.canonical():
            raise RuntimeError(f"{tdir} holds a different genotype than variant {v.name!r}; set "
                               "backend.tensorflow.variant_dirs or remove the directory")
        if not self._done("train", tdir, best_weights(tdir) is not None):
            if "train" not in self.stages:
                ev.log("train stage disabled and no TF cell training found; skipping variant")
                return
            tev = ev.child(stage="train")
            tev.emit("stage_start")
            t = cfg.train
            sched = {"constant": "constant", "warmup_cosine": "cosine", "plateau": "plateau"}.get(t.schedule.name, "cosine")
            search_init = v.mode if (v.mode and t.cell_init != "random") else None
            flags = {**self._common_flags(paths), **self._patch_flags(cfg.stage_patch("train")),
                     "batch_size": t.batch_size, "epochs": t.epochs, "iac_variant_name": v.tf_name,
                     "iac_search_variant_name": search_init or "__no_search_init__",
                     "iac_cell_type": "adapter_only" if v.method == CellMethod.ADAPTER else "iac",
                     "genotype_path": str(gfile) if genotype is not None else None,
                     "iac_train_learning_rate": t.optimizer.lr, "iac_train_min_learning_rate": t.schedule.min_lr,
                     "iac_train_weight_decay": t.optimizer.weight_decay,
                     "iac_train_warmup_fraction": t.schedule.warmup_fraction, "iac_train_lr_schedule": sched,
                     "iac_train_use_adamw": t.optimizer.name == "adamw",
                     "iac_train_augmentation_mode": t.augmentation,
                     "iac_train_plateau_factor": t.schedule.plateau_factor,
                     "iac_train_plateau_patience": t.schedule.plateau_patience,
                     "iac_train_early_stopping": bool(t.early_stopping_patience),
                     "iac_train_early_stopping_patience": t.early_stopping_patience or 1}
            if cfg.dataset.dimensionality == 2:
                flags = self._common_flags(paths)
            res = self._call("train", {"flags": flags, "tf_name": v.tf_name, "genotype": genotype.to_string() if genotype
                                       else None, "batch_size": t.batch_size, "epochs": t.epochs, "lr": t.optimizer.lr,
                                       "warmup_fraction": t.schedule.warmup_fraction, "search_init": search_init,
                                       "early_stopping_patience": t.early_stopping_patience,
                                       "seed": seed, "marker_dir": str(tdir),
                                       "reference_weights": str(best_weights(self._sub(paths, "trained-u-net")))},
                             paths, tev, watch=[("train", tdir / "training_log.csv")])
            tev.emit("stage_end", train_time_s=res.get("seconds"))
        done = tdir / DONE.format(stage="train")
        result["train"] = {"train_time_s": json.loads(done.read_text()).get("seconds") if done.exists() else None,
                           "best_weights": str(best_weights(tdir))}

        # ---- evaluate
        summary = self._evaluate(v.tf_name, paths, ev, out / "eval", seed)
        if summary:
            result["eval"] = summary
            total = summary.get("tf_num_params")
            result["total_parameters"] = total
            if total is not None and self._ref_total_params is not None:
                result["cell_parameters"] = int(total - self._ref_total_params)
        result["complete"] = True
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(result, indent=2))
        ev.emit("variant_end", result={k: val for k, val in result.items() if k != "search"})

    def _genotype(self, v: TFVariant, seed: int, search: dict) -> Genotype | None:
        """Genotype of a variant; random / matched / budget-matched / fixed reuse the PyTorch generators."""
        m = v.method
        if m == CellMethod.ADAPTER:
            return None
        if m.is_search:
            return Genotype.parse(search["tf"]["genotype"])
        resolver = _GenotypeResolver(self, seed)
        return resolver.resolve(v)


class _GenotypeResolver:
    """Resolves fixed / random genotypes with the logic of the PyTorch study runner, reading TF search outputs."""

    def __init__(self, runner: TFStudyRunner, seed: int):
        self.runner, self.seed = runner, seed

    def _search_of(self, variant_name: str) -> tuple[Path, CellMethod]:
        r = self.runner
        tv = next((x for x in r.plan.variants if x.name == variant_name), None)
        if tv is None or not tv.mode:
            raise KeyError(f"variant {variant_name!r} is not a searched variant of this study")
        return r._sub(tf_paths(r.cfg, r.out, self.seed), f"search-iac-{tv.mode}"), tv.method

    def source(self, ref: str) -> Genotype:
        if ref.startswith("variant:"):
            body = ref.split(":", 1)[1]
            epoch = None
            if "@epoch=" in body:
                body, ep = body.split("@epoch=")
                if ep.startswith("stop:"):
                    sdir, meth = self._search_of(ep.split(":", 1)[1].split(":")[0])
                    epoch = search_record(sdir, meth)["stop_epoch"]
                else:
                    epoch = int(ep)
            sdir, meth = self._search_of(body.split(":")[0])
            if epoch is None:
                return Genotype.parse((sdir / "genotype.txt").read_text())
            hist = json.loads((sdir / "iacstudio_search_history.json").read_text())
            rec = next((h for h in hist if h["epoch"] == epoch and h.get("genotype")), None)
            if rec is None:
                raise KeyError(f"no genotype for epoch {epoch} in {sdir}/iacstudio_search_history.json")
            return Genotype.parse(rec["genotype"])
        if ref.startswith("group:"):
            raise ValueError("'group:' sources need a searched group in the same variant, which the TF backend does not have")
        if ref.startswith("file:"):
            return Genotype.parse(Path(ref[5:]).expanduser().read_text())
        return Genotype.parse(ref)

    def resolve(self, v: TFVariant) -> Genotype:
        from iacstudio.engine.assembly import op_style
        from iacstudio.engine.study import _stable_seed
        from iacstudio.nas.random_cells import (
            budget_matched_random_genotypes,
            matched_random_genotypes,
            uniform_random_genotype,
        )

        cfg = self.runner.cfg
        a = v.assignment
        m = v.method
        group = a.get("group") or m.value
        rseed = a["seed"] if a.get("seed") is not None else _stable_seed(self.seed, v.name, group)
        if m == CellMethod.FIXED:
            if not a.get("genotype"):
                raise ValueError(f"{v.name}: 'fixed' without a genotype")
            return self.source(a["genotype"])
        if m == CellMethod.RANDOM:
            return uniform_random_genotype(rseed, cfg.cell.num_nodes, cfg.cell.edges_per_node, cfg.cell.primitives,
                                           cfg.cell.num_concat)
        if not a.get("source"):
            raise ValueError(f"{v.name}: {m.value} requires a 'source' genotype")
        src = self.source(a["source"])
        if m == CellMethod.RANDOM_MATCHED:
            return matched_random_genotypes(src, 1, rseed, cfg.cell.edges_per_node)[0]
        # budget-matched: cost model of the PyTorch backbone (same channel widths / spatial shapes as TF)
        from iacstudio.config import SkipAssignment
        from iacstudio.engine.assembly import build_backbone, inner_channels
        from iacstudio.nas.random_cells import StageShape

        model = build_backbone(cfg, 1, 2, load_weights=False)  # skip widths/shapes do not depend on the channels
        sa = SkipAssignment(**a)
        stages = [StageShape(inner_channels(cfg, sa, sp), sp.spatial_shape(tuple(cfg.stage_patch("train"))))
                  for sp in model.skip_points()]
        geno, prof = budget_matched_random_genotypes(src, 1, rseed, stages, op_style(cfg), a.get("budget_tolerance", 0.05),
                                                     cfg.cell.edges_per_node, cfg.cell.primitives)[0]
        self.runner.events.emit("random_budget", variant=v.name, seed=self.seed, group=group, source=src.to_string(),
                                profile=prof)
        return geno


# ---------------------------------------------------------------------------------------------- TF output readers
def search_record(sdir: Path, method: CellMethod) -> dict:
    """Genotype, stop epoch and wall-clock time of a TF search directory."""
    rec: dict = {"method": method.value, "tf_dir": str(sdir)}
    g = sdir / "genotype.txt"
    rec["genotype"] = Genotype.parse(g.read_text()).to_string() if g.exists() else None
    csv_path = sdir / "alphas_betas_values.csv"
    last_epoch = None
    if csv_path.exists():
        with csv_path.open(newline="") as fh:
            rows = [r for r in csv.reader(fh)][1:]
        if rows:
            last_epoch = int(float(rows[-1][0]))
    rec["stop_epoch"] = last_epoch
    done = sdir / DONE.format(stage="search")
    if done.exists():
        rec["search_time_s"] = json.loads(done.read_text()).get("seconds")
        rec["search_time_source"] = "measured by iacstudio"
    else:
        init = sdir / "init_weights" / "1.000_00.weights.h5"
        if init.exists() and csv_path.exists():
            rec["search_time_s"] = max(0.0, csv_path.stat().st_mtime - init.stat().st_mtime)
            rec["search_time_source"] = "file timestamps (imported TF run)"
    return rec


def _model_stats(eval_dir: Path, tf_name: str) -> dict:
    p = eval_dir / f"{tf_name}_model_stats.csv"
    if not p.exists():
        return {}
    with p.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    r = rows[-1]
    out = {}
    if _float(r.get("num_params")) is not None:
        out["tf_num_params"] = int(float(r["num_params"]))
    if _float(r.get("flops")) is not None:
        out["tf_flops"] = float(r["flops"])
    if _float(r.get("latency_sample_sec")) is not None:
        out["tf_latency_sample_sec"] = float(r["latency_sample_sec"])
    return out


def import_per_patient(csv_path: Path, dataset_kind: str, out_dir: Path, label: str, with_hd95: bool,
                       extra: dict | None = None) -> dict:
    """Convert a TF ``<method>_per_patient.csv`` (rows per patient and class, plus ``fg_mean``) into ``per_case.csv``."""
    from iacstudio.engine.evaluate import write_eval_outputs

    cases: dict[str, dict] = {}
    seconds = []
    with csv_path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            pid = r["patient_id"]
            row = cases.setdefault(pid, {"case_id": pid, "group": tf_case_group(dataset_kind, pid)})
            cls = r["class"]
            d, h = _float(r.get("dice")), _float(r.get("hd95"))
            if cls == "fg_mean":
                row["dice"] = d if d is not None else math.nan
                if with_hd95:
                    row["hd95"] = h if h is not None else math.nan
            else:
                row[f"dice_{cls}"] = d if d is not None else math.nan
                if with_hd95 and "hd95" in r:
                    row[f"hd95_{cls}"] = h if h is not None else math.nan
            t = _float(r.get("inference_time_sec"))
            if t is not None and cls == "fg_mean":
                seconds.append(t)
    rows = list(cases.values())
    for row in rows:
        row.setdefault("dice", math.nan)
        if with_hd95:
            row.setdefault("hd95", math.nan)
    return write_eval_outputs(rows, out_dir, label, with_hd95, float(np.mean(seconds)) if seconds else None,
                              {"backend": "tensorflow", "tf_source": str(csv_path), **(extra or {})})


def _run_driver_job(cfg: StudyConfig, job: dict, timeout: float) -> dict:
    import tempfile

    tfc = cfg.backend.tensorflow
    repo = resolve_repo(tfc.repo)
    with tempfile.TemporaryDirectory() as tmp:
        job_path, res = Path(tmp) / "job.json", Path(tmp) / "job.result.json"
        job_path.write_text(json.dumps({"repo": str(repo), "result_file": str(res), **job}))
        driver = os.environ.get("IACSTUDIO_TF_DRIVER") or str(Path(__file__).with_name("driver.py"))
        env = {**os.environ, "PYTHONPATH": str(repo), "TF_CPP_MIN_LOG_LEVEL": "2", **tfc.env}
        try:
            proc = subprocess.run([os.path.expanduser(tfc.python), driver, str(job_path)], cwd=tmp, env=env,
                                  capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        if proc.returncode != 0 or not res.exists():
            return {"error": (proc.stdout + proc.stderr)[-2000:] or f"exit code {proc.returncode}"}
        return json.loads(res.read_text())


def probe_tf_environment(cfg: StudyConfig, timeout: float = 600) -> dict:
    """Start the TF interpreter of the study: versions, visible GPUs and, for 2D studies, whether the search
    supernet builds with the configured K and edge normalisation and which parameters stay trainable with
    ``freeze_u_net=True`` (only the cell weights)."""
    from iacstudio.site import apply_site_defaults

    apply_site_defaults(cfg)
    repo = resolve_repo(cfg.backend.tensorflow.repo)
    if not (repo / "src" / "cnn").is_dir():
        return {"error": f"TF reference code not found at {repo} (backend.tensorflow.repo)"}
    info = _run_driver_job(cfg, {"stage": "info"}, timeout)
    if "error" in info or cfg.dataset.dimensionality != 2:
        return info
    base = {"stage": "build_probe", "dim": 2, "pc_k": cfg.cell.partial_channels,
            "beta_normalization": cfg.cell.beta_normalization, "cell_width_multiplier_2d": cell_width_multiplier_2d(cfg),
            "no_cell_top_levels_2d": no_cell_top_levels_2d(cfg),
            "flags": {"num_nodes": cfg.cell.num_nodes, "num_reduction_nodes": cfg.cell.num_concat}}
    info["reference_code"] = "bundled (" + UPSTREAM_COMMIT + ")" if is_bundled(cfg.backend.tensorflow.repo) else str(repo)
    info["search_network_build"] = _run_driver_job(cfg, base, timeout)
    info["backbone_freeze"] = _run_driver_job(cfg, {**base, "stage": "freeze_probe", "genotype": PROBE_GENOTYPE}, timeout)
    return info


PROBE_GENOTYPE = ("Genotype(normal=[('sep_conv_3x3', 0, 0), ('dil_conv_3x3', 0, 1), ('sep_conv_5x5', 1, 0), "
                  "('skip_connect', 1, 2), ('max_pool_3x3', 2, 0), ('dil_conv_5x5', 2, 3), ('avg_pool_3x3', 3, 1), "
                  "('sep_conv_3x3', 3, 4)], normal_concat=range(2, 6))")


def run_tf_study(cfg: StudyConfig, output_dir=None, only_variants=None, stages=None, echo: bool = True) -> dict:
    out = Path(output_dir or cfg.output_dir).expanduser()
    events = EventLogger(out / "events.jsonl", echo=echo)
    try:
        return TFStudyRunner(cfg, out, events, only_variants, stages).run()
    finally:
        events.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use 'iacstudio run' with backend.engine: tensorflow")
