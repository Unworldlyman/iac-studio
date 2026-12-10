"""Study orchestration: reference -> (per seed, per variant) search -> genotype resolution -> cell training
-> patient-level evaluation -> summary. All stages are resumable; outputs are plain files.

Layout of ``output_dir``::

    study.yaml, environment.json, events.jsonl, summary.json, summary.csv
    cache/                      preprocessing cache
    reference/                  reference U-Net (trained or imported) and its evaluation
    seed_<s>/<variant>/search/  search checkpoints, genotype snapshots, genotypes.json
    seed_<s>/<variant>/train/   cell training checkpoints
    seed_<s>/<variant>/eval/    per_case.csv, summary.json
    seed_<s>/<variant>/result.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from iacstudio.config import CellMethod, StudyConfig, VariantConfig
from iacstudio.data.preprocess import DatasetIndex, prepare_dataset
from iacstudio.engine.assembly import (
    build_backbone,
    inner_channels,
    install_final_cells,
    install_search_cells,
    op_style,
)
from iacstudio.engine.common import (
    environment_info,
    limit_gpu_memory,
    make_loader,
    resolve_device,
    search_splits,
    set_seed,
)
from iacstudio.engine.evaluate import evaluate_cases, paired_patient_deltas
from iacstudio.engine.events import EventLogger
from iacstudio.engine.losses import DeepSupervisionLoss
from iacstudio.engine.search import load_epoch_genotype, run_search
from iacstudio.engine.train import StudyCancelled, identity_init_cells, match_cells, train_model
from iacstudio.models.fusion import CellFusion
from iacstudio.nas.random_cells import (
    StageShape,
    budget_matched_random_genotypes,
    genotype_cost_profile,
    matched_random_genotypes,
    uniform_random_genotype,
)
from iacstudio.search_space.cells import DiscreteCell, SearchCell
from iacstudio.search_space.genotype import Genotype

STAGES = ("preprocess", "reference", "search", "train", "eval")


def _stable_seed(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode()) % (2**31)


def variant_order(cfg: StudyConfig) -> list[VariantConfig]:
    """Topological order so that variants used as genotype sources run first."""
    variants = [v for v in cfg.variants if v.enabled]
    names = {v.name for v in variants}
    deps = {}
    for v in variants:
        d = set()
        for a in [v.default, *v.skips]:
            for ref in (a.source, a.genotype):
                if ref and ref.startswith("variant:"):
                    d.add(ref.split(":")[1].split("@")[0])
                    if "@epoch=stop:" in ref:
                        d.add(ref.split("@epoch=stop:")[1].split(":")[0])
        deps[v.name] = d & names
    order, done = [], set()
    while len(order) < len(variants):
        progress = False
        for v in variants:
            if v.name not in done and deps[v.name] <= done:
                order.append(v)
                done.add(v.name)
                progress = True
        if not progress:
            raise ValueError("Cyclic genotype source references between variants")
    return order


class StudyRunner:
    def __init__(self, cfg: StudyConfig, output_dir: str | Path | None = None, events: EventLogger | None = None,
                 only_variants: list[str] | None = None, stages: list[str] | None = None):
        self.cfg = cfg
        self.out = Path(output_dir or cfg.output_dir).expanduser()
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "STOP").unlink(missing_ok=True)  # a new invocation resumes a previously stopped study
        self.events = events or EventLogger(self.out / "events.jsonl")
        self.only = set(only_variants) if only_variants else None
        self.stages = set(stages or STAGES)
        self.device = resolve_device(cfg.runtime.device)
        limit_gpu_memory(self.device, cfg.runtime.gpu_memory_limit_mb)
        self.index: DatasetIndex | None = None
        self.reference_weights: str | None = cfg.backbone.weights

    # ------------------------------------------------------------------ helpers
    def should_stop(self) -> bool:
        return (self.out / "STOP").exists()

    def _loss(self, model) -> DeepSupervisionLoss:
        return DeepSupervisionLoss(self.index.num_classes, self.cfg.loss.dice_weight, model.deep_supervision_mode,
                                   self.cfg.loss.deep_supervision, self.cfg.loss.ignore_lowest_resolution)

    def _backbone(self):
        model = build_backbone(self.cfg, self.index.num_channels, self.index.num_classes, load_weights=True)
        if self.reference_weights and self.cfg.backbone.kind != "nnunetv2":
            from iacstudio.engine.assembly import load_reference_weights

            load_reference_weights(model, self.reference_weights)
        return model

    # ------------------------------------------------------------------ main
    def run(self) -> dict:
        cfg, ev = self.cfg, self.events
        self.cfg.save(self.out / "study.yaml")
        (self.out / "environment.json").write_text(json.dumps(environment_info(), indent=2))
        ev.emit("study_start", name=cfg.name, device=str(self.device), output_dir=str(self.out),
                variants=[v.name for v in variant_order(cfg)], seeds=cfg.runtime.seeds)
        if self.device.type == "cpu" and cfg.runtime.device == "auto":
            msg = ("no CUDA GPU is available (torch.cuda.is_available() is False); the study runs on the CPU, which is "
                   "much slower. Check the NVIDIA driver (nvidia-smi), or set runtime.device: cpu if this is intended.")
            if cfg.runtime.require_gpu:
                msg += " Stopped because runtime.require_gpu is set."
                ev.emit("error", message=msg)
                raise RuntimeError(msg)
            ev.log(f"WARNING: {msg}")
            print(f"WARNING: {msg}", file=sys.stderr, flush=True)
        from iacstudio.experimental import experimental_usage

        for msg in experimental_usage(cfg):
            ev.emit("experimental", message=msg)
            ev.log(f"WARNING: {msg}")
        t0 = time.time()
        try:
            self._prepare()
            self._reference()
            for seed in cfg.runtime.seeds:
                for variant in variant_order(cfg):
                    if self.only and variant.name not in self.only:
                        continue
                    self._run_variant(variant, seed)
            summary = self.summarize()
            ev.emit("study_end", status="completed", seconds=time.time() - t0)
            return summary
        except StudyCancelled:
            ev.emit("study_end", status="cancelled", seconds=time.time() - t0)
            raise
        except Exception as exc:
            ev.emit("error", message=f"{type(exc).__name__}: {exc}")
            ev.emit("study_end", status="failed", seconds=time.time() - t0)
            raise

    def _prepare(self) -> None:
        ev = self.events.child(stage="preprocess")
        ev.emit("stage_start")
        cache = Path(self.cfg.dataset.cache_dir).expanduser() if self.cfg.dataset.cache_dir else self.out / "cache"
        self.index = prepare_dataset(self.cfg.dataset, self.cfg.split, cache, log=lambda m: ev.log(m))
        ev.emit("stage_end", dataset=self.index.summary())

    # ------------------------------------------------------------------ reference
    def _reference(self) -> None:
        cfg = self.cfg
        out = self.out / "reference"
        ev = self.events.child(stage="reference", variant="reference")
        model = build_backbone(cfg, self.index.num_channels, self.index.num_classes, load_weights=True)
        if cfg.backbone.kind == "nnunetv2" or cfg.backbone.weights:
            ev.log("using provided reference weights")
        else:
            ckpt = out / "train" / "best.pt"
            done = out / "train" / "done.json"
            if not done.exists():
                if "reference" not in self.stages:
                    raise RuntimeError("No reference weights: enable the 'reference' stage or set backbone.weights")
                if not cfg.backbone.train_reference_if_missing:
                    raise RuntimeError("backbone.weights is not set and train_reference_if_missing is false")
                ev.emit("stage_start")
                set_seed(cfg.runtime.seeds[0], cfg.runtime.deterministic)
                if cfg.backbone.reference_init:
                    from iacstudio.engine.assembly import load_reference_weights

                    load_reference_weights(model, Path(cfg.backbone.reference_init).expanduser())
                    ev.log(f"reference training starts from {cfg.backbone.reference_init}")
                model.to(self.device)
                r = cfg.reference
                tl = make_loader(cfg, self.index, "train" if cfg.split.reference_fraction >= 1 else "train_ref",
                                 r.batch_size, r.augmentation, r.iterations_per_epoch, True,
                                 cfg.runtime.seeds[0], stage="reference")
                vl = make_loader(cfg, self.index, "val", r.batch_size, "none", None, False, 0, max_batches=r.val_max_batches, stage="reference")
                info = train_model(model, model.parameters(), r, tl, vl, self._loss(model), self.device, ev, out / "train",
                                   self.index.num_classes, cfg.runtime.amp, self.should_stop, stage="reference")
                done.write_text(json.dumps({k: v for k, v in info.items() if k != "history"}))
                ev.emit("stage_end", **{k: v for k, v in info.items() if k != "history"})
            self.reference_weights = str(ckpt)
            from iacstudio.engine.assembly import load_reference_weights

            load_reference_weights(model, ckpt)
        if cfg.evaluation.enabled and "eval" in self.stages and not (out / "eval" / "summary.json").exists():
            model.to(self.device)
            evaluate_cases(model, self.index.split(cfg.evaluation.split), cfg, self.device, self.index.num_classes,
                           out / "eval", ev, "reference")
        model.cpu()

    # ------------------------------------------------------------------ variants
    def _run_variant(self, variant: VariantConfig, seed: int) -> None:
        cfg = self.cfg
        out = self.out / f"seed_{seed}" / variant.name
        result_path = out / "result.json"
        if result_path.exists() and json.loads(result_path.read_text()).get("complete"):
            return
        ev = self.events.child(variant=variant.name, seed=seed)
        ev.emit("variant_start")
        set_seed(seed, cfg.runtime.deterministic)
        result: dict = {"variant": variant.name, "seed": seed, "complete": False}

        # ---- search
        probe_model = self._backbone()
        skips = probe_model.skip_points()
        has_search = any(variant.assignment(sp.index).method.is_search for sp in skips)
        search_results: dict = {}
        if has_search:
            sdir = out / "search"
            if (sdir / "genotypes.json").exists():
                search_results = json.loads((sdir / "genotypes.json").read_text())
            elif "search" in self.stages:
                sev = ev.child(stage="search")
                sev.emit("stage_start")
                model = probe_model
                archs, methods = install_search_cells(model, cfg, variant)
                model.freeze_backbone(freeze_norm_stats=True)
                s = cfg.search
                w_split, a_split = search_splits(cfg)  # train_halves: two halves of the training patients
                tl = make_loader(cfg, self.index, w_split, s.batch_size, s.augmentation, s.iterations_per_epoch, True, seed,
                                 search_only=True, stage="search")
                vl = make_loader(cfg, self.index, a_split, s.batch_size, "none", None, True, seed + 1, stage="search")
                el = make_loader(cfg, self.index, a_split, s.batch_size, "none", None, False, 0, max_batches=s.val_max_batches, stage="search")
                sl = None
                if CellMethod.IAC_SHAPLEY in methods.values():
                    sl = make_loader(cfg, self.index, a_split, s.shapley_batch_size, "none", None, True, seed + 2, stage="search")
                search_results = run_search(model, archs, methods, cfg, tl, vl, el, self._loss(model), self.device, sev,
                                            sdir, self.index.num_classes, self.should_stop, shapley_loader=sl)
                sev.emit("stage_end", results=search_results)
                model.cpu()
            else:
                ev.log("search stage disabled and no search results found; skipping variant")
                return
        result["search"] = search_results

        # ---- genotypes
        genotypes = self._resolve_genotypes(variant, seed, skips, search_results)
        result["genotypes"] = {str(k): (g.to_string() if g else None) for k, g in genotypes.items()}
        ev.emit("genotypes", genotypes=result["genotypes"])

        # ---- train cells
        model = self._backbone()
        install_final_cells(model, cfg, variant, genotypes)
        # without cells the train stage still runs when the backbone is trainable: a "fine-tune only" control
        # (a variant whose skips are all "none" / "drop" has nothing to train with a frozen backbone: evaluated only)
        trainable_cells = (any(p.requires_grad for p in model.fusions.parameters()) or not cfg.train.freeze_backbone)
        tdir = out / "train"
        if trainable_cells:
            if not (tdir / "done.json").exists() and "train" not in self.stages:
                ev.log("train stage disabled and no trained cells found; skipping variant")
                return
            if not (tdir / "done.json").exists():
                self._init_cells(model, variant, skips, out / "search", genotypes)
                tev = ev.child(stage="train")
                tev.emit("stage_start")
                t = cfg.train
                if t.freeze_backbone:
                    model.freeze_backbone(t.freeze_norm_stats)
                model.to(self.device)
                params = [p for p in model.parameters() if p.requires_grad]
                tl = make_loader(cfg, self.index, t.data, t.batch_size, t.augmentation, t.iterations_per_epoch, True, seed)
                vl = make_loader(cfg, self.index, "val", t.batch_size, "none", None, False, 0, max_batches=t.val_max_batches)
                fusions = [f for f in model.fusions if isinstance(f, CellFusion)]
                if t.cell_init == "identity" and fusions and not (tdir / "last.pt").exists():
                    result["identity_init"] = identity_init_cells(model, fusions, tl, self.device, tev, cfg.runtime.amp)
                if t.cell_match_epochs and fusions and not (tdir / "last.pt").exists():
                    result["cell_match"] = match_cells(model, fusions, tl, t.cell_match_epochs, t.optimizer.lr,
                                                       self.device, tev, cfg.runtime.amp, self.should_stop)
                info = train_model(model, params, t, tl, vl, self._loss(model), self.device, tev, tdir,
                                   self.index.num_classes, cfg.runtime.amp, self.should_stop, stage="train")
                (tdir / "done.json").write_text(json.dumps({k: v for k, v in info.items() if k != "history"}))
                tev.emit("stage_end", **{k: v for k, v in info.items() if k != "history"})
            else:
                ck = torch.load(tdir / "best.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(ck["model"])
            result["train"] = json.loads((tdir / "done.json").read_text())
        result["cell_parameters"] = int(sum(p.numel() for p in model.fusions.parameters()))
        result["total_parameters"] = int(sum(p.numel() for p in model.parameters()))
        result["inner_channels"] = {str(sp.index): (inner_channels(cfg, variant.assignment(sp.index), sp)
                                                    if variant.assignment(sp.index).method != CellMethod.NONE else None)
                                    for sp in skips}

        # ---- evaluate
        if cfg.evaluation.enabled and "eval" in self.stages:
            edir = out / "eval"
            if not (edir / "summary.json").exists():
                model.to(self.device)
                evaluate_cases(model, self.index.split(cfg.evaluation.split), cfg, self.device, self.index.num_classes,
                               edir, ev.child(stage="eval"), variant.name)
            result["eval"] = json.loads((edir / "summary.json").read_text())
        model.cpu()
        result["complete"] = True
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2))
        ev.emit("variant_end", result={k: v for k, v in result.items() if k != "search"})

    def _init_cells(self, model, variant: VariantConfig, skips, search_dir: Path, genotypes) -> None:
        """Rewind (search_init) or inherit (search_final) the weights of searched cells."""
        mode = self.cfg.train.cell_init
        if mode in ("random", "identity"):  # identity: set after the loaders exist (needs training batches)
            return
        path = search_dir / ("search_init.pt" if mode == "search_init" else "search_final.pt")
        if not path.exists():
            return
        state = torch.load(path, map_location="cpu", weights_only=False)["fusions"]
        style = op_style(self.cfg)
        c = self.cfg.cell
        for sp in skips:
            a = variant.assignment(sp.index)
            if not a.method.is_search:
                continue
            prefix = f"{sp.index}.cell."
            sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            scell = SearchCell(model.ndim, sp.decoder_channels, sp.skip_channels, inner_channels(self.cfg, a, sp),
                               sp.out_channels, c.num_nodes, c.num_concat, c.primitives, style, c.partial_channels,
                               c.output_adapter, c.input_adapter)
            scell.load_state_dict(sub)
            fusion = model.fusions[sp.index]
            if isinstance(fusion, CellFusion) and isinstance(fusion.cell, DiscreteCell):
                fusion.cell.load_from_search_cell(scell)

    # ------------------------------------------------------------------ genotype resolution
    def _source_genotype(self, ref: str, variant: VariantConfig, seed: int, search_results: dict) -> Genotype:
        if ref.startswith("group:"):
            g = ref.split(":", 1)[1]
            if g not in search_results:
                raise KeyError(f"{variant.name}: source group {g!r} is not searched in this variant")
            return Genotype.parse(search_results[g]["genotype"])
        if ref.startswith("variant:"):
            body = ref.split(":", 1)[1]
            epoch = None
            if "@epoch=" in body:
                body, ep = body.split("@epoch=")
                epoch = self._stop_epoch(ep.split(":", 1)[1], seed) if ep.startswith("stop:") else int(ep)
            parts = body.split(":")
            other = parts[0]
            sdir = self.out / f"seed_{seed}" / other / "search"
            res = json.loads((sdir / "genotypes.json").read_text())
            group = parts[1] if len(parts) > 1 else next(iter(res))
            if epoch is not None:
                return Genotype.parse(load_epoch_genotype(sdir, group, epoch))
            return Genotype.parse(res[group]["genotype"])
        if ref.startswith("file:"):
            return Genotype.parse(Path(ref[5:]).expanduser().read_text())
        return Genotype.parse(ref)

    def _stop_epoch(self, ref: str, seed: int) -> int:
        """``<variant>[:<group>]`` -> epoch at which that variant's search group stopped (e.g. IAC-LTH)."""
        name, _, group = ref.partition(":")
        res = json.loads((self.out / f"seed_{seed}" / name / "search" / "genotypes.json").read_text())
        entry = res[group] if group else next(iter(res.values()))
        return int(entry["stop_epoch"])

    def _resolve_genotypes(self, variant: VariantConfig, seed: int, skips, search_results: dict) -> dict[int, Genotype | None]:
        cfg = self.cfg
        out: dict[int, Genotype | None] = {}
        random_cache: dict[tuple, Genotype] = {}
        style = op_style(cfg)
        for sp in skips:
            a = variant.assignment(sp.index)
            m = a.method
            group = a.group or m.value
            if m in (CellMethod.NONE, CellMethod.ADAPTER) or m.is_skip_module:
                out[sp.index] = None
            elif m.is_search:
                out[sp.index] = Genotype.parse(search_results[variant.group_of(sp.index)]["genotype"])
            elif m == CellMethod.FIXED:
                if not a.genotype:
                    raise ValueError(f"{variant.name}: skip {sp.index} uses 'fixed' without a genotype")
                out[sp.index] = self._source_genotype(a.genotype, variant, seed, search_results)
            else:
                key = (m, group)
                if key not in random_cache:
                    rseed = a.seed if a.seed is not None else _stable_seed(seed, variant.name, group)
                    if m == CellMethod.RANDOM:
                        random_cache[key] = uniform_random_genotype(rseed, cfg.cell.num_nodes, cfg.cell.edges_per_node,
                                                                    cfg.cell.primitives, cfg.cell.num_concat)
                    else:
                        if not a.source:
                            raise ValueError(f"{variant.name}: {m.value} requires a 'source' genotype")
                        src = self._source_genotype(a.source, variant, seed, search_results)
                        if m == CellMethod.RANDOM_MATCHED:
                            random_cache[key] = matched_random_genotypes(src, 1, rseed, cfg.cell.edges_per_node)[0]
                        else:
                            group_skips = [s for s in skips if variant.assignment(s.index).method == m
                                           and (variant.assignment(s.index).group or m.value) == group]
                            stages = [StageShape(inner_channels(cfg, variant.assignment(s.index), s),
                                                 s.spatial_shape(tuple(cfg.stage_patch("train")))) for s in group_skips]
                            geno, prof = budget_matched_random_genotypes(src, 1, rseed, stages, style, a.budget_tolerance,
                                                                         cfg.cell.edges_per_node, cfg.cell.primitives)[0]
                            self.events.emit("random_budget", variant=variant.name, seed=seed, group=group,
                                             source=src.to_string(), profile=prof,
                                             source_profile=genotype_cost_profile(src, stages, style))
                            random_cache[key] = geno
                out[sp.index] = random_cache[key]
        return out

    # ------------------------------------------------------------------ summary
    def summarize(self) -> dict:
        return summarize_study(self.cfg, self.out, self.events)


def summarize_study(cfg: StudyConfig, out: Path, events: EventLogger | None = None) -> dict:
    """Aggregate ``reference/`` and ``seed_<s>/<variant>/`` results of a study folder (any backend)."""
    backend = cfg.backend.engine
    rows = []
    ref_eval = out / "reference" / "eval"
    if (ref_eval / "summary.json").exists():
        s = json.loads((ref_eval / "summary.json").read_text())
        rows.append({"variant": "reference", "backend": backend, "seed": None, "dice": s["dice"]["mean"],
                     "hd95": s.get("hd95", {}).get("mean"), "search_epochs": None, "search_time_s": None})
    per_variant_cases: dict[str, list[Path]] = {}
    for seed in cfg.runtime.seeds:
        for v in variant_order(cfg):
            rp = out / f"seed_{seed}" / v.name / "result.json"
            if not rp.exists():
                continue
            r = json.loads(rp.read_text())
            search = r.get("search") or {}
            epochs = [g.get("stop_epoch") for g in search.values() if g.get("stop_epoch")]
            times = [g.get("search_time_s") for g in search.values() if g.get("search_time_s")]
            ev = r.get("eval", {})
            rows.append({"variant": v.name, "backend": r.get("backend", backend), "seed": seed, "dice": ev.get("dice", {}).get("mean"),
                         "hd95": ev.get("hd95", {}).get("mean"), "search_epochs": max(epochs) if epochs else None,
                         "search_time_s": max(times) if times else None,
                         "train_time_s": (r.get("train") or {}).get("train_time_s"),
                         "cell_parameters": r.get("cell_parameters"), "genotype": next(iter(r.get("genotypes", {}).values()), None)})
            pc = out / f"seed_{seed}" / v.name / "eval" / "per_case.csv"
            if pc.exists():
                per_variant_cases.setdefault(v.name, []).append(pc)
    agg = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        sel = [r for r in rows if r["variant"] == name]

        def ms(key, sel=sel):
            vals = [r[key] for r in sel if r.get(key) is not None]
            return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)} if vals else None

        agg[name] = {"dice": ms("dice"), "hd95": ms("hd95"), "search_epochs": ms("search_epochs"),
                     "search_time_s": ms("search_time_s")}
    paired = {}
    ref_cases = ref_eval / "per_case.csv"
    if ref_cases.exists():
        for name, files in per_variant_cases.items():
            merged = out / "summary_cache" / f"{name}_mean_per_case.csv"
            _average_per_case(files, merged)
            paired[name] = {"dice": paired_patient_deltas(ref_cases, merged, "dice"),
                            "hd95": paired_patient_deltas(ref_cases, merged, "hd95")}
    summary = {"backend": backend, "study": cfg.name, "rows": rows, "aggregate": agg, "paired_vs_reference": paired}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / "summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    if events is not None:
        events.emit("summary", summary=summary)
    return summary


def _average_per_case(files: list[Path], out: Path) -> None:
    """Average each case over seeds (patient-level paired statistics as in the IAC-LTH study)."""
    data: dict[str, dict] = {}
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                d = data.setdefault(r["case_id"], {"case_id": r["case_id"], "group": r["group"], "dice": [], "hd95": []})
                for k in ("dice", "hd95"):
                    if r.get(k) not in (None, "", "nan"):
                        d[k].append(float(r[k]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case_id", "group", "dice", "hd95"])
        w.writeheader()
        for d in data.values():
            w.writerow({"case_id": d["case_id"], "group": d["group"],
                        "dice": np.mean(d["dice"]) if d["dice"] else "", "hd95": np.mean(d["hd95"]) if d["hd95"] else ""})


def run_study(cfg: StudyConfig, output_dir=None, only_variants=None, stages=None, echo: bool = True) -> dict:
    if cfg.backend.engine == "tensorflow":
        from iacstudio.site import apply_site_defaults
        from iacstudio.tf_bridge.runner import run_tf_study

        apply_site_defaults(cfg)

        return run_tf_study(cfg, output_dir, only_variants, stages, echo)
    out = Path(output_dir or cfg.output_dir).expanduser()
    events = EventLogger(out / "events.jsonl", echo=echo)
    try:
        return StudyRunner(cfg, out, events, only_variants, stages).run()
    finally:
        events.close()
