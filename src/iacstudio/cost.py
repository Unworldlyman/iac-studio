"""Cost estimation before running a study.

``estimate``: analytic, device-free. The network is instantiated on the ``meta`` device (no memory is
allocated), one forward pass records every tensor autograd saves for the backward pass (given the frozen
backbone and the trainable cells of the stage) and FLOPs are counted with ``torch.utils.flop_counter``.
Peak training memory is approximated as

    parameters + gradients + optimiser state + saved activations x 1.1 + CUDA overhead.

``probe``: measures the real peak memory and time per iteration on a CUDA device by running a few
training steps of the stage with random data of the configured shape.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from iacstudio.config import CellMethod, StudyConfig, VariantConfig
from iacstudio.engine.assembly import build_backbone, install_final_cells, install_search_cells, op_style
from iacstudio.nas.random_cells import operation_cost
from iacstudio.search_space.genotype import Genotype

MB = 2**20


@dataclass
class StageEstimate:
    variant: str
    stage: str
    batch_size: int
    input_shape: list[int]
    params_total: int
    params_trainable: int
    flops_forward: int  # per batch
    activation_bytes: int
    parameter_bytes: int
    gradient_bytes: int
    optimizer_bytes: int
    overhead_bytes: int
    peak_bytes: int
    per_skip: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    measured: dict | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["peak_mb"] = self.peak_bytes / MB
        d["activation_mb"] = self.activation_bytes / MB
        return d


def _optimizer_bytes(params: int, name: str, momentum: float) -> int:
    if name in ("adam", "adamw"):
        return 8 * params
    return 4 * params if momentum > 0 else 0


def upper_bound_genotype(cfg: StudyConfig, channels: int = 32) -> Genotype:
    """Most expensive admissible genotype (used when the searched genotype is not known yet)."""
    style = op_style(cfg)
    spatial = tuple([16] * cfg.dataset.dimensionality)
    op = max(cfg.cell.primitives, key=lambda p: operation_cost(p, channels, spatial, style)[1])
    edges = []
    for node in range(cfg.cell.num_nodes):
        for src in range(min(cfg.cell.edges_per_node, node + 2)):
            edges.append((op, node, src))
    n, c = cfg.cell.num_nodes, cfg.cell.num_concat
    return Genotype.from_edges(edges, concat=range(n - c + 2, n + 2), num_nodes=n)


def _placeholder_genotypes(cfg: StudyConfig, variant: VariantConfig, skips, known: dict | None) -> tuple[dict, list[str]]:
    notes, genos = [], {}
    ub = upper_bound_genotype(cfg)
    for sp in skips:
        a = variant.assignment(sp.index)
        if a.method in (CellMethod.NONE, CellMethod.ADAPTER) or a.method.is_skip_module:
            continue
        if known and sp.index in known and known[sp.index] is not None:
            genos[sp.index] = known[sp.index]
        elif a.method == CellMethod.FIXED and a.genotype and a.genotype.lstrip().startswith("Genotype("):
            genos[sp.index] = Genotype.parse(a.genotype)
        elif a.method == CellMethod.FIXED and a.genotype and a.genotype.startswith("file:"):
            try:
                genos[sp.index] = Genotype.parse(Path(a.genotype[5:]).expanduser().read_text())
            except OSError:
                genos[sp.index] = ub
        else:
            genos[sp.index] = ub
    if any(g is ub for g in genos.values()):
        notes.append("Genotype not known yet: the training-stage estimate uses an upper-bound cell "
                     f"({ub.edges[0][0]} on every edge).")
    return genos, notes


def _build(cfg: StudyConfig, variant: VariantConfig, stage: str, in_channels: int, num_classes: int, device,
           genotypes: dict | None):
    model = build_backbone(cfg, in_channels, num_classes, load_weights=False, pretrained_encoder=False)
    model.to(device)
    notes: list[str] = []
    archs = {}
    if stage == "search":
        archs, _ = install_search_cells(model, cfg, variant)
        for a in archs.values():
            a.to(device)
    elif stage == "train":
        genos, notes = _placeholder_genotypes(cfg, variant, model.skip_points(), genotypes)
        install_final_cells(model, cfg, variant, genos)
    model.to(device)
    if stage in ("search", "train") and (stage == "search" or cfg.train.freeze_backbone):
        model.freeze_backbone(cfg.train.freeze_norm_stats)
    return model, archs, notes


def _stage_batch(cfg: StudyConfig, stage: str) -> int:
    return {"search": cfg.search.batch_size, "train": cfg.train.batch_size, "reference": cfg.reference.batch_size,
            "eval": cfg.evaluation.batch_size}[stage]


def _input_shape(cfg: StudyConfig, model, in_channels: int, batch: int, stage: str = "train") -> list[int]:
    patch = cfg.stage_patch(stage) if stage in ("search", "train", "reference") else cfg.dataset.patch_size
    spatial = [int(math.ceil(s / d) * d) for s, d in zip(patch, model.input_divisor)]
    return [batch, in_channels, *spatial]


def estimate(cfg: StudyConfig, variant: VariantConfig | str, stage: str, in_channels: int, num_classes: int,
             genotypes: dict | None = None) -> StageEstimate:
    """Analytic estimate for ``stage`` in {"reference", "search", "train", "eval"}."""
    if isinstance(variant, str):
        variant = cfg.variant(variant)
    meta = torch.device("meta")
    with torch.device(meta):
        model, archs, notes = _build(cfg, variant, "train" if stage == "eval" else stage, in_channels, num_classes, meta,
                                     genotypes)
    batch = _stage_batch(cfg, stage)
    shape = _input_shape(cfg, model, in_channels, batch, stage)
    if stage == "reference":
        for p in model.parameters():
            p.requires_grad_(True)
    params = list(model.parameters()) + [p for a in archs.values() for p in a.parameters()]
    param_ids = {id(p) for p in params}
    total = sum(p.numel() for p in params)
    trainable = sum(p.numel() for p in params if p.requires_grad)
    x = torch.empty(shape, device=meta)
    saved: dict[int, tuple[int, torch.Tensor]] = {}

    def pack(t: torch.Tensor):
        if id(t) in param_ids or isinstance(t, nn.Parameter):
            return t
        base = t._base if t._base is not None else t
        if id(base) in param_ids:
            return t
        key = id(base)
        if key not in saved:
            saved[key] = (base.numel() * base.element_size(), base)
        return t

    from torch.utils.flop_counter import FlopCounterMode

    model.train()
    if stage == "eval":
        model.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            outs = model(x)
        flops = fc.get_total_flops()
        largest = max(o.numel() * 4 for o in outs)
        act = 0
        notes.append("Inference estimate for one patch batch; full-volume 2D inference uses whole slices.")
        act_bytes = 3 * largest
    else:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), FlopCounterMode(display=False) as fc:
            outs = model(x)
            _ = sum(torch.log_softmax(o, 1).mean() for o in outs)
        flops = fc.get_total_flops()
        act = sum(v[0] for v in saved.values())
        act_bytes = int(act * (0.6 if cfg.runtime.amp else 1.0) * 1.1)
    if cfg.runtime.amp:
        notes.append("Mixed precision: activation memory scaled by an approximate factor of 0.6.")
    if cfg.backend.engine == "tensorflow":
        notes.append("TensorFlow backend: memory and FLOPs are estimated for the PyTorch implementation of the same "
                     "network; the TF implementation allocates memory differently (use the measurements of the TF run).")
    if stage == "search":
        w = cfg.search.weights_optimizer
        cell = sum(p.numel() for p in model.fusions.parameters() if p.requires_grad)
        arch = sum(p.numel() for a in archs.values() for p in a.parameters())
        opt = _optimizer_bytes(cell, w.name, w.momentum) + _optimizer_bytes(arch, cfg.search.arch_optimizer.name, 0)
        if any(variant.assignment(sp.index).method == CellMethod.IAC_SHAPLEY for sp in model.skip_points()):
            notes.append("Shapley-guided search additionally evaluates the supernet 2 x shapley_mc_samples x (live "
                         "operations) times per epoch on batches of shapley_batch_size (inference only, no extra peak "
                         "memory).")
        if any(variant.assignment(sp.index).method == CellMethod.IAC for sp in model.skip_points()):
            notes.append("IAC (full search) additionally runs an architecture step on a validation batch per step "
                         "(same peak memory, roughly twice the compute).")
    elif stage == "eval":
        opt = 0
    else:
        o = cfg.train.optimizer if stage == "train" else cfg.reference.optimizer
        opt = _optimizer_bytes(trainable, o.name, o.momentum)
    grads = 0 if stage == "eval" else 4 * trainable
    overhead = cfg.runtime.cuda_memory_overhead_mb * MB
    peak = 4 * total + grads + opt + act_bytes + overhead
    per_skip = []
    for sp in model.skip_points():
        f = model.fusions[sp.index]
        a = variant.assignment(sp.index)
        cell = getattr(f, "cell", None)
        per_skip.append({"index": sp.index, "name": sp.name, "method": "none" if stage == "reference" else a.method.value,
                         "skip_channels": sp.skip_channels, "decoder_channels": sp.decoder_channels,
                         "inner_channels": getattr(cell, "inner_channels", None),
                         "params": sum(p.numel() for p in f.parameters()),
                         "spatial": list(sp.spatial_shape(tuple(shape[2:])))})
    return StageEstimate("reference" if stage == "reference" else variant.name, stage, batch, shape, total, trainable, int(flops), act_bytes, 4 * total, grads, opt,
                         overhead, int(peak), per_skip, notes)


def probe(cfg: StudyConfig, variant: VariantConfig | str, stage: str, in_channels: int, num_classes: int,
          steps: int = 3, device: str = "cuda", genotypes: dict | None = None) -> dict:
    """Run a few real training steps with random data and measure peak CUDA memory and time per step."""
    if isinstance(variant, str):
        variant = cfg.variant(variant)
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return {"ok": False, "error": "CUDA device not available on this host"}
    from iacstudio.engine.losses import DeepSupervisionLoss

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        model, archs, notes = _build(cfg, variant, stage, in_channels, num_classes, dev, genotypes)
        if stage == "reference":
            for p in model.parameters():
                p.requires_grad_(True)
        batch = _stage_batch(cfg, stage)
        shape = _input_shape(cfg, model, in_channels, batch, stage)
        loss_fn = DeepSupervisionLoss(num_classes, cfg.loss.dice_weight, model.deep_supervision_mode,
                                      cfg.loss.deep_supervision)
        params = [p for p in model.parameters() if p.requires_grad] + [p for a in archs.values() for p in a.parameters()]
        if stage == "search":
            opt = torch.optim.SGD(params, lr=1e-6, momentum=cfg.search.weights_optimizer.momentum)
        else:
            opt = torch.optim.Adam(params, lr=1e-6)
        double = stage == "search" and any(variant.assignment(sp.index).method == CellMethod.IAC for sp in model.skip_points())
        model.train()
        times = []
        for i in range(steps + 1):
            x = torch.randn(shape, device=dev)
            y = torch.randint(0, num_classes, [shape[0], *shape[2:]], device=dev)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(2 if double else 1):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=cfg.runtime.amp):
                    loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
            torch.cuda.synchronize(dev)
            if i > 0:
                times.append(time.perf_counter() - t0)
        return {"ok": True, "stage": stage, "variant": variant.name, "batch_size": batch, "input_shape": shape,
                "peak_allocated_mb": torch.cuda.max_memory_allocated(dev) / MB,
                "peak_reserved_mb": torch.cuda.max_memory_reserved(dev) / MB,
                "seconds_per_iteration": sum(times) / len(times), "device": torch.cuda.get_device_name(dev),
                "total_memory_mb": torch.cuda.get_device_properties(dev).total_memory / MB, "notes": notes}
    except torch.cuda.OutOfMemoryError as exc:
        return {"ok": False, "stage": stage, "variant": variant.name, "error": f"out of memory: {exc}".splitlines()[0]}
    finally:
        torch.cuda.empty_cache()
