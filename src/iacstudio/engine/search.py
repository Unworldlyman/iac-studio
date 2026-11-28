"""Architecture search over implanted search cells.

Two strategies can be mixed in one supernet (each search group has its own alpha/beta):

* ``iac``     - first-order differentiable search with a fixed budget (``search.iac_epochs``). After the
                warm-up, every training step first updates the group's architecture parameters on a
                validation batch and then the cell weights on a training batch (reference IAC).
* ``iac_lth`` - architecture parameters and cell weights are updated jointly on the training batch; after
                every epoch the JS-stability pruning of :mod:`iacstudio.nas.lth` is applied and the group stops
                as soon as every edge has a single operation (reference IAC-LTH; experimental).
* ``iac_shapley`` - joint updates as for IAC-LTH; after every epoch Monte Carlo Shapley values of the live
                operations are estimated on held-out batches and operations / edges are pruned
                (:mod:`iacstudio.nas.shapley`); the group stops when two edges with one operation each remain
                per node (Scientific Reports 2026).

The frozen backbone is never updated. Genotype snapshots of every epoch are stored, which allows
budget-matched truncated-IAC controls (``variant:<name>:<group>@epoch=N``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from iacstudio.config import CellMethod, StudyConfig
from iacstudio.engine.common import build_optimizer, infinite, save_checkpoint
from iacstudio.engine.events import EventLogger
from iacstudio.engine.train import StudyCancelled, validate
from iacstudio.nas.lth import LTHPruner
from iacstudio.nas.shapley import ShapleyPruner
from iacstudio.search_space.arch_params import ArchitectureParameters


def _force_single_op(arch: ArchitectureParameters) -> None:
    theta = arch.raw_importance()
    mask = arch.alpha_mask.cpu().numpy().copy()
    for e in range(mask.shape[0]):
        active = np.where(mask[e] > 0)[0]
        if len(active) > 1:
            keep = active[np.argmax(theta[e][active])]
            mask[e] = 0
            mask[e, keep] = 1
    arch.set_masks(alpha_mask=mask)


def run_search(model, archs: dict[str, ArchitectureParameters], methods: dict[str, CellMethod], cfg: StudyConfig,
               train_loader, val_loader, eval_loader, loss_fn, device: torch.device, events: EventLogger, out_dir: Path,
               num_classes: int, should_stop: Callable[[], bool] = lambda: False, shapley_loader=None) -> dict:
    s = cfg.search
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    for a in archs.values():
        a.to(device)
    cell_params = [p for p in model.fusions.parameters() if p.requires_grad]
    w_opt = build_optimizer(cell_params, s.weights_optimizer)
    a_opts = {g: build_optimizer(a.parameters(), s.arch_optimizer) for g, a in archs.items()}
    amp = cfg.runtime.amp and device.type == "cuda"
    w_scaler = torch.amp.GradScaler("cuda", enabled=amp)  # weight step (+ joint arch step of IAC-LTH / Shapley)
    a_scaler = torch.amp.GradScaler("cuda", enabled=amp)  # separate arch step of IAC on validation batches
    budgets = {g: {CellMethod.IAC: s.iac_epochs, CellMethod.IAC_SHAPLEY: s.shapley_max_epochs}.get(m, s.lth_max_epochs)
               for g, m in methods.items()}
    max_epochs = max(budgets.values())
    pruners = {
        g: LTHPruner(a.num_edges, a.num_nodes, s.lth_eps0, s.lth_kappa, s.lth_z_threshold, cfg.cell.edges_per_node)
        for g, a in archs.items() if methods[g] == CellMethod.IAC_LTH
    }
    shapleys = {
        g: ShapleyPruner(a.num_edges, len(a.primitives), a.num_nodes, s.shapley_z_threshold, s.shapley_ema_start_epoch,
                         s.shapley_decay)
        for g, a in archs.items() if methods[g] == CellMethod.IAC_SHAPLEY
    }
    state = {g: {"method": methods[g].value, "done": False, "stop_epoch": None, "search_time_s": None, "forced": False}
             for g in archs}
    history: list[dict] = []
    start_epoch, elapsed = 1, 0.0
    ck_path = out_dir / "search_state.pt"
    init_path = out_dir / "search_init.pt"
    snap_path = out_dir / "genotypes_per_epoch.jsonl"

    if ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.fusions.load_state_dict(ck["fusions"])
        for g, a in archs.items():
            a.load_state_dict(ck["archs"][g])
            a_opts[g].load_state_dict(ck["arch_opts"][g])
        w_opt.load_state_dict(ck["w_opt"])
        if ck.get("scalers"):
            w_scaler.load_state_dict(ck["scalers"]["w"])
            a_scaler.load_state_dict(ck["scalers"]["a"])
        for g, p in pruners.items():
            p.load_state_dict(ck["pruners"][g])
        for g, p in shapleys.items():
            p.load_state_dict(ck.get("shapley", {}).get(g, {}))
        state, history, start_epoch, elapsed = ck["state"], ck["history"], ck["epoch"] + 1, ck["elapsed"]
        events.log(f"resumed search at epoch {start_epoch}")
    else:
        save_checkpoint(init_path, fusions=model.fusions.state_dict(), archs={g: a.state_dict() for g, a in archs.items()})
        snap_path.write_text("")

    val_iter = infinite(val_loader) if any(m == CellMethod.IAC for m in methods.values()) else None
    shap_iter = infinite(shapley_loader if shapley_loader is not None else val_loader) if shapleys else None
    # reuse of the frozen encoder in the Monte Carlo passes (the search always freezes the backbone)
    cache_encoder = bool(shapleys) and s.shapley_cache_encoder and getattr(model, "supports_encoder_cache", False) \
        and not any(p.requires_grad for p in model.backbone_parameters())
    if shapleys and s.shapley_cache_encoder and not cache_encoder:
        events.log("Shapley: encoder features are not reused (backbone without encode/decode split or not frozen)")
    events.emit("search_config", groups={g: m.value for g, m in methods.items()}, budgets=budgets,
                warmup_epochs=s.warmup_epochs, steps_per_epoch=len(train_loader))

    for epoch in range(start_epoch, max_epochs + 1):
        if all(st["done"] for st in state.values()):
            break
        model.train()
        searching = {g for g in archs if not state[g]["done"] and epoch > s.warmup_epochs}
        iac_active = [g for g in searching if methods[g] == CellMethod.IAC]
        lth_active = [g for g in searching if methods[g] == CellMethod.IAC_LTH]
        shap_active = [g for g in searching if methods[g] == CellMethod.IAC_SHAPLEY]
        joint_active = lth_active + shap_active
        for g, a in archs.items():
            a.alphas.requires_grad_(g in searching)
            a.betas.requires_grad_(g in searching)
        theta_old = {g: archs[g].raw_importance() for g in lth_active}
        t0 = time.perf_counter()
        running, count = 0.0, 0
        for x, y in train_loader:
            if should_stop():
                raise StudyCancelled()
            if iac_active:
                vx, vy = next(val_iter)
                vx, vy = vx.to(device, non_blocking=True), vy.to(device, non_blocking=True)
                for g in iac_active:
                    a_opts[g].zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    a_loss = loss_fn(model(vx), vy)
                a_scaler.scale(a_loss).backward()
                for g in iac_active:
                    a_scaler.step(a_opts[g])
                a_scaler.update()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            w_opt.zero_grad(set_to_none=True)
            for opt in a_opts.values():
                opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = loss_fn(model(x), y)
            w_scaler.scale(loss).backward()
            w_scaler.step(w_opt)
            for g in joint_active:
                w_scaler.step(a_opts[g])
            w_scaler.update()
            running += float(loss.detach()) * x.shape[0]
            count += x.shape[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - t0
        elapsed += epoch_time

        prune_info = {}
        for g in lth_active:
            if epoch < s.warmup_epochs + 2:
                continue
            a = archs[g]
            theta_new = a.raw_importance()
            mask, edge_events = pruners[g].step(theta_old[g], theta_new, a.alpha_mask.cpu().numpy())
            a.set_masks(alpha_mask=mask)
            pruned = [ev for ev in edge_events if ev["pruned"]]
            prune_info[g] = {"active_ops": int(mask.sum()), "pruned_edges": len(pruned)}
            events.emit("prune", stage="search", group=g, epoch=epoch, edges=edge_events,
                        alpha_mask=a.alpha_mask.cpu().numpy(), active_ops=int(mask.sum()))
            if pruners[g].finished:
                am, bm = pruners[g].finalize(theta_new, a.alpha_mask.cpu().numpy(), a.beta_mask.cpu().numpy())
                a.set_masks(alpha_mask=am, beta_mask=bm)
                state[g].update(done=True, stop_epoch=epoch, search_time_s=elapsed)
                events.log(f"IAC-LTH group {g} converged at epoch {epoch}")
        for g in shap_active:
            t1 = time.perf_counter()
            info = _shapley_epoch(model, archs[g], shapleys[g], shap_iter, loss_fn, device, s.shapley_mc_samples, epoch, g,
                                  should_stop, cache_encoder=cache_encoder, amp=amp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            shap_time = time.perf_counter() - t1  # the Monte Carlo evaluation is part of the search cost
            epoch_time += shap_time
            elapsed += shap_time
            prune_info[g] = info
            events.emit("prune", stage="search", group=g, epoch=epoch, method="iac_shapley",
                        alpha_mask=archs[g].alpha_mask.cpu().numpy(), active_ops=info["active_ops"],
                        shapley=shapleys[g].values, pruned_ops=info["pruned_ops"], pruned_edges=info["pruned_edges"])
            if shapleys[g].finished(archs[g].alpha_mask.cpu().numpy()):
                state[g].update(done=True, stop_epoch=epoch, search_time_s=elapsed)
                events.log(f"Shapley group {g} converged at epoch {epoch}")
            shapleys[g].end_epoch()
        for g, m in methods.items():
            if state[g]["done"]:
                continue
            if epoch >= budgets[g]:
                if m == CellMethod.IAC_SHAPLEY:
                    a = archs[g]
                    am, bm = shapleys[g].finalize(a.alpha_mask.cpu().numpy(), a.beta_mask.cpu().numpy())
                    a.set_masks(alpha_mask=am, beta_mask=bm)
                    state[g]["forced"] = True
                    events.log(f"Shapley group {g} reached the epoch cap; forced discretisation")
                if m == CellMethod.IAC_LTH:
                    _force_single_op(archs[g])
                    a = archs[g]
                    am, bm = pruners[g].finalize(a.raw_importance(), a.alpha_mask.cpu().numpy(), a.beta_mask.cpu().numpy())
                    a.set_masks(alpha_mask=am, beta_mask=bm)
                    state[g]["forced"] = True
                    events.log(f"IAC-LTH group {g} reached the epoch cap; forced discretisation")
                state[g].update(done=True, stop_epoch=epoch, search_time_s=elapsed)

        rec = {"epoch": epoch, "train_loss": running / max(count, 1), "time_s": epoch_time, "elapsed_s": elapsed,
               "searching": sorted(searching)}
        if eval_loader is not None and (epoch % s.val_every == 0):
            rec["val_loss"], rec["val_dice"] = validate(model, eval_loader, loss_fn, device, num_classes, cfg.runtime.amp)
        groups_rec = {}
        with snap_path.open("a") as fh:
            for g, a in archs.items():
                geno_w = a.derive_genotype(cfg.cell.edges_per_node, s.genotype_op_threshold)
                pruning = methods[g] in (CellMethod.IAC_LTH, CellMethod.IAC_SHAPLEY)
                geno = a.derive_genotype_from_masks() if (pruning and state[g]["done"]) else geno_w
                fh.write(json.dumps({"epoch": epoch, "group": g, "genotype": geno.to_string(),
                                     "genotype_from_weights": geno_w.to_string()}) + "\n")
                groups_rec[g] = {"method": methods[g].value, "done": state[g]["done"],
                                 "active_ops": int(a.alpha_mask.sum().item()), "genotype": geno.to_string(),
                                 "importance": a.raw_importance(), "normalized_importance": a.normalized_importance()}
        rec_small = {k: v for k, v in rec.items()}
        history.append(rec_small)
        events.emit("epoch", stage="search", groups=groups_rec, prune=prune_info,
                    peak_memory_mb=(torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None),
                    **rec)
        save_checkpoint(ck_path, fusions=model.fusions.state_dict(), archs={g: a.state_dict() for g, a in archs.items()},
                        arch_opts={g: o.state_dict() for g, o in a_opts.items()}, w_opt=w_opt.state_dict(),
                        pruners={g: p.state_dict() for g, p in pruners.items()},
                        shapley={g: p.state_dict() for g, p in shapleys.items()}, state=state, history=history,
                        epoch=epoch, elapsed=elapsed, scalers={"w": w_scaler.state_dict(), "a": a_scaler.state_dict()})

    results = {}
    for g, a in archs.items():
        if methods[g] in (CellMethod.IAC_LTH, CellMethod.IAC_SHAPLEY):
            geno = a.derive_genotype_from_masks()
        else:
            geno = a.derive_genotype(cfg.cell.edges_per_node, s.genotype_op_threshold)
        results[g] = {**state[g], "genotype": geno.to_string(), "num_nodes": a.num_nodes}
    save_checkpoint(out_dir / "search_final.pt", fusions=model.fusions.state_dict(),
                    archs={g: a.state_dict() for g, a in archs.items()})
    (out_dir / "genotypes.json").write_text(json.dumps(results, indent=2))
    events.emit("search_result", stage="search", results=results)
    return results


@torch.no_grad()
def _shapley_epoch(model, arch: ArchitectureParameters, pruner: ShapleyPruner, batches, loss_fn, device, mc_samples: int,
                   epoch: int, group: str, should_stop, cache_encoder: bool = False, amp: bool = False) -> dict:
    """Monte Carlo Shapley values of the live operations (supernet in inference mode with binary coalition masks),
    followed by the pruning step."""
    import zlib

    rng = np.random.default_rng([torch.initial_seed() % 2**32, epoch, zlib.crc32(group.encode())])
    am, bm = arch.alpha_mask.cpu().numpy(), arch.beta_mask.cpu().numpy()
    pruner.begin_epoch(epoch)
    ops = pruner.operations_to_analyze(am, bm)
    samples: dict[tuple[int, int], list[float]] = {o: [] for o in ops}
    was_training = model.training
    model.eval()
    try:
        for _ in range(mc_samples):
            if should_stop():
                raise StudyCancelled()
            vx, vy = next(batches)
            vx, vy = vx.to(device, non_blocking=True), vy.to(device, non_blocking=True)
            # the backbone is frozen and in eval mode, so its encoder features are the same for every coalition
            with torch.autocast(device.type, enabled=amp):
                feats = model.encode(vx) if cache_encoder else vx
            forward = model.decode if cache_encoder else model
            losses = []  # kept on the device: one synchronisation per sample instead of two per operation
            for edge, op in ops:
                c_ops, c_edges = pruner.coalition(rng, am, bm)
                (o0, e0), (o1, e1) = pruner.with_and_without(c_ops, c_edges, edge, op)
                with arch.fixed_weights(o0, e0), torch.autocast(device.type, enabled=amp):
                    losses.append(loss_fn(forward(feats), vy).detach().float())
                with arch.fixed_weights(o1, e1), torch.autocast(device.type, enabled=amp):
                    losses.append(loss_fn(forward(feats), vy).detach().float())
            values = torch.stack(losses).cpu().tolist() if losses else []
            for i, (edge, op) in enumerate(ops):
                samples[(edge, op)].append(values[2 * i] - values[2 * i + 1])  # without minus with the operation
    finally:
        model.train(was_training)
    for (edge, op), vals in samples.items():
        pruner.values[edge, op] += float(np.mean(vals))
    new_alpha, new_beta, info = pruner.prune(am, bm)
    arch.set_masks(alpha_mask=new_alpha, beta_mask=new_beta)
    info["evaluated_ops"] = len(ops)
    return info


def load_epoch_genotype(search_dir: Path, group: str, epoch: int) -> str:
    path = search_dir / "genotypes_per_epoch.jsonl"
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec["group"] == group and rec["epoch"] == epoch:
            return rec["genotype_from_weights"]
    raise KeyError(f"No genotype snapshot for group {group} at epoch {epoch} in {path}")
