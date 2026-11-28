"""Generic supervised training loop (reference U-Net and selected cells)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import torch

from iacstudio.config import TrainConfig
from iacstudio.engine.common import LRSchedule, build_optimizer, save_checkpoint
from iacstudio.engine.events import EventLogger


class StudyCancelled(RuntimeError):
    pass


@torch.no_grad()
def hard_dice_counts(logits: torch.Tensor, target: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    pred = logits.argmax(1)
    inter = torch.zeros(num_classes - 1, device=logits.device)
    denom = torch.zeros(num_classes - 1, device=logits.device)
    for c in range(1, num_classes):
        p, t = pred == c, target == c
        inter[c - 1] += (p & t).sum()
        denom[c - 1] += p.sum() + t.sum()
    return inter, denom


def dice_from_counts(inter: torch.Tensor, denom: torch.Tensor) -> float:
    valid = denom > 0
    if not valid.any():
        return float("nan")
    return float((2 * inter[valid] / denom[valid]).mean())


class NonFiniteOutputs(RuntimeError):
    """Raised by validate(..., check_finite=True) when the model produced non-finite logits."""


@torch.no_grad()
def validate(model, loader, loss_fn, device, num_classes: int, amp: bool,
             check_finite: bool = False) -> tuple[float, float]:
    model.eval()
    total, n = 0.0, 0
    inter = denom = None
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            outs = model(x)
        if check_finite and not bool(torch.isfinite(outs[0]).all()):
            raise NonFiniteOutputs("non-finite logits in validation")
        total += float(loss_fn(outs, y)) * x.shape[0]
        n += x.shape[0]
        i, d = hard_dice_counts(outs[0].float(), y, num_classes)
        inter = i if inter is None else inter + i
        denom = d if denom is None else denom + d
    return total / max(n, 1), dice_from_counts(inter, denom) if inter is not None else float("nan")


def match_cells(model, fusions, loader, epochs: int, lr: float, device: torch.device, events: EventLogger,
                amp: bool = False, should_stop: Callable[[], bool] = lambda: False) -> list[float]:
    """Train the cells to reproduce the concatenation they replace (mean relative MSE over the cells).

    Only the cell parameters are optimised; the segmentation loss is not used."""
    optimizer = torch.optim.Adam([p for f in fusions for p in f.parameters() if p.requires_grad], lr=lr)
    for f in fusions:
        f.match_losses = []
    history = []
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            running, count = 0.0, 0
            for x, _ in loader:
                if should_stop():
                    raise StudyCancelled()
                x = x.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                for f in fusions:
                    f.match_losses.clear()
                with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                    model(x)
                loss = torch.stack([e for f in fusions for e in f.match_losses]).mean()
                loss.backward()
                optimizer.step()
                running += float(loss.detach()) * x.shape[0]
                count += x.shape[0]
            history.append(running / max(count, 1))
            events.log(f"cell match epoch {epoch}: relative MSE {history[-1]:.4f}")
    finally:
        for f in fusions:
            f.match_losses = None
    return history


def _main_output(out):
    return out[0] if isinstance(out, (list, tuple)) else out


@torch.no_grad()
def identity_init_cells(model, fusions, loader, device: torch.device, events: EventLogger, amp: bool = False,
                        batches: int = 20, eps: float = 1e-3) -> dict:
    """``train.cell_init: identity``: estimate per-channel statistics of the cell inputs with every cell bypassed (the
    network is then exactly the reference), set each cell so that it outputs cat(dec, skip) with input shift
    ``max(0, -min) + std`` (keeps the shifted inputs of the ReLUs positive), and report how far the network output
    is from the bypassed one on a few training batches."""
    model.to(device).eval()
    for f in fusions:
        f.probe = {}
    xs = []
    try:
        for i, (x, _) in enumerate(loader):
            if i >= batches:
                break
            x = x.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                ref = _main_output(model(x))
            if len(xs) < 4:
                xs.append((x, ref.float()))
        stats = [f.probe for f in fusions]
    finally:
        for f in fusions:
            f.probe = None
    plans = []
    for f, st in zip(fusions, stats):
        shifts = []
        for key in ("dec", "skip"):
            p = st[key]
            mean = p["sum"] / p["n"]
            std = (p["sq"] / p["n"] - mean.pow(2)).clamp_min(0).sqrt()
            shifts.append((p["min"].neg().clamp_min(0) + std).cpu())
        plans.append(f.cell.init_identity(shifts[0], shifts[1], eps))
    model.to(device)
    err = []
    for x, ref in xs:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            out = _main_output(model(x)).float()
        err.append(float((out - ref).abs().max() / ref.abs().max().clamp_min(1e-8)))
    for i, p in enumerate(plans):
        events.log(f"identity init cell {i}: {p}")
    events.log(f"identity init: max relative output change vs the reference {max(err, default=0.0):.2e}")
    return {"plans": plans, "max_relative_output_change": max(err, default=0.0), "eps": eps, "batches": batches}


def train_model(model, params, cfg: TrainConfig, train_loader, val_loader, loss_fn, device: torch.device,
                events: EventLogger, out_dir: Path, num_classes: int, amp: bool = False,
                should_stop: Callable[[], bool] = lambda: False, stage: str = "train",
                amp_fallback: bool = True) -> dict:
    """amp_fallback: when mixed precision yields non-finite validation logits (fp16 overflow of large activations),
    validate this epoch again in fp32 and train in fp32 from the next epoch on (logged as an 'amp_fallback' event)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    params = list(params)
    optimizer = build_optimizer(params, cfg.optimizer)
    steps_per_epoch = len(train_loader)
    schedule = LRSchedule(optimizer, cfg.schedule, cfg.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    start_epoch, best, best_epoch, bad = 1, None, 0, 0
    history: list[dict] = []
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if last_path.exists():  # resume
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start_epoch, best, best_epoch, bad, history = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["bad"], ck["history"]
        events.log(f"resumed {stage} at epoch {start_epoch}")
        if any(h.get("amp_fallback") for h in history):
            amp = False  # the stage had already switched to fp32
    train_time = sum(h.get("time_s", 0.0) for h in history)
    owners = {n.rsplit(".", 1)[0] for n, p in model.named_parameters() if p.requires_grad}
    anchor = None
    if cfg.anchor_l2 > 0:  # L2-SP: the anchor is the state at the first start of the stage (kept across resumes)
        apath = out_dir / "anchor.pt"
        if not apath.exists():
            torch.save([p.detach().cpu().clone() for p in params], apath)
        anchor = [a.to(device) for a in torch.load(apath, map_location="cpu", weights_only=False)]
    step = (start_epoch - 1) * steps_per_epoch
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running, count = 0.0, 0
        for x, y in train_loader:
            if should_stop():
                raise StudyCancelled()
            schedule.step(step)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
                outs = model(x)
                loss = loss_fn(outs, y)
            total = loss
            if anchor is not None:
                total = loss + cfg.anchor_l2 * sum((p.float() - a).pow(2).sum() for p, a in zip(params, anchor))
            scaler.scale(total).backward()
            if cfg.grad_clip_norm:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach()) * x.shape[0]
            count += x.shape[0]
            step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - t0
        train_time += epoch_time
        rec = {"epoch": epoch, "train_loss": running / max(count, 1), "time_s": epoch_time,
               "lr": optimizer.param_groups[0]["lr"]}
        if val_loader is not None and (epoch % cfg.val_every == 0 or epoch == cfg.epochs):
            use_amp = amp and device.type == "cuda"
            try:
                rec["val_loss"], rec["val_dice"] = validate(model, val_loader, loss_fn, device, num_classes, amp,
                                                            check_finite=use_amp and amp_fallback)
            except NonFiniteOutputs:
                events.emit("amp_fallback", stage=stage, epoch=epoch,
                            message="non-finite fp16 validation logits: fp32 from now on")
                amp = False
                rec["val_loss"], rec["val_dice"] = validate(model, val_loader, loss_fn, device, num_classes, False)
                rec["amp_fallback"] = True
            schedule.epoch_end(rec["val_loss"])
        history.append(rec)
        score = None
        if cfg.select == "val_loss" and "val_loss" in rec:
            score = -rec["val_loss"]
        elif cfg.select == "val_dice" and "val_dice" in rec:
            score = rec["val_dice"]
        elif cfg.select == "last":
            score = epoch
        improved = score is not None and (best is None or score > best)
        if improved:
            best, best_epoch, bad = score, epoch, 0
            save_checkpoint(best_path, model=model.state_dict(), epoch=epoch, record=rec)
        elif "val_loss" in rec:
            bad += 1
        events.emit("epoch", stage=stage, peak_memory_mb=_peak_mb(device), best_epoch=best_epoch, **rec)
        if cfg.save_every and epoch % cfg.save_every == 0:  # trainable modules only (weights and their buffers)
            state = {k: v for k, v in model.state_dict().items() if k.rsplit(".", 1)[0] in owners}
            save_checkpoint(out_dir / "epochs" / f"epoch_{epoch:03d}.pt", model=state, partial=True, epoch=epoch, record=rec)
        save_checkpoint(last_path, model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, best=best,
                        best_epoch=best_epoch, bad=bad, history=history)
        if cfg.early_stopping_patience and bad >= cfg.early_stopping_patience:
            events.log(f"early stopping at epoch {epoch} (best {best_epoch})")
            break
    if not best_path.exists():
        save_checkpoint(best_path, model=model.state_dict(), epoch=history[-1]["epoch"] if history else 0, record={})
    best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"])
    return {"best_epoch": best_epoch, "epochs_run": len(history), "train_time_s": train_time, "history": history}


def _peak_mb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**20
