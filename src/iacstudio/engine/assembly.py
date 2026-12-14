"""Build backbones and implant cells according to a variant's per-skip assignment."""

from __future__ import annotations

from pathlib import Path

import torch

from iacstudio.config import CellMethod, SkipAssignment, StudyConfig, VariantConfig
from iacstudio.models.base import SkipPoint, SkipUNet
from iacstudio.models.fusion import (
    SKIP_MODULES,
    CellFusion,
    NestedFusion,
    ResPathFusion,
    SearchFusion,
    respath_length,
)
from iacstudio.search_space.arch_params import ArchitectureParameters
from iacstudio.search_space.cells import AdapterOnlyCell, DiscreteCell, SearchCell
from iacstudio.search_space.genotype import Genotype
from iacstudio.search_space.primitives import OpStyle
from iacstudio.search_space.weight_init import init_weights


def build_backbone(cfg: StudyConfig, in_channels: int, num_classes: int, load_weights: bool = True,
                   pretrained_encoder: bool = True) -> SkipUNet:
    b = cfg.backbone
    ndim = cfg.dataset.dimensionality
    if b.kind == "nnunet_port":
        from iacstudio.models.nnunet_port import PlainNnUNet, tf2d_preset, tf3d_preset

        preset = b.preset if b.preset != "auto" else ("tf2d" if ndim == 2 else "tf3d")
        if preset == "tf2d":
            if ndim != 2:
                raise ValueError("preset tf2d requires a 2D study")
            model = tf2d_preset(in_channels, num_classes)
        elif preset == "tf3d":
            if ndim != 3:
                raise ValueError("preset tf3d requires a 3D study")
            model = tf3d_preset(in_channels, num_classes, cfg.dataset.patch_size)
        else:
            if not b.features or not b.strides:
                raise ValueError("custom preset requires backbone.features and backbone.strides")
            model = PlainNnUNet(ndim, in_channels, num_classes, b.features, b.strides, num_ds_heads=b.num_ds_heads)
    elif b.kind == "smp_unet":
        from iacstudio.models.smp_unet import SmpSkipUNet

        model = SmpSkipUNet(b.encoder_name, b.encoder_weights if pretrained_encoder else None, in_channels, num_classes,
                            decoder_channels=b.decoder_channels)
    elif b.kind == "nnunetv2":
        from iacstudio.models.nnunetv2_import import load_nnunetv2

        if not b.nnunet_model_dir:
            raise ValueError("backbone.nnunet_model_dir is required for nnunetv2")
        model = load_nnunetv2(b.nnunet_model_dir, b.nnunet_configuration, b.nnunet_fold, b.nnunet_checkpoint,
                              load_weights=load_weights)
        if model.ndim != ndim:
            raise ValueError(f"nnU-Net model is {model.ndim}D but the study is {ndim}D")
        if model.in_channels != in_channels or model.num_classes != num_classes:
            raise ValueError(
                f"nnU-Net model expects {model.in_channels} channels / {model.num_classes} classes, dataset has "
                f"{in_channels} / {num_classes}"
            )
        return model
    else:  # pragma: no cover
        raise ValueError(b.kind)
    if load_weights and b.weights:
        load_reference_weights(model, b.weights)
    return model


def load_reference_weights(model: SkipUNet, path: str | Path) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_backbone_state_dict(state, strict=True)


def op_style(cfg: StudyConfig) -> OpStyle:
    if cfg.cell.op_style == "auto":
        return OpStyle.default_for(cfg.dataset.dimensionality)
    return OpStyle(cfg.cell.op_style)


def width_ratio(cfg: StudyConfig, assignment: SkipAssignment) -> float:
    if assignment.width_ratio is not None:
        return float(assignment.width_ratio)
    if cfg.cell.width_ratio == "auto":
        return 1.0 / 8.0 if cfg.dataset.dimensionality == 2 else 1.0
    return float(cfg.cell.width_ratio)


def inner_channels(cfg: StudyConfig, assignment: SkipAssignment, skip: SkipPoint) -> int:
    if assignment.inner_channels is not None:
        return int(assignment.inner_channels)
    if assignment.method.is_skip_module and assignment.width_ratio is None:
        return max(1, skip.skip_channels // 2)  # skip modules: half the skip channels (Attention U-Net default)
    c = int(round(skip.skip_channels * width_ratio(cfg, assignment)))
    if cfg.cell.partial_channels > 1:
        c = max(cfg.cell.partial_channels, c - c % cfg.cell.partial_channels)
    return max(1, c)


def search_groups(cfg: StudyConfig, variant: VariantConfig, skips: list[SkipPoint]) -> dict[str, CellMethod]:
    groups: dict[str, CellMethod] = {}
    for sp in skips:
        a = variant.assignment(sp.index)
        if a.method.is_search:
            g = variant.group_of(sp.index)
            if g in groups and groups[g] != a.method:
                raise ValueError(f"Variant {variant.name}: group {g!r} mixes {groups[g].value} and {a.method.value}")
            groups[g] = a.method
    return groups


def install_search_cells(model: SkipUNet, cfg: StudyConfig, variant: VariantConfig) -> tuple[dict[str, ArchitectureParameters], dict[str, CellMethod]]:
    """Search stage: searched skips get search cells; all other skips keep the original concatenation."""
    skips = model.skip_points()
    groups = search_groups(cfg, variant, skips)
    archs = {
        g: ArchitectureParameters(cfg.cell.num_nodes, cfg.cell.primitives, cfg.cell.alpha_normalization,
                                  num_concat=cfg.cell.num_concat, beta_normalization=cfg.cell.beta_normalization)
        for g in groups
    }
    style = op_style(cfg)
    for sp in skips:
        a = variant.assignment(sp.index)
        if not a.method.is_search:
            continue
        g = variant.group_of(sp.index)
        cell = SearchCell(model.ndim, sp.decoder_channels, sp.skip_channels, inner_channels(cfg, a, sp), sp.out_channels,
                          cfg.cell.num_nodes, cfg.cell.num_concat, cfg.cell.primitives, style, cfg.cell.partial_channels,
                          cfg.cell.output_adapter, cfg.cell.input_adapter)
        model.set_fusion(sp.index, SearchFusion(init_weights(cell, cfg.cell.weight_init), archs[g], g,
                                                 residual=cfg.cell.fusion == "residual"))
    return archs, groups


def install_final_cells(model: SkipUNet, cfg: StudyConfig, variant: VariantConfig, genotypes: dict[int, Genotype | None]) -> None:
    """Training stage: every skip gets its final fusion (concat / adapter / discrete cell)."""
    style = op_style(cfg)
    for sp in model.skip_points():
        a = variant.assignment(sp.index)
        if a.method == CellMethod.NONE:
            continue
        width = inner_channels(cfg, a, sp)
        if a.method.is_skip_module:
            cls = SKIP_MODULES[a.method.value]
            args = (model.ndim, sp.decoder_channels, sp.skip_channels, width)
            if cls is NestedFusion:
                module = cls(*args, sp.deeper_channels)
            elif cls is ResPathFusion:
                module = cls(*args, respath_length(sp.index))
            else:
                module = cls(*args)
            model.set_fusion(sp.index, module)
            continue
        if a.method == CellMethod.ADAPTER:
            cell = AdapterOnlyCell(model.ndim, sp.decoder_channels, sp.skip_channels, width, sp.out_channels, style,
                                  cfg.cell.output_adapter, cfg.cell.input_adapter)
        else:
            g = genotypes.get(sp.index)
            if g is None:
                raise ValueError(f"Variant {variant.name}: no genotype resolved for skip {sp.index}")
            cell = DiscreteCell(model.ndim, sp.decoder_channels, sp.skip_channels, width, sp.out_channels, g, style,
                                cfg.cell.output_adapter, cfg.cell.input_adapter)
        model.set_fusion(sp.index, CellFusion(init_weights(cell, cfg.cell.weight_init),
                                               residual=cfg.cell.fusion == "residual"))


def fusion_parameters(model: SkipUNet):
    return [p for p in model.fusions.parameters() if p.requires_grad]
