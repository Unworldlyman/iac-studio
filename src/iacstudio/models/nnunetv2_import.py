"""Import trained nnU-Net v2 models (``plans.json`` + ``checkpoint_*.pth``) as :class:`SkipUNet`.

Supported: networks built from ``dynamic_network_architectures`` whose decoder is a ``UNetDecoder``
(``PlainConvUNet``, ``ResidualEncoderUNet``), 2D and 3D configurations, label-based (softmax) training.
Region-based models (sigmoid outputs, e.g. some BraTS setups) are detected and rejected with an error.

The expected layout is the nnU-Net results folder of one trainer/plans/configuration combination::

    <results>/DatasetXXX_Name/nnUNetTrainer__nnUNetPlans__2d/
        plans.json, dataset.json, fold_0/checkpoint_final.pth
"""

from __future__ import annotations

import importlib
import json
import pydoc
from pathlib import Path

import torch
from torch import nn

from iacstudio.models.base import SkipPoint, SkipUNet, fuse
from iacstudio.models.fusion import match_spatial


def _resolve_configuration(plans: dict, configuration: str) -> dict:
    configs = plans["configurations"]
    if configuration not in configs:
        raise KeyError(f"Configuration {configuration!r} not in plans ({', '.join(configs)})")
    cfg = dict(configs[configuration])
    seen = {configuration}
    while "inherits_from" in cfg:
        parent = cfg.pop("inherits_from")
        if parent in seen:
            raise ValueError("Cyclic configuration inheritance in plans.json")
        seen.add(parent)
        merged = dict(configs[parent])
        merged.update(cfg)
        cfg = merged
    return cfg


def _locate(name: str):
    obj = pydoc.locate(name)
    if obj is None:
        module, _, attr = name.rpartition(".")
        obj = getattr(importlib.import_module(module), attr)
    return obj


def _architecture_from_plans(cfg: dict, plans: dict, input_channels: int, num_classes: int) -> nn.Module:
    if "architecture" in cfg:  # nnU-Net >= 2.4 plans
        arch = cfg["architecture"]
        cls = _locate(arch["network_class_name"])
        kwargs = dict(arch["arch_kwargs"])
        for key in arch.get("_kw_requires_import", []):
            if kwargs.get(key) is not None:
                kwargs[key] = _locate(kwargs[key])
        return cls(input_channels=input_channels, num_classes=num_classes, deep_supervision=True, **kwargs)

    # Legacy plans (nnU-Net v2 < 2.4)
    from dynamic_network_architectures.architectures.unet import PlainConvUNet, ResidualEncoderUNet

    ndim = len(cfg["patch_size"])
    conv_op = nn.Conv2d if ndim == 2 else nn.Conv3d
    norm_op = nn.InstanceNorm2d if ndim == 2 else nn.InstanceNorm3d
    n_stages = len(cfg["conv_kernel_sizes"])
    features = [min(cfg["UNet_base_num_features"] * 2**i, cfg["unet_max_num_features"]) for i in range(n_stages)]
    cls_name = cfg.get("UNet_class_name", "PlainConvUNet")
    common = dict(
        input_channels=input_channels, n_stages=n_stages, features_per_stage=features, conv_op=conv_op,
        kernel_sizes=cfg["conv_kernel_sizes"], strides=cfg["pool_op_kernel_sizes"], num_classes=num_classes,
        n_conv_per_stage_decoder=cfg["n_conv_per_stage_decoder"], conv_bias=True, norm_op=norm_op,
        norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
        deep_supervision=True,
    )
    if cls_name == "ResidualEncoderUNet":
        return ResidualEncoderUNet(n_blocks_per_stage=cfg["n_conv_per_stage_encoder"], **common)
    return PlainConvUNet(n_conv_per_stage=cfg["n_conv_per_stage_encoder"], **common)


class NnUNetV2SkipUNet(SkipUNet):
    deep_supervision_mode = "downsample"

    def __init__(self, network: nn.Module, in_channels: int, num_classes: int, ndim: int, strides, info: dict):
        super().__init__(in_channels, num_classes)
        if not hasattr(network, "encoder") or not hasattr(network, "decoder"):
            raise TypeError("Unsupported nnU-Net network: expected .encoder and .decoder attributes")
        dec = network.decoder
        for attr in ("transpconvs", "stages", "seg_layers"):
            if not hasattr(dec, attr):
                raise TypeError(f"Unsupported nnU-Net decoder (missing {attr}); only UNetDecoder is supported")
        self.net = network
        self.ndim = ndim
        self.strides = [tuple(s) if isinstance(s, (list, tuple)) else (s,) * ndim for s in strides]
        self.info = info
        self._features = list(network.encoder.output_channels)
        self._init_fusions()

    def _stage_downsampling(self, stage: int) -> tuple[int, ...]:
        out = [1] * self.ndim
        for s in self.strides[: stage + 1]:
            out = [a * b for a, b in zip(out, s)]
        return tuple(out)

    def skip_points(self) -> list[SkipPoint]:
        n = len(self._features)
        pts = []
        for s in range(n - 1):
            enc_stage = n - 2 - s
            dec_ch = self.net.decoder.transpconvs[s].out_channels
            skip_ch = self._features[enc_stage]
            pts.append(SkipPoint(s, f"decoder_{s}/encoder_{enc_stage}", dec_ch, skip_ch, dec_ch + skip_ch,
                                 self._stage_downsampling(enc_stage), self._features[enc_stage + 1]))
        return pts

    @property
    def input_divisor(self) -> tuple[int, ...]:
        return self._stage_downsampling(len(self._features) - 1)

    def deep_supervision_scales(self) -> list[tuple[int, ...]]:
        n = len(self._features)
        return [self._stage_downsampling(n - 2 - s) for s in range(n - 1)][::-1]

    def describe(self) -> dict:
        return {"type": "nnunetv2", "ndim": self.ndim, "features": self._features, **self.info}

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = self.net.encoder(x)
        dec = self.net.decoder
        lres = skips[-1]
        outs = []
        for s in range(len(dec.stages)):
            skip = skips[-(s + 2)]
            up = match_spatial(dec.transpconvs[s](lres), skip)
            lres = dec.stages[s](fuse(self.fusions[s], up, skip, skips[-(s + 1)]))
            outs.append(dec.seg_layers[s](lres))
        return outs[::-1]


def load_nnunetv2(model_dir: str | Path, configuration: str | None = None, fold: str | int = 0,
                  checkpoint: str = "checkpoint_final.pth", load_weights: bool = True,
                  device: str | torch.device = "cpu") -> NnUNetV2SkipUNet:
    model_dir = Path(model_dir)
    plans = json.loads((model_dir / "plans.json").read_text())
    dataset_json = json.loads((model_dir / "dataset.json").read_text())
    if configuration is None:
        # folder name: <trainer>__<plans>__<configuration>
        configuration = model_dir.name.split("__")[-1]
    cfg = _resolve_configuration(plans, configuration)
    labels = dataset_json["labels"]
    if any(isinstance(v, (list, tuple)) for v in labels.values()):
        raise NotImplementedError("Region-based nnU-Net models (sigmoid outputs) are not supported yet.")
    channels = dataset_json.get("channel_names", dataset_json.get("modality"))
    in_channels, num_classes = len(channels), len(labels)
    network = _architecture_from_plans(cfg, plans, in_channels, num_classes)
    strides = cfg.get("architecture", {}).get("arch_kwargs", {}).get("strides", cfg.get("pool_op_kernel_sizes"))
    ndim = len(cfg["patch_size"])
    info = {"configuration": configuration, "patch_size": cfg["patch_size"], "spacing": cfg.get("spacing"),
            "normalization_schemes": cfg.get("normalization_schemes"), "fold": str(fold), "model_dir": str(model_dir)}
    if load_weights:
        ckpt_path = model_dir / f"fold_{fold}" / checkpoint
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("network_weights", ckpt)
        state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        network.load_state_dict(state)
    return NnUNetV2SkipUNet(network, in_channels, num_classes, ndim, strides, info)
