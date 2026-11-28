import json

import pytest
import torch

from iacstudio.models.nnunet_port import tf2d_preset, tf3d_preset


def test_tf2d_port_matches_reference_layout():
    m = tf2d_preset(2, 4)
    skips = m.skip_points()
    assert [s.skip_channels for s in skips] == [512, 256, 128, 64, 32]
    assert [s.out_channels for s in skips] == [1024, 512, 256, 128, 64]
    outs = m(torch.randn(1, 2, 128, 128))
    assert len(outs) == 4 and outs[0].shape == (1, 4, 128, 128) and outs[-1].shape == (1, 4, 16, 16)
    assert m.deep_supervision_mode == "upsample"


def test_tf3d_port_stage_rule():
    m = tf3d_preset(1, 3, [32, 64, 64])  # bit_length(32) = 6 stages
    assert len(m.features) == 6 and m.features[-1] == 320
    outs = m(torch.randn(1, 1, 32, 64, 64))
    assert outs[0].shape == (1, 3, 32, 64, 64)


def test_smp_unet_skip_points_and_forward():
    pytest.importorskip("segmentation_models_pytorch")
    from iacstudio.models.smp_unet import SmpSkipUNet

    m = SmpSkipUNet("resnet18", None, in_channels=1, num_classes=3)
    skips = m.skip_points()
    assert len(skips) == 4 and skips[0].skip_channels == 256
    ref = m.model(torch.zeros(1, 1, 64, 64))
    m.eval()
    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(m(x)[0], m.model(x))
    assert ref.shape == (1, 3, 64, 64)


def test_nnunetv2_import_reproduces_original_network(tmp_path):
    pytest.importorskip("dynamic_network_architectures")
    from dynamic_network_architectures.architectures.unet import PlainConvUNet

    from iacstudio.models.nnunetv2_import import load_nnunetv2

    arch_kwargs = {
        "n_stages": 4, "features_per_stage": [8, 16, 32, 64], "conv_op": "torch.nn.modules.conv.Conv2d",
        "kernel_sizes": [[3, 3]] * 4, "strides": [[1, 1], [2, 2], [2, 2], [2, 2]], "n_conv_per_stage": [2, 2, 2, 2],
        "n_conv_per_stage_decoder": [2, 2, 2], "conv_bias": True,
        "norm_op": "torch.nn.modules.instancenorm.InstanceNorm2d", "norm_op_kwargs": {"eps": 1e-5, "affine": True},
        "dropout_op": None, "dropout_op_kwargs": None, "nonlin": "torch.nn.LeakyReLU", "nonlin_kwargs": {"inplace": True},
    }
    plans = {"configurations": {"2d": {"patch_size": [64, 64], "spacing": [1.0, 1.0], "architecture": {
        "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
        "arch_kwargs": arch_kwargs, "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"]}}}}
    dataset = {"channel_names": {"0": "MRI"}, "labels": {"background": 0, "a": 1, "b": 2}, "file_ending": ".nii.gz"}
    model_dir = tmp_path / "nnUNetTrainer__nnUNetPlans__2d"
    (model_dir / "fold_0").mkdir(parents=True)
    (model_dir / "plans.json").write_text(json.dumps(plans))
    (model_dir / "dataset.json").write_text(json.dumps(dataset))
    kw = dict(arch_kwargs)
    kw.update(conv_op=torch.nn.Conv2d, norm_op=torch.nn.InstanceNorm2d, nonlin=torch.nn.LeakyReLU)
    original = PlainConvUNet(input_channels=1, num_classes=3, deep_supervision=True, **kw)
    torch.save({"network_weights": original.state_dict()}, model_dir / "fold_0" / "checkpoint_final.pth")

    wrapped = load_nnunetv2(model_dir)
    assert [s.skip_channels for s in wrapped.skip_points()] == [32, 16, 8]
    original.eval()
    wrapped.eval()
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        ref = original(x)
        out = wrapped(x)
    assert len(out) == len(ref)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("ndim,patch", [(2, [64, 64]), (3, [16, 32, 32])])
@pytest.mark.parametrize("method", ["attention_gate", "residual_attention", "nested", "respath"])
def test_skip_modules_keep_decoder_input_width(ndim, patch, method):
    import torch

    from iacstudio.config import DatasetConfig, SkipAssignment, StudyConfig, VariantConfig
    from iacstudio.engine.assembly import build_backbone, inner_channels, install_final_cells

    cfg = StudyConfig(dataset=DatasetConfig(dimensionality=ndim, patch_size=patch),
                      variants=[VariantConfig(name="v", default=SkipAssignment(method=method))])
    model = build_backbone(cfg, 1, 3, load_weights=False)
    ref = [o.shape for o in model(torch.randn(1, 1, *patch))]
    install_final_cells(model, cfg, cfg.variants[0], {})
    for sp in model.skip_points():
        assert inner_channels(cfg, cfg.variants[0].default, sp) == sp.skip_channels // 2 and sp.deeper_channels > 0
    model.freeze_backbone()
    out = model(torch.randn(1, 1, *patch))
    assert [o.shape for o in out] == ref
    trainable = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"fusions"}


def test_respath_lengths_follow_multiresunet():
    import torch

    from iacstudio.config import DatasetConfig, SkipAssignment, StudyConfig, VariantConfig
    from iacstudio.engine.assembly import build_backbone, install_final_cells

    cfg = StudyConfig(dataset=DatasetConfig(dimensionality=2, patch_size=[64, 64]),
                      variants=[VariantConfig(name="v", default=SkipAssignment(method="respath"))])
    model = build_backbone(cfg, 1, 3, load_weights=False)
    install_final_cells(model, cfg, cfg.variants[0], {})
    lengths = [model.fusions[sp.index].length for sp in model.skip_points()]
    assert lengths[:4] == [1, 2, 3, 4] and all(x == 4 for x in lengths[4:])


def test_drop_skip_removes_the_skip_and_has_no_parameters(tmp_path):
    import json
    from importlib import resources

    import torch

    from iacstudio.config import DatasetConfig, SkipAssignment, SkipOverride, StudyConfig, VariantConfig
    from iacstudio.engine.assembly import build_backbone, install_final_cells
    from iacstudio.engine.study import run_study

    cfg = StudyConfig(dataset=DatasetConfig(dimensionality=2, patch_size=[64, 64]),
                      variants=[VariantConfig(name="v", default=SkipAssignment(method="none"),
                                              skips=[SkipOverride(index=0, method="drop")])])
    model = build_backbone(cfg, 1, 3, load_weights=False)
    ref = [o.shape for o in model(torch.randn(1, 1, 64, 64))]
    install_final_cells(model, cfg, cfg.variants[0], {})
    assert sum(p.numel() for p in model.fusions.parameters()) == 0
    out = model(torch.randn(1, 1, 64, 64))
    assert [o.shape for o in out] == ref
    dec, skip = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
    assert torch.equal(model.fusions[0](dec, skip)[:, 4:], torch.zeros_like(skip))
    # end to end: a frozen backbone with only dropped skips is evaluated without a training stage
    cfg = StudyConfig.load(resources.files("iacstudio") / "presets" / "synthetic_quickstart.yaml")
    cfg.runtime.device = "cpu"
    cfg.dataset.synthetic_cases = 6
    cfg.reference.epochs = 1
    cfg.evaluation.hd95 = False
    cfg.variants = [VariantConfig(name="drop0", default=SkipAssignment(method="none"),
                                  skips=[SkipOverride(index=0, method="drop")])]
    run_study(cfg, tmp_path, echo=False)
    res = json.loads((tmp_path / "seed_1" / "drop0" / "result.json").read_text())
    assert "train" not in res and res["cell_parameters"] == 0
