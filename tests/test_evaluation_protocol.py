import json
import math

import numpy as np
import torch

from iacstudio.config import StudyConfig
from iacstudio.engine.evaluate import _predict_2d, case_row, paired_patient_deltas, write_eval_outputs
from iacstudio.engine.metrics import case_metrics, volume_diagonal_mm


def test_hd95_penalty_for_a_missed_class():
    gt = np.zeros((4, 20, 20), np.uint8)
    gt[1:3, 5:10, 5:10] = 1
    gt[1:3, 12:16, 12:16] = 2
    pred = gt.copy()
    pred[pred == 2] = 0  # class 2 missed
    m = case_metrics(pred, gt, 3, (2.0, 1.0, 1.0))
    assert m["per_class"][2]["dice"] == 0.0
    assert m["per_class"][2]["hd95"] == volume_diagonal_mm(gt.shape, (2.0, 1.0, 1.0))
    assert m["hd95_one_empty"] == 1
    m = case_metrics(pred, gt, 3, (2.0, 1.0, 1.0), hd95_empty="nan")
    assert math.isnan(m["per_class"][2]["hd95"]) and m["hd95"] == 0.0


def test_summary_is_patient_level_with_phases(tmp_path):
    rows = [{"case_id": "p1_ED", "group": "p1", "dice": 0.9, "dice_1": 0.9},
            {"case_id": "p1_ES", "group": "p1", "dice": 0.5, "dice_1": 0.5},
            {"case_id": "p2_ED", "group": "p2", "dice": 0.8, "dice_1": 0.8}]
    s = write_eval_outputs(rows, tmp_path, "x", False, None)
    assert s["num_patients"] == 2 and abs(s["dice"]["mean"] - (0.7 + 0.8) / 2) < 1e-9
    assert abs(s["case_level_dice"]["mean"] - 2.2 / 3) < 1e-9
    assert abs(s["by_phase"]["ED"]["dice"] - 0.85) < 1e-9 and s["by_phase"]["ES"]["dice"] == 0.5
    assert json.loads((tmp_path / "summary.json").read_text())["unit"] == "patient"


def test_paired_deltas_report_wilcoxon(tmp_path):
    rng = np.random.default_rng(0)
    a, b = [], []
    for i in range(12):
        v = float(rng.random())
        a.append(case_row(f"p{i}_ED", f"p{i}", {"dice": v, "per_class": {}}))
        b.append(case_row(f"p{i}_ED", f"p{i}", {"dice": v + 0.05, "per_class": {}}))
    write_eval_outputs(a, tmp_path / "a", "a", False, None)
    write_eval_outputs(b, tmp_path / "b", "b", False, None)
    d = paired_patient_deltas(tmp_path / "a" / "per_case.csv", tmp_path / "b" / "per_case.csv")
    assert abs(d["mean_delta"] - 0.05) < 1e-9 and d["wilcoxon_p"] < 0.01


class _Tiny(torch.nn.Module):
    num_classes = 2
    input_divisor = [1, 1]

    def forward(self, x):
        assert tuple(x.shape[2:]) == (32, 32)  # always the training patch
        return [torch.cat([-x, x], 1)]


def test_2d_sliding_window_uses_training_patch():
    cfg = StudyConfig()
    cfg.dataset.dimensionality = 2
    cfg.dataset.patch_size = [32, 32]
    vol = torch.randn(1, 3, 50, 70)
    probs = _predict_2d(_Tiny(), vol, cfg, torch.device("cpu"), False)
    assert probs.shape == (2, 3, 50, 70)
    expected = torch.sigmoid(2 * vol[0])  # softmax of (-x, x), identical in every window
    assert torch.allclose(probs[1], expected, atol=1e-5)


def test_gpu_memory_limit_accepts_device_without_index(monkeypatch):
    from iacstudio.engine import common

    calls = []
    monkeypatch.setattr(common.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(common.torch.cuda, "get_device_properties", lambda i: type("P", (), {"total_memory": 8 * 2**30}))
    monkeypatch.setattr(common.torch.cuda, "set_per_process_memory_fraction", lambda f, i: calls.append((f, i)))
    common.limit_gpu_memory(torch.device("cuda"), 2048)
    assert calls == [(0.25, 0)]
    common.limit_gpu_memory(torch.device("cpu"), 2048)
    assert len(calls) == 1


def test_residual_fusion_starts_as_the_reference_concatenation():
    from iacstudio.models.fusion import CellFusion
    from iacstudio.search_space.cells import AdapterOnlyCell

    cell = AdapterOnlyCell(2, 8, 4, 4, 12)
    f = CellFusion(cell, residual=True)
    dec, skip = torch.randn(2, 8, 16, 16), torch.randn(2, 4, 16, 16)
    out = f(dec, skip)
    assert torch.equal(out, torch.cat([dec, skip], 1))
    out.sum().backward()
    assert f.gate.grad is not None and f.gate.grad.abs().sum() > 0  # the gate learns from the first step
    assert CellFusion(cell)(dec, skip).shape == out.shape


def test_gt_present_classes_ignore_a_class_absent_from_the_label():
    gt = np.zeros((4, 20, 20), np.uint8)
    gt[1:3, 5:10, 5:10] = 1
    pred = gt.copy()
    pred[1:3, 12:16, 12:16] = 2  # class 2 predicted, absent from the ground truth
    m = case_metrics(pred, gt, 3, (2.0, 1.0, 1.0))
    assert m["per_class"][2]["dice"] == 0.0 and m["dice"] == 0.5
    m = case_metrics(pred, gt, 3, (2.0, 1.0, 1.0), classes="gt_present")
    assert math.isnan(m["per_class"][2]["dice"]) and math.isnan(m["per_class"][2]["hd95"])
    assert m["dice"] == 1.0 and m["hd95"] == 0.0


def test_nnunet_preprocessed_group_regex(tmp_path):
    """ACDC in nnU-Net format has two cases (frames) per patient; group_regex keeps them in one split part."""
    import json

    from iacstudio.data import readers
    (tmp_path / "dataset.json").write_text(json.dumps({"channel_names": {"0": "MRI"}, "labels": {"background": 0, "LV": 1}}))
    folder = tmp_path / "nnUNetPlans_2d"
    folder.mkdir()
    for c in ("patient001_frame01", "patient001_frame12", "patient002_frame01"):
        (folder / f"{c}.b2nd").touch()
        (folder / f"{c}_seg.b2nd").touch()
    recs, _ = readers.read_nnunet_preprocessed(tmp_path, group_regex=r"^patient\d+")
    assert [r.group for r in recs] == ["patient001", "patient001", "patient002"]
    recs, _ = readers.read_nnunet_preprocessed(tmp_path)
    assert len({r.group for r in recs}) == 3
