import json
import math
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from iacstudio.config import DatasetConfig, SkipAssignment, StudyConfig, VariantConfig
from iacstudio.cost import estimate
from iacstudio.engine.metrics import case_metrics, dice, hd95


def test_presets_validate():
    presets = resources.files("iacstudio") / "presets"
    names = [p.name for p in presets.iterdir() if p.name.endswith(".yaml")]
    assert "synthetic_quickstart.yaml" in names
    for name in names:
        cfg = StudyConfig.load(presets / name)
        again = StudyConfig.model_validate(json.loads(json.dumps(cfg.model_dump(mode="json"))))
        assert again == cfg


def test_patch_dimension_validation():
    with pytest.raises(ValueError):
        StudyConfig(dataset=DatasetConfig(dimensionality=3, patch_size=[64, 64]))


def test_metrics():
    a = np.zeros((4, 10, 10), dtype=np.uint8)
    a[1:3, 2:6, 2:6] = 1
    assert dice(a, a) == 1.0
    assert hd95(a == 1, a == 1, (1, 1, 1)) == 0.0
    b = np.roll(a, 2, axis=2)
    assert 0 < dice(a, b) < 1 and hd95(a == 1, b == 1, (1, 1, 1)) == pytest.approx(2.0)
    m = case_metrics(a, a, 3, (1, 1, 1))
    assert m["dice"] == 1.0 and math.isnan(m["per_class"][2]["dice"])


@pytest.mark.parametrize("dim,patch", [(2, [64, 64]), (3, [16, 32, 32])])
def test_estimates_are_consistent(dim, patch):
    cfg = StudyConfig(dataset=DatasetConfig(dimensionality=dim, patch_size=patch),
                      variants=[VariantConfig(name="v", default=SkipAssignment(method="iac_lth"))])
    ref = estimate(cfg, "v", "reference", 1, 3)
    search = estimate(cfg, "v", "search", 1, 3)
    train = estimate(cfg, "v", "train", 1, 3)
    assert ref.params_trainable > 0 and search.params_trainable > 0
    if dim == 2:  # with the reference 2D width (1/8) the search cells are much smaller than the backbone
        assert ref.params_trainable > search.params_trainable
    assert search.activation_bytes > 0 and train.peak_bytes > 0
    # frozen backbone: only cell weights and the single shared alpha/beta group are trainable
    assert search.params_trainable == sum(s["params"] for s in search.per_skip) + (14 * 7 + 14)


def test_synthetic_study_end_to_end_and_resume(tmp_path):
    cfg = StudyConfig.load(resources.files("iacstudio") / "presets" / "synthetic_quickstart.yaml")
    cfg.runtime.device = "cpu"
    cfg.dataset.synthetic_cases = 8
    cfg.search.iac_epochs = 2
    cfg.search.lth_max_epochs = 5
    cfg.reference.epochs = 1
    cfg.train.epochs = 1
    cfg.evaluation.hd95 = False
    cfg.variant("iac-lth").enabled = True  # experimental method: disabled in the preset, still runnable
    from iacstudio.experimental import experimental_usage

    assert experimental_usage(cfg) and "arXiv:2604.14849" in experimental_usage(cfg)[0]
    from iacstudio.engine.study import run_study

    summary = run_study(cfg, tmp_path, echo=False)
    variants = {r["variant"] for r in summary["rows"]}
    assert {"reference", "iac", "iac-lth", "random-budget", "mixed"} <= variants
    lth = json.loads((tmp_path / "seed_1" / "iac-lth" / "result.json").read_text())
    assert lth["search"]["iac_lth"]["stop_epoch"] <= 5
    mixed = json.loads((tmp_path / "seed_1" / "mixed" / "result.json").read_text())
    assert set(mixed["genotypes"]) == {"0", "1", "2"}  # 4-stage backbone -> 3 skip connections
    assert mixed["genotypes"]["2"] is None  # adapter-only cell
    # resume: everything is complete, nothing is recomputed
    mtime = (tmp_path / "seed_1" / "iac" / "result.json").stat().st_mtime
    run_study(cfg, tmp_path, echo=False)
    assert (tmp_path / "seed_1" / "iac" / "result.json").stat().st_mtime == mtime


def test_search_halves_are_patient_disjoint_and_skip_validation(tmp_path):
    from iacstudio.data.preprocess import prepare_dataset
    from iacstudio.engine.common import SEARCH_SPLITS, search_halves, search_splits

    cfg = StudyConfig(dataset=DatasetConfig(kind="synthetic", synthetic_cases=10, synthetic_shape=[4, 32, 32],
                                            patch_size=[32, 32]))
    assert cfg.split.search_data == "train_halves" and search_splits(cfg) == SEARCH_SPLITS
    index = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "cache")
    weights, arch = search_halves(index, cfg.split.seed)
    wg, ag = {c.group for c in weights}, {c.group for c in arch}
    train = {c.group for c in index.split("train", search_only=True)}
    assert wg and ag and not (wg & ag) and wg | ag == train
    assert not (wg | ag) & {c.group for c in index.split("val") + index.split("test")}
    assert search_halves(index, cfg.split.seed) == (weights, arch)  # deterministic
    cfg.split.search_data = "train_val"
    assert search_splits(cfg) == ("train", "val")


def test_tf_reference_split_matches_saved_tf_test_list():
    """ACDC folder with patients 001-150 (all three classes in every patient): the test patients of a saved TF
    evaluation (upstream generator, SEED 1, 20 % / 20 %)."""
    from iacstudio.config import SplitConfig
    from iacstudio.data.preprocess import make_split

    groups = [f"patient{i:03d}" for i in range(1, 151)]
    presence = {g: np.ones(3, dtype=np.int64) for g in groups}
    assign = make_split(groups, SplitConfig(source="tf_reference", seed=1), presence=presence)
    saved = {f"patient{i:03d}" for i in (2, 8, 9, 14, 16, 19, 25, 29, 34, 38, 45, 61, 67, 77, 78, 79, 84, 87, 94, 97,
                                         104, 106, 108, 115, 119, 123, 124, 135, 136, 137)}
    assert {g for g, s in assign.items() if s == "test"} == saved
    assert sum(s == "val" for s in assign.values()) == 30 and sum(s == "train" for s in assign.values()) == 90


def test_crop_window_matches_tf_get_crop_params():
    from iacstudio.data.preprocess import _crop_start

    def tf_params(lbl, crop=128):  # TFRecordsGenerator.get_crop_params (485bd8e), one slice
        coords = np.column_stack(np.where(lbl > 0))
        (x_min, y_min), (x_max, y_max) = coords.min(axis=0), coords.max(axis=0)
        xs, ys = max((x_min + x_max) // 2 - crop // 2, 0), max((y_min + y_max) // 2 - crop // 2, 0)
        xe, ye = xs + crop, ys + crop
        if xe > lbl.shape[0]:
            xe = lbl.shape[0]; xs = xe - 128  # noqa: E702
        if ye > lbl.shape[1]:
            ye = lbl.shape[1]; ys = ye - 128  # noqa: E702
        return int(xs), int(ys)

    rng = np.random.default_rng(0)
    for _ in range(50):
        lbl = np.zeros((rng.integers(130, 300), rng.integers(130, 300)), np.uint8)
        y, x = rng.integers(0, lbl.shape[0]), rng.integers(0, lbl.shape[1])
        lbl[y:y + rng.integers(1, 40), x:x + rng.integers(1, 40)] = 1
        ys, xs = np.nonzero(lbl)
        assert (_crop_start(ys, lbl.shape[0], 128), _crop_start(xs, lbl.shape[1], 128)) == tf_params(lbl)


@pytest.mark.parametrize("mode", ["used", "foreground_crops"])
def test_compact_slice_caches(tmp_path, mode):
    from iacstudio.data.preprocess import prepare_dataset

    cfg = StudyConfig(dataset=DatasetConfig(kind="synthetic", synthetic_cases=6, synthetic_shape=[8, 40, 40],
                                            patch_size=[32, 32], cache_slices=mode))
    full = prepare_dataset(cfg.dataset.model_copy(update={"cache_slices": "all"}), cfg.split, tmp_path / "a")
    small = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "b")
    for f, s in zip(full.cases, small.cases):
        img, lbl = s.load()
        fimg, flbl = f.load()
        assert img.dtype == np.float16 and s.slices and len(s.slices) == img.shape[1] == lbl.shape[0]
        fg = [z for z in range(flbl.shape[0]) if flbl[z].any()]
        if mode == "used":
            assert set(fg) <= set(s.slices) and img.shape[2:] == fimg.shape[2:]
            assert np.allclose(img[:, 0], fimg[:, s.slices[0]], atol=1e-2)
        else:
            assert s.slices == fg and img.shape[2:] == (32, 32) and all(lbl[i].any() for i in range(lbl.shape[0]))
    with pytest.raises(ValueError):
        DatasetConfig(dimensionality=3, patch_size=[8, 16, 16], cache_slices=mode)


def test_save_every_keeps_only_trainable_modules(tmp_path):
    import torch

    from iacstudio.config import TrainConfig
    from iacstudio.engine.events import EventLogger
    from iacstudio.engine.train import train_model

    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1), torch.nn.BatchNorm2d(2), torch.nn.Conv2d(2, 2, 1),
                                torch.nn.BatchNorm2d(2))
    for p in list(model[0].parameters()) + list(model[1].parameters()):
        p.requires_grad_(False)
    loader = [(torch.randn(2, 1, 4, 4), torch.zeros(2, 4, 4, dtype=torch.long))]
    cfg = TrainConfig(epochs=4, batch_size=2, select="last", save_every=2)
    train_model(model, [p for p in model.parameters() if p.requires_grad], cfg, loader, None,
                lambda outs, y: torch.nn.functional.cross_entropy(outs, y), torch.device("cpu"),
                EventLogger(None, echo=False), tmp_path, num_classes=2)
    saved = sorted(p.name for p in (tmp_path / "epochs").iterdir())
    assert saved == ["epoch_002.pt", "epoch_004.pt"]
    ck = torch.load(tmp_path / "epochs" / "epoch_004.pt", weights_only=False)
    assert ck["partial"] and ck["epoch"] == 4
    assert set(ck["model"]) == {k for k in model.state_dict() if k.split(".")[0] in ("2", "3")}


def test_cell_match_reduces_reconstruction_error():
    import torch
    from torch import nn

    from iacstudio.engine.events import EventLogger
    from iacstudio.engine.train import match_cells
    from iacstudio.models.fusion import CellFusion
    from iacstudio.search_space.cells import DiscreteCell
    from iacstudio.search_space.genotype import Genotype
    from iacstudio.search_space.primitives import OpStyle

    torch.manual_seed(0)
    edges = ", ".join(f"('skip_connect', {n}, {s})" for n in range(4) for s in (0, 1))
    geno = Genotype.parse(f"Genotype(normal=[{edges}], normal_concat=range(2, 6))")
    fusion = CellFusion(DiscreteCell(2, 4, 4, 8, 8, geno, OpStyle.TF2D))  # width 2: inner = dec + skip channels

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Conv2d(1, 4, 3, padding=1).requires_grad_(False)
            self.fusion = fusion

        def forward(self, x):
            f = torch.relu(self.enc(x))
            return self.fusion(f, f.flip(1))

    x = torch.randn(64, 1, 8, 8)
    loader = [(x[i:i + 16], None) for i in range(0, 64, 16)]
    hist = match_cells(Toy(), [fusion], loader, 30, 1e-2, torch.device("cpu"), EventLogger(None, echo=False))
    assert hist[-1] < 0.5 * hist[0]
    assert fusion.match_losses is None  # hook removed after matching
    assert all(p.grad is None for p in Toy().enc.parameters())


def test_identity_cell_init_starts_from_the_reference(tmp_path):
    cfg = StudyConfig.load(resources.files("iacstudio") / "presets" / "synthetic_quickstart.yaml")
    cfg.runtime.device = "cpu"
    cfg.dataset.synthetic_cases = 8
    cfg.reference.epochs = 1
    cfg.train.epochs = 1
    cfg.train.cell_init = "identity"
    cfg.cell.input_adapter = cfg.cell.output_adapter = "linear"
    cfg.cell.width_ratio = 1.0
    cfg.evaluation.hd95 = False
    geno = ("Genotype(normal=[('dil_conv_3x3', 0, 0), ('sep_conv_5x5', 0, 1), ('sep_conv_5x5', 1, 1), "
            "('sep_conv_3x3', 1, 2), ('dil_conv_3x3', 2, 0), ('sep_conv_3x3', 2, 3), ('sep_conv_5x5', 3, 0), "
            "('dil_conv_3x3', 3, 4)], normal_concat=range(2, 6))")
    cfg.variants = [VariantConfig(name="ident", default=SkipAssignment(method="fixed", genotype=geno)),
                    VariantConfig(name="ident-adapter", default=SkipAssignment(method="adapter"))]
    from iacstudio.engine.study import run_study

    run_study(cfg, tmp_path, echo=False)
    for name in ("ident", "ident-adapter"):
        res = json.loads((tmp_path / "seed_1" / name / "result.json").read_text())
        assert res["identity_init"]["max_relative_output_change"] < 1e-3
    plans = json.loads((tmp_path / "seed_1" / "ident" / "result.json").read_text())["identity_init"]["plans"]
    assert {p["layout"] for p in plans} == {"shared"}


def test_reference_fraction_holds_out_training_patients(tmp_path):
    from iacstudio.data.preprocess import prepare_dataset
    from iacstudio.engine.common import make_loader, reference_halves

    cfg = StudyConfig(dataset=DatasetConfig(kind="synthetic", synthetic_cases=12, synthetic_shape=[4, 32, 32],
                                            patch_size=[32, 32]))
    cfg.split.reference_fraction = 0.5
    index = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "cache")
    ref, rest = reference_halves(index, cfg.split.seed, 0.5)
    rg, sg = {c.group for c in ref}, {c.group for c in rest}
    assert rg and sg and not (rg & sg) and rg | sg == {c.group for c in index.split("train")}
    assert reference_halves(index, cfg.split.seed, 0.5) == (ref, rest)  # deterministic
    loader = make_loader(cfg, index, "train_rest", 2, "none", None, True, 0)
    assert {c.group for c in loader.dataset.cases} == sg
    cfg.split.reference_fraction = 1.0
    with pytest.raises(RuntimeError, match="empty"):
        make_loader(cfg, index, "train_rest", 2, "none", None, True, 0)


def test_split_cache_key_is_stable():
    """The index file name of existing caches must not change when SplitConfig gains fields (the 11-17 failure)."""
    import hashlib
    import json

    from iacstudio.config import SplitConfig

    old = {"source": "random", "val_fraction": 0.2, "test_fraction": 0.2, "seed": 1, "fold": 0,
           "search_train_fraction": 1.0, "search_data": "train_halves"}  # SplitConfig fields before 11-17
    expected = hashlib.sha1(json.dumps(old, sort_keys=True).encode()).hexdigest()[:8]
    src = (Path(__file__).parents[1] / "src/iacstudio/data/preprocess.py").read_text()
    assert 'exclude={"reference_fraction", "file"}' in src
    keys = SplitConfig().model_dump(exclude={"reference_fraction", "file"})
    assert hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:8] == expected


def test_split_from_file(tmp_path):
    import json

    from iacstudio.data.preprocess import prepare_dataset

    cfg = StudyConfig(dataset=DatasetConfig(kind="synthetic", synthetic_cases=6, synthetic_shape=[4, 32, 32],
                                            patch_size=[32, 32]))
    first = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "c0")
    groups = sorted({c.group for c in first.cases})
    lists = {"train": groups[:3], "val": groups[3:4], "test": groups[4:]}
    f = tmp_path / "split.json"
    f.write_text(json.dumps(lists))
    cfg.split.source, cfg.split.file = "file", str(f)
    index = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "c1")
    assert {p: sorted({c.group for c in index.split(p)}) for p in lists} == lists
    f.write_text(json.dumps({"train": groups[:2], "val": groups[2:4], "test": groups[4:]}))  # same path, new lists
    again = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "c1")
    assert sorted({c.group for c in again.split("val")}) == groups[2:4]
    f.write_text(json.dumps({"train": groups[:3], "val": groups[3:4], "test": groups[4:5]}))
    with pytest.raises(ValueError, match="not listed"):
        prepare_dataset(cfg.dataset, cfg.split, tmp_path / "c2")


def test_reference_fraction_reuses_the_existing_cache(tmp_path):
    from iacstudio.data.preprocess import prepare_dataset

    cfg = StudyConfig(dataset=DatasetConfig(kind="synthetic", synthetic_cases=6, synthetic_shape=[4, 32, 32],
                                            patch_size=[32, 32]))
    first = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "cache")
    files = sorted(p.name for p in first.root.iterdir())
    cfg.split.reference_fraction = 0.5
    again = prepare_dataset(cfg.dataset, cfg.split, tmp_path / "cache")
    assert again.root == first.root and sorted(p.name for p in again.root.iterdir()) == files


def test_anchor_l2_keeps_weights_near_their_start(tmp_path):
    import torch

    from iacstudio.config import TrainConfig
    from iacstudio.engine.events import EventLogger
    from iacstudio.engine.train import train_model

    def run(anchor, out):
        torch.manual_seed(0)
        model = torch.nn.Conv2d(1, 2, 1)
        w0 = [p.detach().clone() for p in model.parameters()]
        loader = [(torch.randn(4, 1, 4, 4), torch.ones(4, 4, 4, dtype=torch.long))] * 4
        cfg = TrainConfig(epochs=10, batch_size=4, select="last", anchor_l2=anchor)
        cfg.optimizer.lr = 0.05
        train_model(model, list(model.parameters()), cfg, loader, None,
                    lambda outs, y: torch.nn.functional.cross_entropy(outs, y), torch.device("cpu"),
                    EventLogger(None, echo=False), out, num_classes=2)
        return sum(float((p - a).pow(2).sum()) for p, a in zip(model.parameters(), w0))

    assert run(10.0, tmp_path / "a") < 0.5 * run(0.0, tmp_path / "b")
    assert (tmp_path / "a" / "anchor.pt").exists() and not (tmp_path / "b" / "anchor.pt").exists()


def test_reference_training_can_start_from_a_checkpoint(tmp_path):
    import torch

    from iacstudio.engine.study import run_study

    def cfg_ref():
        cfg = StudyConfig.load(resources.files("iacstudio") / "presets" / "synthetic_quickstart.yaml")
        cfg.runtime.device = "cpu"
        cfg.dataset.synthetic_cases = 6
        cfg.dataset.cache_dir = str(tmp_path / "cache")
        cfg.reference.epochs = 1
        cfg.evaluation.enabled = False
        cfg.variants = []
        return cfg

    run_study(cfg_ref(), tmp_path / "a", echo=False)
    first = tmp_path / "a" / "reference" / "train" / "best.pt"
    cfg = cfg_ref()
    cfg.backbone.reference_init = str(first)
    cfg.reference.optimizer.lr = 1e-12  # the continued training must start from (and here stay at) the checkpoint
    run_study(cfg, tmp_path / "b", echo=False)
    a = torch.load(first, map_location="cpu", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "reference" / "train" / "best.pt", map_location="cpu", weights_only=False)["model"]
    assert max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point()) < 1e-5
    log = (tmp_path / "b" / "events.jsonl").read_text()
    assert "reference training starts from" in log


def test_validate_detects_non_finite_logits():
    import torch

    from iacstudio.engine.train import NonFiniteOutputs, validate

    class Inf(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], 2, *x.shape[2:])
            out[:, 1] = float("inf")
            return [out]

    loader = [(torch.zeros(2, 1, 8, 8), torch.zeros(2, 8, 8, dtype=torch.long))]
    def loss(outs, y):
        return torch.tensor(0.0)

    with pytest.raises(NonFiniteOutputs):
        validate(Inf(), loader, loss, torch.device("cpu"), 2, False, check_finite=True)
    validate(Inf(), loader, loss, torch.device("cpu"), 2, False)  # unchecked: no error


def test_cpu_fallback_is_reported_and_can_be_refused(tmp_path, monkeypatch, capsys):
    import json as _json

    import pytest
    import torch

    from iacstudio.engine.study import StudyRunner

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = StudyConfig(dataset=DatasetConfig(kind="synthetic", synthetic_cases=4, synthetic_shape=[4, 32, 32],
                                            patch_size=[32, 32]))
    cfg.runtime.require_gpu = True
    with pytest.raises(RuntimeError, match="require_gpu"):
        StudyRunner(cfg, tmp_path / "refused").run()
    cfg.runtime.require_gpu = False
    cfg.variants = []
    try:  # only the start of the run matters here (no reference stage: the study stops after preprocessing)
        StudyRunner(cfg, tmp_path / "cpu", stages=["preprocess"]).run()
    except RuntimeError:
        pass
    assert "no CUDA GPU is available" in capsys.readouterr().err
    events = [_json.loads(x) for x in (tmp_path / "cpu" / "events.jsonl").read_text().splitlines()]
    assert any("no CUDA GPU" in e.get("message", "") for e in events)
