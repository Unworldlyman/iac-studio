"""TensorFlow backend: compatibility report, split injection, runner, result import and backend comparison.

The TF reference code is replaced by ``fake_tf_driver.py`` (same output layout), so no TensorFlow is needed.
"""

import json
import sys
import threading
import time
from importlib import resources
from pathlib import Path

import pytest

from iacstudio.config import StudyConfig
from iacstudio.tf_bridge.driver import _split_ids, tf_case_group
from iacstudio.tf_bridge.plan import build_plan

FAKE = str(Path(__file__).with_name("fake_tf_driver.py"))


def _preset(name) -> StudyConfig:
    return StudyConfig.load(resources.files("iacstudio") / "presets" / f"{name}.yaml")


def _fake_acdc(root: Path, n=10) -> Path:
    for p in range(1, n + 1):
        d = root / f"patient{p:03d}"
        d.mkdir(parents=True)
        (d / "Info.cfg").write_text("ED: 1\nES: 2\n")
        for f in (1, 2):
            (d / f"patient{p:03d}_frame{f:02d}.nii.gz").touch()
            (d / f"patient{p:03d}_frame{f:02d}_gt.nii.gz").touch()
    return root


def test_case_groups_match_app_readers():
    assert tf_case_group("acdc", "patient007/patient007_frame01") == "patient007"
    assert tf_case_group("brats2023", "BraTS-GLI-00012-001") == "BraTS-GLI-00012"
    assert tf_case_group("amos22", "Tr/amos_0042") == "amos_0042"
    assert tf_case_group("kits23", "case_00003") == "case_00003"
    job = {"dataset_kind": "acdc", "split": {"patient001": "train", "patient002": "val", "patient003": "test"}}
    assert _split_ids(["patient003", "patient001", "patient002", "patient999"], job) == (
        ["patient001"], ["patient002"], ["patient003"])


def test_compatibility_report():
    cfg = _preset("acdc_2d_nnunet")
    assert any(i.field == "backend.tensorflow.repo" and i.level == "info" for i in build_plan(cfg).items)  # bundled
    cfg.backend.tensorflow.repo = "/opt/u-net-darts-tensorflow"  # an external checkout runs without the corrections
    assert any(i.field == "backend.tensorflow.repo" and i.level == "warning" for i in build_plan(cfg).items)
    for name in ("acdc_2d_nnunet", "kits23_3d_nnunet", "brats2023_2d_nnunet", "amos22_3d_nnunet"):
        cfg = _preset(name)
        cfg.backend.tensorflow.repo = "/opt/u-net-darts-tensorflow"
        plan = build_plan(cfg)
        assert plan.errors == [], (name, plan.format())
        assert "base" in {v.tf_name for v in plan.variants}  # IAC-LTH variants are disabled (experimental)
    cfg = _preset("synthetic_quickstart")
    fields = {i.field for i in build_plan(cfg).errors}
    assert {"dataset.kind", "backbone", "variants.mixed"} <= fields  # mixed = per-skip assignment
    cfg = _preset("acdc_2d_smp_resnet34")
    assert any(i.field == "backbone" for i in build_plan(cfg).errors)
    cfg = _preset("kits23_3d_nnunet")
    cfg.search.lth_kappa = 3.0
    cfg.cell.width_ratio = 0.3
    plan = build_plan(cfg)
    assert any(i.field.startswith("search.lth") and i.level == "warning" for i in plan.items)
    assert any(i.field == "cell.width_ratio" and i.level == "error" for i in plan.items)


def _tf_study(tmp_path, monkeypatch) -> StudyConfig:
    from iacstudio.tf_bridge.runner import TFStudyRunner

    monkeypatch.setenv("IACSTUDIO_TF_DRIVER", FAKE)
    monkeypatch.setattr(TFStudyRunner, "poll_seconds", 0.05)
    repo = tmp_path / "u-net-darts-tensorflow"
    (repo / "src" / "cnn").mkdir(parents=True)
    cfg = _preset("acdc_3d_nnunet")
    cfg.dataset.root = str(_fake_acdc(tmp_path / "acdc"))
    cfg.search.iterations_per_epoch = None
    cfg.search.iac_epochs, cfg.search.lth_max_epochs = 8, 8
    cfg.train.epochs = cfg.reference.epochs = 3
    cfg.runtime.seeds = [1, 2]
    cfg.backend.engine = "tensorflow"
    cfg.backend.tensorflow.repo = str(repo)
    cfg.backend.tensorflow.python = sys.executable
    data = cfg.model_dump(mode="json")
    data["variants"] = [{**v, "enabled": True} for v in data["variants"] if v["name"] in ("iac", "iac-lth", "iac-truncated")] + [
        {"name": "random-matched", "default": {"method": "random_matched", "source": "variant:iac"}},
        {"name": "adapter", "default": {"method": "adapter"}},
    ]
    return StudyConfig.model_validate(data)


def test_tf_backend_end_to_end_resume_and_compare(tmp_path, monkeypatch):
    from iacstudio.compare import compare_studies, format_comparison
    from iacstudio.engine.events import read_events
    from iacstudio.engine.study import run_study

    cfg = _tf_study(tmp_path, monkeypatch)
    out = tmp_path / "run"
    summary = run_study(cfg, out, echo=False)
    assert summary["backend"] == "tensorflow"
    agg = summary["aggregate"]
    assert set(agg) == {"reference", "iac", "iac-lth", "iac-truncated", "random-matched", "adapter"}
    assert agg["iac"]["dice"]["n"] == 2  # two seeds
    assert agg["iac-lth"]["search_epochs"]["mean"] == 4 and agg["iac"]["search_epochs"]["mean"] == 8
    # same patients as the PyTorch backend: the test split of the study is the one evaluated by "TF"
    split = json.loads((out / "tensorflow" / "split.json").read_text())
    tested = {r.split(",")[1] for r in (out / "reference" / "eval" / "per_case.csv").read_text().splitlines()[1:]}
    assert tested == {g for g, s in split.items() if s == "test"}
    paired = summary["paired_vs_reference"]["iac"]["dice"]
    assert paired["n"] == len(tested) and paired["mean_delta"] == pytest.approx(0.02)
    r = json.loads((out / "seed_1" / "iac-lth" / "result.json").read_text())
    assert r["backend"] == "tensorflow" and r["cell_parameters"] == 250
    assert r["search"]["tf"]["search_time_s"] == 1.5
    # truncated IAC = IAC genotype of the epoch at which IAC-LTH stopped (epoch 4 of the TF search history)
    hist = json.loads(next(out.glob("tensorflow/seed_1/acdc_2017/nnunet3d/search-iac-base/iacstudio_search_history.json")).read_text())
    trunc = json.loads((out / "seed_1" / "iac-truncated" / "result.json").read_text())["genotypes"]["all"]
    from iacstudio.search_space.genotype import Genotype

    assert Genotype.parse(trunc).canonical() == Genotype.parse(hist[3]["genotype"]).canonical()
    # the second seed reuses the reference through a link
    assert (out / "tensorflow" / "seed_2" / "acdc_2017" / "nnunet3d" / "trained-u-net").is_symlink()
    events = read_events(out / "events.jsonl")
    assert any(e["type"] == "epoch" and e.get("stage") == "search" and e.get("groups") for e in events)
    assert any(e["type"] == "epoch" and e.get("stage") == "train" and e.get("val_dice") for e in events)
    assert any(e["type"] == "tf_compat" for e in events)

    def jobs(folder):
        return {p.name: json.loads(p.read_text())["stage"] for p in (folder / "tensorflow" / "jobs").glob("*.json")
                if not p.name.endswith(".result.json")}

    first = jobs(out)
    assert list(first.values()).count("search") == 4  # 2 search modes x 2 seeds
    # resume: nothing is recomputed (only the environment probe runs again)
    for p in out.glob("seed_*/*/result.json"):
        p.unlink()
    run_study(cfg, out, echo=False)
    assert [s for n, s in jobs(out).items() if n not in first] == ["info"]

    # import mode: an existing TF result tree (no bridge markers) is imported without running TF stages
    imp = tmp_path / "import"
    cfg2 = cfg.model_copy(deep=True)
    cfg2.backend.tensorflow.results_dir = str(out / "tensorflow" / "seed_{seed}")
    cfg2.backend.tensorflow.tfrecords_dir = str(out / "tensorflow" / "tfrecords")
    for m in (out / "tensorflow").rglob("iacstudio_done_*.json"):
        m.unlink()
    s2 = run_study(cfg2, imp, echo=False)
    assert set(jobs(imp).values()) == {"info"}
    assert s2["aggregate"]["iac"]["dice"]["mean"] == pytest.approx(agg["iac"]["dice"]["mean"])
    r2 = json.loads((imp / "seed_1" / "iac" / "result.json").read_text())
    assert r2["search"]["tf"]["search_time_source"].startswith("file timestamps")

    cmp = compare_studies([out, imp])
    row = next(r for r in cmp["rows"] if r["variant"] == "iac")
    assert row["by_study"][1]["paired_vs_first"]["dice"]["mean_delta"] == pytest.approx(0.0)
    assert "iac" in format_comparison(cmp)


def test_tf_backend_stop_file(tmp_path, monkeypatch):
    from iacstudio.engine.study import run_study
    from iacstudio.engine.train import StudyCancelled

    cfg = _tf_study(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_TF_SLEEP", "20")
    out = tmp_path / "run"

    def stop_later():
        for _ in range(400):
            if list(out.glob("tensorflow/jobs/*search*.json")):
                (out / "STOP").touch()
                return
            time.sleep(0.05)

    threading.Thread(target=stop_later, daemon=True).start()
    t0 = time.time()
    with pytest.raises(StudyCancelled):
        run_study(cfg, out, echo=False)
    assert time.time() - t0 < 15


def test_errors_block_the_run(tmp_path):
    from iacstudio.engine.study import run_study

    cfg = _preset("synthetic_quickstart")
    cfg.backend.engine = "tensorflow"
    with pytest.raises(ValueError, match="cannot run on the TensorFlow backend"):
        run_study(cfg, tmp_path / "x", echo=False)


def test_2d_cell_width_maps_to_bundled_multiplier():
    from iacstudio.tf_bridge.plan import cell_width_multiplier_2d

    cfg = _preset("acdc_2d_nnunet")
    assert cell_width_multiplier_2d(cfg) == 1.0  # auto = 1/8, the reference width
    cfg.cell.width_ratio = 1.0
    assert cell_width_multiplier_2d(cfg) == 8.0
    item = next(i for i in build_plan(cfg).items if i.field == "cell.width_ratio")
    assert item.level == "mapped" and "x8" in item.message
    cfg.backend.tensorflow.repo = "/opt/u-net-darts-tensorflow"  # an external checkout keeps 1/8
    assert next(i for i in build_plan(cfg).items if i.field == "cell.width_ratio").level == "warning"


def test_2d_no_cell_on_top_levels_maps_to_bundled_constant():
    from iacstudio.config import SkipOverride
    from iacstudio.tf_bridge.plan import no_cell_top_levels_2d

    cfg = _preset("acdc_2d_nnunet")
    assert no_cell_top_levels_2d(cfg) == 0
    for v in cfg.variants:
        v.skips = [SkipOverride(index=4, method="none")]
    plan = build_plan(cfg)
    assert no_cell_top_levels_2d(cfg) == 1 and not plan.errors
    assert any(i.field == "variants.skips" and i.level == "mapped" for i in plan.items)
    cfg.variants[0].skips = [SkipOverride(index=1, method="none")]  # not the top levels: unsupported
    assert any(i.field.startswith("variants") for i in build_plan(cfg).errors)


def test_skip_modules_are_pytorch_only():
    from iacstudio.config import SkipAssignment, VariantConfig

    cfg = _preset("acdc_2d_nnunet")
    cfg.variants.append(VariantConfig(name="att", default=SkipAssignment(method="attention_gate")))
    assert any(i.field == "variants.att" for i in build_plan(cfg).errors)
