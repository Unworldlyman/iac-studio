"""Headless GUI smoke test (Qt offscreen platform)."""

import os
from importlib import resources

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_experimental_methods_hidden_by_default(app, tmp_path, monkeypatch):
    monkeypatch.setenv("IACSTUDIO_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("IACSTUDIO_EXPERIMENTAL", raising=False)
    from iacstudio.config import StudyConfig
    from iacstudio.gui.app import MainWindow

    win = MainWindow()
    win.state.set_config(StudyConfig.load(resources.files("iacstudio") / "presets" / "synthetic_quickstart.yaml"))
    variants = win.pages[2]
    offered = [variants.method.itemData(i) for i in range(variants.method.count())]
    assert "iac_lth" not in offered and "iac" in offered
    variants._paper_protocol()
    names = {v["name"] for v in win.state.data["variants"]}
    assert "iac-lth" in names  # present in the preset, disabled
    assert not win.state.config().variant("iac-lth").enabled
    assert {"random-uniform", "random-matched", "random-budget", "adapter-only"} <= names
    win.exp_act.setChecked(True)  # Settings > Show experimental methods
    offered = [variants.method.itemData(i) for i in range(variants.method.count())]
    assert "iac_lth" in offered
    from iacstudio.experimental import experimental_enabled

    assert experimental_enabled()  # persisted in settings.json
    win.state.dirty = False
    win.close()


def test_main_window_workflow(app, tmp_path, monkeypatch):
    monkeypatch.setenv("IACSTUDIO_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("IACSTUDIO_EXPERIMENTAL", "1")
    from iacstudio.config import StudyConfig
    from iacstudio.gui.app import MainWindow

    win = MainWindow()
    win.show()
    win.state.set_config(StudyConfig.load(resources.files("iacstudio") / "presets" / "synthetic_quickstart.yaml"))
    inspection = win.state.executor().inspect(win.state.config())
    win.pages[1]._done(inspection)
    variants = win.pages[2]
    variants._paper_protocol()
    names = [v["name"] for v in win.state.data["variants"]]
    assert {"iac", "iac-lth", "iac-truncated", "random-matched", "random-budget", "adapter-only"} <= set(names)
    # click-like editing of one skip connection
    variants.list.setCurrentRow(names.index("iac"))
    variants._select_skip(1)
    variants.method.setCurrentIndex(variants.method.findData("random"))
    variant = win.state.data["variants"][names.index("iac")]
    assert any(s["index"] == 1 and s["method"] == "random" for s in variant["skips"])
    assert win.state.validation_errors() == []
    cfg = win.state.config()
    assert cfg.variant("iac").assignment(1).method.value == "random"
    rows = win.state.executor().estimate(cfg, False, inspection["in_channels"], inspection["num_classes"])
    from iacstudio.gui.pages import BackendPage, CostPage

    cost = next(p for p in win.pages if isinstance(p, CostPage))
    cost._done(rows)
    assert cost.table.rowCount() == len(rows) > 0
    backend = next(p for p in win.pages if isinstance(p, BackendPage))
    backend.check()  # synthetic data / per-skip variants: the TF backend reports errors
    assert backend.table.rowCount() > 0 and "errors" in backend.status.text()
    win.state.save(tmp_path / "study.yaml")
    assert StudyConfig.load(tmp_path / "study.yaml") == cfg
    for i in range(len(win.pages)):
        win.nav.setCurrentRow(i)
        app.processEvents()
    win.state.dirty = False
    win.close()
