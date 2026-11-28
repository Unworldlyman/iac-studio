"""Main-window pages."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from iacstudio.config import (
    BackboneConfig,
    BackendConfig,
    CellConfig,
    CellMethod,
    DatasetConfig,
    EvalConfig,
    LossConfig,
    ReferenceTrainConfig,
    RuntimeConfig,
    SearchConfig,
    SplitConfig,
    TrainConfig,
)
from iacstudio.executors.base import RunHandle, RunRegistry
from iacstudio.gui.forms import ModelForm, PrimitiveList
from iacstudio.gui.state import StudyState, run_async
from iacstudio.gui.widgets import METHOD_LABELS, GenotypeView, Heatmap, UNetDiagram
from iacstudio.search_space.primitives import AVAILABLE_PRIMITIVES, DEFAULT_PRIMITIVES

try:
    import pyqtgraph as pg
except ImportError:  # pragma: no cover
    pg = None


def scroll(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    return area


def error_box(parent, title: str, text: str) -> None:
    box = QMessageBox(QMessageBox.Critical, title, text.split("\n\n")[0][:2000], parent=parent)
    if "\n\n" in text:
        box.setDetailedText(text)
    box.exec()


def _item(text, align_right=False) -> QTableWidgetItem:
    it = QTableWidgetItem("" if text is None else str(text))
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if align_right:
        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return it


class Page(QWidget):
    title = ""

    def __init__(self, state: StudyState, parent=None):
        super().__init__(parent)
        self.state = state
        self.forms: list[ModelForm] = []
        state.reloaded.connect(self.refresh)

    def form(self, cls, *keys, exclude=(), title=None, special=None) -> ModelForm:
        f = ModelForm(cls, lambda: self.state.section(*keys), exclude=exclude, title=title, special=special)
        f.changed.connect(self.state.mark_changed)
        self.forms.append(f)
        return f

    def refresh(self) -> None:
        for f in self.forms:
            f.refresh()


# ============================================================================================ study / data
class StudyPage(Page):
    title = "Study & data"

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        box = QGroupBox("Study")
        fl = QFormLayout(box)
        self.name = QLineEdit()
        self.output = QLineEdit()
        self.output.setToolTip("Directory on the execution host. Runs submitted from the GUI use <executor workdir>/<run name>.")
        self.name.editingFinished.connect(lambda: self._set("name", self.name.text()))
        self.output.editingFinished.connect(lambda: self._set("output_dir", self.output.text()))
        fl.addRow("Name", self.name)
        fl.addRow("Output directory", self.output)
        lay.addWidget(box)
        lay.addWidget(self.form(DatasetConfig, "dataset", title="Dataset (paths on the execution host)"))
        lay.addWidget(self.form(SplitConfig, "split", title="Patient-level split"))
        lay.addWidget(self.form(RuntimeConfig, "runtime", title="Runtime"))
        lay.addStretch()
        outer = QVBoxLayout(self)
        outer.addWidget(scroll(inner))
        state.executor_changed.connect(self._hint)
        self.refresh()

    def _set(self, key, value):
        if self.state.data.get(key) != value:
            self.state.data[key] = value
            self.state.mark_changed()

    def _hint(self):
        p = self.state.profile
        where = "this computer" if p.kind == "local" else f"the SSH host “{p.host}”"
        self.hint.setText(f"<b>Execution host:</b> {p.name} ({where}). Dataset roots, model directories and weight files "
                          f"must be valid paths on {where}.")

    def refresh(self):
        super().refresh()
        self.name.setText(self.state.data.get("name", ""))
        self.output.setText(self.state.data.get("output_dir", ""))
        self._hint()


# ============================================================================================ model
class ModelPage(Page):
    title = "Model"

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(self.form(BackboneConfig, "backbone", title="U-Net backbone and weights"))
        ll.addWidget(self.form(CellConfig, "cell", title="Cell search space",
                               special={"primitives": lambda: PrimitiveList(AVAILABLE_PRIMITIVES)}))
        ll.addStretch()
        split.addWidget(scroll(left))
        right = QWidget()
        rl = QVBoxLayout(right)
        row = QHBoxLayout()
        self.inspect_btn = QPushButton("Inspect skip connections")
        self.inspect_btn.setToolTip("Builds the configured network on the execution host (no weights are loaded) "
                                    "and lists its skip connections.")
        self.inspect_btn.clicked.connect(self.inspect)
        row.addWidget(self.inspect_btn)
        self.status = QLabel()
        row.addWidget(self.status, 1)
        rl.addLayout(row)
        self.diagram = UNetDiagram()
        rl.addWidget(self.diagram, 3)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["skip", "name", "decoder ch", "skip ch", "fused ch", "downsampling",
                                              "feature map @ patch"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        rl.addWidget(self.table, 2)
        split.addWidget(right)
        split.setSizes([520, 700])
        QVBoxLayout(self).addWidget(split)
        state.inspected.connect(self.show_inspection)

    def inspect(self):
        errors = self.state.validation_errors()
        if errors:
            error_box(self, "Invalid configuration", "\n".join(errors))
            return
        self.inspect_btn.setEnabled(False)
        self.status.setText(f"inspecting on {self.state.profile.name} …")
        run_async(self.state.executor().inspect, self.state.config(), on_done=self._done, on_error=self._failed)

    def _done(self, result):
        self.inspect_btn.setEnabled(True)
        self.state.inspection = result
        msg = f"{result['backbone'].get('type')} · {result['parameters'] / 1e6:.2f} M parameters · " \
              f"{result['in_channels']} input channel(s) · {result['num_classes']} classes"
        if "dataset_error" in result:
            msg += f" · dataset not readable: {result['dataset_error'][:120]}"
        self.status.setText(msg)
        self.state.inspected.emit(result)

    def _failed(self, text):
        self.inspect_btn.setEnabled(True)
        self.status.setText("inspection failed")
        error_box(self, "Inspection failed", text)

    def show_inspection(self, result):
        skips = result["skips"]
        self.diagram.set_skips(skips)
        self.table.setRowCount(len(skips))
        for r, s in enumerate(skips):
            vals = [s["index"], s["name"], s["decoder_channels"], s["skip_channels"], s["out_channels"],
                    "x".join(map(str, s["downsampling"])), "x".join(map(str, s["spatial_at_patch"]))]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, _item(v, c != 1))


# ============================================================================================ variants
class VariantsPage(Page):
    title = "Variants & skips"

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self._current: int | None = None
        self._skip: int | None = None  # None = default assignment
        split = QSplitter(Qt.Horizontal)
        # --- variant list
        left = QWidget()
        ll = QVBoxLayout(left)
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._select_variant)
        ll.addWidget(QLabel("Variants (one trained model each; all share the reference U-Net)"))
        ll.addWidget(self.list, 1)
        for text, fn in (("Add", self._add), ("Duplicate", self._duplicate), ("Remove", self._remove),
                         ("Add paper protocol", self._paper_protocol)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            ll.addWidget(b)
        split.addWidget(left)
        # --- editor
        right = QWidget()
        rl = QVBoxLayout(right)
        head = QFormLayout()
        self.vname = QLineEdit()
        self.vdesc = QLineEdit()
        self.venabled = QCheckBox("enabled")
        self.vname.editingFinished.connect(self._rename)
        self.vdesc.editingFinished.connect(lambda: self._vset("description", self.vdesc.text()))
        self.venabled.toggled.connect(lambda v: self._vset("enabled", bool(v)))
        head.addRow("Name", self.vname)
        head.addRow("Description", self.vdesc)
        head.addRow("", self.venabled)
        rl.addLayout(head)
        self.diagram = UNetDiagram()
        self.diagram.skip_clicked.connect(self._select_skip)
        rl.addWidget(self.diagram, 3)
        rl.addWidget(self._skip_editor(), 2)
        split.addWidget(right)
        split.setSizes([260, 900])
        QVBoxLayout(self).addWidget(split)
        state.inspected.connect(lambda r: (self.diagram.set_skips(r["skips"]), self._update_diagram()))
        self.refresh()

    # ------------------------------------------------------------------ skip editor
    def _skip_editor(self) -> QWidget:
        box = QGroupBox("Skip assignment")
        fl = QFormLayout(box)
        self.target = QLabel()
        fl.addRow("Editing", self.target)
        self.method = QComboBox()
        self._fill_methods()
        self.state.experimental_changed.connect(lambda: (self._fill_methods(), self._load_assignment()))
        self.group = QLineEdit()
        self.group.setPlaceholderText("default: method name (skips of one group share α/β or one random cell)")
        self.ratio = QLineEdit()
        self.ratio.setPlaceholderText("global cell width ratio")
        self.inner = QSpinBox()
        self.inner.setRange(0, 4096)
        self.inner.setSpecialValueText("auto (ratio)")
        self.width_info = QLabel()
        self.genotype = QLineEdit()
        self.genotype.setPlaceholderText("Genotype(normal=[...], normal_concat=range(2, 6)) | file:/path | variant:name[:group][@epoch=N]")
        self.source = QComboBox()
        self.source.setEditable(True)
        self.seed = QLineEdit()
        self.seed.setPlaceholderText("derived from the study seed")
        self.tol = QLineEdit()
        fl.addRow("Method", self.method)
        fl.addRow("Group", self.group)
        fl.addRow("Width ratio", self.ratio)
        fl.addRow("Inner feature maps", self.inner)
        fl.addRow("", self.width_info)
        fl.addRow("Genotype (fixed)", self.genotype)
        fl.addRow("Source genotype", self.source)
        fl.addRow("Random seed", self.seed)
        fl.addRow("Budget tolerance", self.tol)
        row = QHBoxLayout()
        self.reset_btn = QPushButton("Use variant default")
        self.reset_btn.clicked.connect(self._reset_skip)
        self.all_btn = QPushButton("Apply to all skips")
        self.all_btn.clicked.connect(self._apply_all)
        self.default_btn = QPushButton("Edit variant default")
        self.default_btn.clicked.connect(lambda: self._select_skip(None))
        row.addWidget(self.default_btn)
        row.addWidget(self.reset_btn)
        row.addWidget(self.all_btn)
        fl.addRow(row)
        for w in (self.group, self.ratio, self.genotype, self.seed, self.tol):
            w.editingFinished.connect(self._commit_skip)
        self.method.currentIndexChanged.connect(self._commit_skip)
        self.inner.valueChanged.connect(self._commit_skip)
        self.source.lineEdit().editingFinished.connect(self._commit_skip)
        self.source.activated.connect(self._commit_skip)
        return box

    # ------------------------------------------------------------------ data helpers
    def _variants(self) -> list:
        return self.state.data.setdefault("variants", [])

    def _variant(self) -> dict | None:
        v = self._variants()
        return v[self._current] if self._current is not None and 0 <= self._current < len(v) else None

    def _assignment(self, variant: dict, index: int | None) -> dict:
        if index is not None:
            for s in variant.get("skips", []):
                if s["index"] == index:
                    return s
        return variant.setdefault("default", {"method": "none"})

    def refresh(self):
        self.list.blockSignals(True)
        self.list.clear()
        for v in self._variants():
            self.list.addItem(v["name"] + ("" if v.get("enabled", True) else "  (disabled)"))
        self.list.blockSignals(False)
        if self._variants():
            self.list.setCurrentRow(min(self._current or 0, len(self._variants()) - 1))
            self._select_variant(self.list.currentRow())
        else:
            self._current = None
            self._update_diagram()

    def _select_variant(self, row):
        self._current = row if row >= 0 else None
        v = self._variant()
        for w in (self.vname, self.vdesc, self.venabled):
            w.blockSignals(True)
        self.vname.setText(v["name"] if v else "")
        self.vdesc.setText(v.get("description", "") if v else "")
        self.venabled.setChecked(v.get("enabled", True) if v else False)
        for w in (self.vname, self.vdesc, self.venabled):
            w.blockSignals(False)
        self._select_skip(None)

    def _select_skip(self, index):
        self._skip = index
        v = self._variant()
        self._load_assignment()
        self.target.setText("variant default (all skips without an explicit assignment)" if index is None
                            else f"skip {index}" + (" (explicit)" if v and any(s['index'] == index for s in v.get('skips', [])) else " (uses default)"))
        self._update_diagram()

    def _load_assignment(self):
        v = self._variant()
        widgets = (self.method, self.group, self.ratio, self.inner, self.genotype, self.source, self.seed, self.tol)
        for w in widgets:
            w.blockSignals(True)
            w.setEnabled(v is not None)
        self.source.clear()
        if v:
            a = self._assignment(v, self._skip)
            self._fill_methods(a.get("method", "none"))
            self.method.setCurrentIndex(max(self.method.findData(a.get("method", "none")), 0))
            self.group.setText(a.get("group") or "")
            self.ratio.setText("" if a.get("width_ratio") is None else str(a["width_ratio"]))
            self.inner.setValue(a.get("inner_channels") or 0)
            self.genotype.setText(a.get("genotype") or "")
            suggestions = [""]
            for other in self._variants():
                if other is not v:
                    suggestions.append(f"variant:{other['name']}")
            suggestions += ["group:iac", "group:iac_shapley", "file:"] + (["group:iac_lth"] if self.state.experimental else [])
            self.source.addItems(suggestions)
            self.source.setEditText(a.get("source") or "")
            self.seed.setText("" if a.get("seed") is None else str(a["seed"]))
            self.tol.setText(str(a.get("budget_tolerance", 0.05)))
        for w in widgets:
            w.blockSignals(False)
        self._width_info()

    def _commit_skip(self, *_):
        v = self._variant()
        if not v:
            return
        if self._skip is None:
            a = v.setdefault("default", {})
        else:
            a = next((s for s in v.setdefault("skips", []) if s["index"] == self._skip), None)
            if a is None:
                a = {"index": self._skip}
                v["skips"].append(a)
        a["method"] = self.method.currentData()
        a["group"] = self.group.text().strip() or None
        try:
            a["width_ratio"] = float(self.ratio.text()) if self.ratio.text().strip() else None
            a["seed"] = int(self.seed.text()) if self.seed.text().strip() else None
            a["budget_tolerance"] = float(self.tol.text() or 0.05)
        except ValueError:
            pass
        a["inner_channels"] = self.inner.value() or None
        a["genotype"] = self.genotype.text().strip() or None
        a["source"] = self.source.currentText().strip() or None
        method = CellMethod(a["method"])
        self.genotype.setEnabled(method == CellMethod.FIXED)
        self.source.setEnabled(method.needs_source)
        self.tol.setEnabled(method == CellMethod.RANDOM_BUDGET)
        self.state.mark_changed()
        self._update_diagram()
        self._width_info()

    def _reset_skip(self):
        v = self._variant()
        if v and self._skip is not None:
            v["skips"] = [s for s in v.get("skips", []) if s["index"] != self._skip]
            self.state.mark_changed()
            self._select_skip(self._skip)

    def _apply_all(self):
        v = self._variant()
        if not v:
            return
        a = dict(self._assignment(v, self._skip))
        a.pop("index", None)
        v["default"] = a
        v["skips"] = []
        self.state.mark_changed()
        self._select_skip(None)

    def _width_info(self):
        insp = self.state.inspection
        v = self._variant()
        if not insp or not v:
            self.width_info.setText("inspect the model to see the resulting number of feature maps")
            return
        from iacstudio.config import SkipAssignment
        from iacstudio.engine.assembly import inner_channels
        from iacstudio.models.base import SkipPoint

        try:
            cfg = self.state.config()
        except Exception:
            return
        parts = []
        for s in insp["skips"]:
            if self._skip is not None and s["index"] != self._skip:
                continue
            sp = SkipPoint(s["index"], s["name"], s["decoder_channels"], s["skip_channels"], s["out_channels"],
                           tuple(s["downsampling"]))
            a = self._assignment(v, s["index"])
            sa = SkipAssignment(**{k: val for k, val in a.items() if k != "index"})
            parts.append(f"skip {s['index']}: {s['skip_channels']} → {inner_channels(cfg, sa, sp)} maps")
        self.width_info.setText(" · ".join(parts))

    def _update_diagram(self):
        v = self._variant()
        assignments = {}
        if v and self.state.inspection:
            for s in self.state.inspection["skips"]:
                a = self._assignment(v, s["index"])
                method = a.get("method", "none")
                text = None
                if method not in ("none",):
                    text = (f"group {a.get('group') or method}" if CellMethod(method).is_search else
                            (a.get("source") or "")[:28] if CellMethod(method).needs_source else None)
                assignments[s["index"]] = {"method": method, "inner_text": text}
        self.diagram.set_assignments(assignments, self._skip)

    # ------------------------------------------------------------------ list actions
    def _unique(self, base):
        names = {v["name"] for v in self._variants()}
        name, k = base, 2
        while name in names:
            name, k = f"{base}-{k}", k + 1
        return name

    def _add(self):
        name, ok = QInputDialog.getText(self, "New variant", "Name", text=self._unique("variant"))
        if ok and name:
            self._variants().append({"name": self._unique(name), "default": {"method": "iac"}, "skips": []})
            self._current = len(self._variants()) - 1
            self.state.mark_changed()
            self.refresh()

    def _duplicate(self):
        v = self._variant()
        if v:
            c = json.loads(json.dumps(v))
            c["name"] = self._unique(v["name"] + "-copy")
            self._variants().append(c)
            self._current = len(self._variants()) - 1
            self.state.mark_changed()
            self.refresh()

    def _remove(self):
        if self._variant() is not None:
            del self._variants()[self._current]
            self._current = max(0, (self._current or 0) - 1)
            self.state.mark_changed()
            self.refresh()

    def _fill_methods(self, current: str | None = None):
        """Methods offered in the skip editor; experimental ones only when enabled (or already used)."""
        from iacstudio.experimental import EXPERIMENTAL_METHODS

        self.method.blockSignals(True)
        self.method.clear()
        for m in CellMethod:
            if m in EXPERIMENTAL_METHODS and not self.state.experimental and current != m.value:
                continue
            label = METHOD_LABELS[m.value] + (" (experimental, preprint)" if m in EXPERIMENTAL_METHODS else "")
            self.method.addItem(label, m.value)
            if m in EXPERIMENTAL_METHODS:
                self.method.setItemData(self.method.count() - 1, EXPERIMENTAL_METHODS[m], Qt.ToolTipRole)
        self.method.blockSignals(False)

    def _paper_protocol(self):
        """IAC with its controls (adapter-only, random cells); IAC-LTH variants only with experimental methods on."""
        add = [
            {"name": "iac", "description": "IAC: full differentiable search (fixed budget)", "default": {"method": "iac"}},
            {"name": "iac-shapley", "description": "IAC with Shapley-guided pruning of operations and edges",
             "default": {"method": "iac_shapley"}},
        ]
        if self.state.experimental:
            tag = "[experimental: IAC-LTH preprint arXiv:2604.14849, not peer-reviewed] "
            add += [
                {"name": "iac-lth", "description": tag + "IAC-LTH: JS-stability pruning", "default": {"method": "iac_lth"}},
                {"name": "iac-truncated", "description": tag + "Standard IAC genotype extracted at the IAC-LTH stopping epoch",
                 "default": {"method": "fixed", "genotype": "variant:iac:iac@epoch=stop:iac-lth"}},
            ]
        add += [
            {"name": "random-uniform", "description": "Uniformly random cell", "default": {"method": "random"}},
            {"name": "random-matched", "description": "IAC operation multiset on random inputs",
             "default": {"method": "random_matched", "source": "variant:iac"}},
            {"name": "random-budget", "description": "Uniform random cell matched in parameters/FLOPs to IAC",
             "default": {"method": "random_budget", "source": "variant:iac"}},
            {"name": "adapter-only", "description": "Pointwise adapters without the searchable DAG",
             "default": {"method": "adapter"}},
        ]
        names = {v["name"] for v in self._variants()}
        for v in add:
            if v["name"] not in names:
                v["skips"] = []
                self._variants().append(v)
        self.state.mark_changed()
        self.refresh()

    def _rename(self):
        v = self._variant()
        new = self.vname.text().strip()
        if v and new and new != v["name"]:
            if new in {x["name"] for x in self._variants()}:
                QMessageBox.warning(self, "Rename", "A variant with this name already exists.")
                self.vname.setText(v["name"])
                return
            v["name"] = new
            self.state.mark_changed()
            self.list.item(self._current).setText(new)

    def _vset(self, key, value):
        v = self._variant()
        if v is not None and v.get(key) != value:
            v[key] = value
            self.state.mark_changed()


# ============================================================================================ hyper-parameters
class HyperparamsPage(Page):
    title = "Search & training"

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        tabs = QTabWidget()
        for title, cls, key in (("Architecture search", SearchConfig, "search"), ("Cell training", TrainConfig, "train"),
                                ("Reference U-Net training", ReferenceTrainConfig, "reference"),
                                ("Loss", LossConfig, "loss"), ("Evaluation", EvalConfig, "evaluation")):
            w = QWidget()
            lay = QVBoxLayout(w)
            lay.addWidget(self.form(cls, key))
            lay.addStretch()
            tabs.addTab(scroll(w), title)
        QVBoxLayout(self).addWidget(tabs)


# ============================================================================================ backend
LEVEL_COLORS = {"error": "#c62828", "warning": "#ef6c00", "info": "#1565c0", "mapped": "#616161"}


class BackendPage(Page):
    """Choice of the implementation that runs the study, with the compatibility report of the TF bridge."""

    title = "Backend"

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        lay = QVBoxLayout(self)
        intro = QLabel(
            "<b>pytorch</b>: this application. <b>tensorflow</b>: the original implementation used in the IAC "
            "publications, driven through a bridge (same split, same variants, results imported into the same tables). "
            "The bridge cannot reproduce every setting; the report lists what is honoured, what the TF code fixes "
            "and the protocol differences to keep in mind when comparing backends.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        lay.addWidget(self.form(BackendConfig, "backend", title="Backend"))
        row = QHBoxLayout()
        self.check_btn = QPushButton("Check TF compatibility")
        self.check_btn.clicked.connect(self.check)
        self.host_btn = QPushButton("Check TF environment on host")
        self.host_btn.clicked.connect(self.check_host)
        self.show_mapped = QCheckBox("show mapped settings")
        self.show_mapped.setChecked(True)
        self.show_mapped.toggled.connect(lambda _v: self._fill())
        for w in (self.check_btn, self.host_btn, self.show_mapped):
            row.addWidget(w)
        self.status = QLabel()
        row.addWidget(self.status, 1)
        lay.addLayout(row)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["level", "setting", "TF backend"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setWordWrap(True)
        lay.addWidget(self.table, 1)
        self.items: list[dict] = []

    def check(self):
        errors = self.state.validation_errors()
        if errors:
            error_box(self, "Invalid configuration", "\n".join(errors))
            return
        from iacstudio.tf_bridge.plan import build_plan

        plan = build_plan(self.state.config())
        self.items = [i.__dict__ for i in plan.items]
        n = {lvl: sum(i["level"] == lvl for i in self.items) for lvl in LEVEL_COLORS}
        mapping = ", ".join(f"{v.name} -> {v.tf_name}" for v in plan.variants)
        self.status.setText(f"{n['error']} errors · {n['warning']} ignored settings · {n['info']} protocol notes"
                            + (f" · variants: {mapping}" if mapping else ""))
        self._fill()

    def _fill(self):
        order = {"error": 0, "warning": 1, "info": 2, "mapped": 3}
        items = [i for i in sorted(self.items, key=lambda i: order[i["level"]])
                 if self.show_mapped.isChecked() or i["level"] != "mapped"]
        self.table.setRowCount(len(items))
        for r, i in enumerate(items):
            for c, v in enumerate((i["level"], i["field"], i["message"])):
                it = _item(v)
                if c == 0:
                    it.setForeground(QColor(LEVEL_COLORS[i["level"]]))
                self.table.setItem(r, c, it)
        self.table.resizeRowsToContents()

    def check_host(self):
        self.status.setText(f"starting the TF interpreter on {self.state.profile.name} …")
        run_async(self.state.executor().tf_check, self.state.config(), on_done=self._host_done,
                  on_error=lambda t: (self.status.setText("TF environment check failed"),
                                      error_box(self, "TF environment", t)))

    def _host_done(self, result):
        info = result.get("tensorflow_environment") or {}
        if info.get("error"):
            self.status.setText("TF environment not usable")
            error_box(self, "TF environment", info["error"])
        else:
            text = (f"TensorFlow {info.get('tensorflow')} · Python {info.get('python')} · GPUs: "
                    f"{', '.join(info.get('gpus') or []) or 'none'}")
            if info.get("reference_code"):
                text += f" · reference code: {info['reference_code']}"
            build, frozen = info.get("search_network_build") or {}, info.get("backbone_freeze") or {}
            if build:
                text += " · 2D supernet builds" if build.get("ok") else f" · 2D supernet FAILS: {build.get('error')}"
            if "search" in frozen and "train" in frozen:
                ok = all(frozen[s]["trainable"] == frozen[s]["trainable_cell"] for s in ("search", "train"))
                text += " · only cells trainable" if ok else " · WARNING: backbone not frozen (freeze_u_net)"
            self.status.setText(text)


# ============================================================================================ cost
class CostPage(Page):
    title = "Cost estimate"
    COLS = ["variant", "stage", "batch", "input", "est. peak GPU MB", "activations MB", "params (M)", "trainable (M)",
            "GFLOP / batch", "measured peak MB", "s / iteration", "fits GPU"]

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.gpu_mb: float | None = None
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.est_btn = QPushButton("Estimate (analytic, no GPU needed)")
        self.probe_btn = QPushButton("Measure on GPU (probe)")
        self.gpu_btn = QPushButton("Check execution host")
        self.est_btn.clicked.connect(lambda: self.estimate(False))
        self.probe_btn.clicked.connect(lambda: self.estimate(True))
        self.gpu_btn.clicked.connect(self.doctor)
        for b in (self.est_btn, self.probe_btn, self.gpu_btn):
            row.addWidget(b)
        self.status = QLabel()
        row.addWidget(self.status, 1)
        lay.addLayout(row)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self._details)
        lay.addWidget(self.table, 3)
        self.skips = QTableWidget(0, 6)
        self.skips.setHorizontalHeaderLabels(["skip", "method", "skip ch", "inner maps", "cell params", "feature map"])
        self.skips.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(QLabel("Per-skip breakdown of the selected row"))
        lay.addWidget(self.skips, 2)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMaximumHeight(110)
        lay.addWidget(self.notes)
        self.rows: list[dict] = []

    def doctor(self):
        self.status.setText("querying execution host …")
        run_async(self.state.executor().doctor, on_done=self._doctor_done, on_error=lambda t: error_box(self, "Host check failed", t))

    def _doctor_done(self, info):
        gpus = info.get("gpus") or []
        if gpus:
            self.gpu_mb = min(g["total_mb"] for g in gpus)
            self.status.setText(" · ".join(f"GPU{g['index']}: {g['name']} ({g['free_mb']:.0f}/{g['total_mb']:.0f} MB free)" for g in gpus))
        else:
            self.gpu_mb = None
            self.status.setText(f"no CUDA GPU on {self.state.profile.name} (torch {info.get('torch')})")

    def estimate(self, probe: bool):
        errors = self.state.validation_errors()
        if errors:
            error_box(self, "Invalid configuration", "\n".join(errors))
            return
        insp = self.state.inspection or {}
        self.status.setText("measuring on GPU …" if probe else "estimating …")
        self.est_btn.setEnabled(False)
        self.probe_btn.setEnabled(False)
        run_async(self.state.executor().estimate, self.state.config(), probe, insp.get("in_channels", 1),
                  insp.get("num_classes", 2), on_done=self._done, on_error=self._failed)

    def _failed(self, text):
        self.est_btn.setEnabled(True)
        self.probe_btn.setEnabled(True)
        self.status.setText("estimation failed")
        error_box(self, "Estimation failed", text)

    def _done(self, rows):
        self.est_btn.setEnabled(True)
        self.probe_btn.setEnabled(True)
        self.rows = rows
        self.status.setText(f"{len(rows)} stage estimates")
        self.table.setRowCount(len(rows))
        for r, e in enumerate(rows):
            m = e.get("measured") or {}
            peak = m.get("peak_reserved_mb") if m.get("ok") else None
            ref = peak or e["peak_mb"]
            gpu = self.gpu_mb or m.get("total_memory_mb")
            fits = "" if not gpu else ("yes" if ref < gpu * 0.95 else "NO")
            vals = [e["variant"], e["stage"], e["batch_size"], "x".join(map(str, e["input_shape"][2:])), f"{e['peak_mb']:.0f}",
                    f"{e['activation_mb']:.0f}", f"{e['params_total'] / 1e6:.2f}", f"{e['params_trainable'] / 1e6:.3f}",
                    f"{e['flops_forward'] / 1e9:.1f}", "" if peak is None else f"{peak:.0f}",
                    "" if not m.get("ok") else f"{m['seconds_per_iteration']:.3f}", fits or (m.get("error", "") if m else "")]
            for c, v in enumerate(vals):
                it = _item(v, c >= 2)
                if c == len(vals) - 1 and fits == "NO":
                    it.setForeground(Qt.red)
                self.table.setItem(r, c, it)
        notes = sorted({n for e in rows for n in e.get("notes", [])})
        self.notes.setPlainText("\n".join(notes) or "Estimates are approximate; use the GPU probe to calibrate.")
        if rows:
            self.table.selectRow(0)

    def _details(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        e = self.rows[rows[0].row()]
        self.skips.setRowCount(len(e["per_skip"]))
        for r, s in enumerate(e["per_skip"]):
            vals = [s["index"], METHOD_LABELS.get(s["method"], s["method"]), s["skip_channels"],
                    s["inner_channels"] or "", f"{s['params']:,}", "x".join(map(str, s["spatial"]))]
            for c, v in enumerate(vals):
                self.skips.setItem(r, c, _item(v, c != 1))


# ============================================================================================ run
class _EventBridge(QObject):
    event = Signal(dict)
    finished = Signal()


class RunPage(Page):
    title = "Run & monitor"

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.handle: RunHandle | None = None
        self.registry = RunRegistry()
        self._stop_follow = threading.Event()
        self.bridge = _EventBridge()
        self.bridge.event.connect(self.on_event)
        self.bridge.finished.connect(self._follow_finished)
        self.curves: dict = {}
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.start_btn = QPushButton("Start study")
        self.stop_btn = QPushButton("Stop (graceful)")
        self.kill_btn = QPushButton("Kill")
        self.attach_btn = QPushButton("Attach to run …")
        self.fetch_btn = QPushButton("Fetch results")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(lambda: self.cancel(False))
        self.kill_btn.clicked.connect(lambda: self.cancel(True))
        self.attach_btn.clicked.connect(self.attach)
        self.fetch_btn.clicked.connect(self.fetch)
        for b in (self.start_btn, self.stop_btn, self.kill_btn, self.attach_btn, self.fetch_btn):
            row.addWidget(b)
        lay.addLayout(row)
        self.status = QLabel("No run attached.")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.progress = QProgressBar()
        lay.addWidget(self.progress)
        split = QSplitter(Qt.Vertical)
        top = QSplitter(Qt.Horizontal)
        if pg is not None:
            self.loss_plot = pg.PlotWidget(title="loss (current stage)")
            self.loss_plot.addLegend()
            self.dice_plot = pg.PlotWidget(title="validation Dice")
            self.ops_plot = pg.PlotWidget(title="active operations (search)")
            for p in (self.loss_plot, self.dice_plot, self.ops_plot):
                p.showGrid(x=True, y=True, alpha=0.3)
                p.setLabel("bottom", "epoch")
                top.addWidget(p)
        else:
            top.addWidget(QLabel("Install pyqtgraph for live plots"))
        split.addWidget(top)
        mid = QSplitter(Qt.Horizontal)
        self.heat = Heatmap()
        self.mask = Heatmap()
        self.geno = GenotypeView()
        for w in (self.heat, self.mask, self.geno):
            mid.addWidget(w)
        split.addWidget(mid)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        split.addWidget(self.log)
        split.setSizes([260, 260, 160])
        lay.addWidget(split, 1)
        self._buttons(False)

    def _buttons(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.kill_btn.setEnabled(running)
        self.fetch_btn.setEnabled(self.handle is not None)

    # ------------------------------------------------------------------ actions
    def start(self):
        errors = self.state.validation_errors()
        if errors:
            error_box(self, "Invalid configuration", "\n".join(errors))
            return
        cfg = self.state.config()
        from iacstudio.experimental import experimental_usage

        exp = experimental_usage(cfg)
        if exp and QMessageBox.question(self, "Experimental methods", "\n".join(exp) + "\n\nStart the study anyway?") \
                != QMessageBox.Yes:
            return
        if cfg.backend.engine == "tensorflow":
            from iacstudio.tf_bridge.plan import build_plan

            plan = build_plan(cfg)
            if plan.errors:
                error_box(self, "TensorFlow backend", "The study cannot run on the TensorFlow backend:\n\n" +
                          "\n".join(f"{i.field}: {i.message}" for i in plan.errors))
                return
        if not cfg.variants:
            if QMessageBox.question(self, "No variants", "The study has no variants; only the reference U-Net will be "
                                    "trained/evaluated. Continue?") != QMessageBox.Yes:
                return
        default = f"{cfg.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        name, ok = QInputDialog.getText(self, "Start study", f"Run name (directory under {self.state.profile.workdir})",
                                        text=default)
        if not ok or not name:
            return
        self.status.setText(f"submitting to {self.state.profile.name} …")
        self.start_btn.setEnabled(False)
        run_async(self.state.executor().submit, cfg, name, on_done=self._submitted,
                  on_error=lambda t: (self._buttons(False), error_box(self, "Submission failed", t)))

    def _submitted(self, handle: RunHandle):
        self.registry.add(handle)
        self._attach(handle)

    def attach(self):
        runs = [r for r in self.registry.all() if any(p.name == r.executor for p in self.state.profiles)]
        if not runs:
            QMessageBox.information(self, "Attach", "No submitted runs are recorded.")
            return
        labels = [f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(r.submitted))}  {r.executor}:{r.output_dir}" for r in runs[::-1]]
        label, ok = QInputDialog.getItem(self, "Attach to run", "Run", labels, 0, False)
        if ok:
            handle = runs[::-1][labels.index(label)]
            self.state.set_profile(handle.executor)
            self._attach(handle)

    def _attach(self, handle: RunHandle):
        self._stop_follow.set()
        self._stop_follow = threading.Event()
        self.handle = handle
        self.curves = {}
        self.log.clear()
        if pg is not None:
            for p in (self.loss_plot, self.dice_plot, self.ops_plot):
                p.clear()
        self.status.setText(f"Run {handle.output_dir} on {handle.executor} (pid {handle.pid})")
        self._buttons(True)
        executor = self.state.executor()
        stop = self._stop_follow

        def follow():
            try:
                executor.follow(handle, self.bridge.event.emit, stop.is_set)
            except Exception as exc:  # pragma: no cover
                self.bridge.event.emit({"type": "error", "message": f"event stream: {exc}"})
            self.bridge.finished.emit()

        threading.Thread(target=follow, daemon=True).start()

    def _follow_finished(self):
        self._buttons(False)

    def cancel(self, force: bool):
        if not self.handle:
            return
        if force and QMessageBox.question(self, "Kill", "Terminate the study process immediately?") != QMessageBox.Yes:
            return
        run_async(self.state.executor().cancel, self.handle, force,
                  on_done=lambda _: self.log.appendPlainText("stop requested (the study stops at the next step; "
                                                             "checkpoints are kept and the run can be resumed)"),
                  on_error=lambda t: error_box(self, "Cancel failed", t))

    def fetch(self):
        if not self.handle:
            return
        dest = QFileDialog.getExistingDirectory(self, "Copy results to (checkpoints are skipped)")
        if not dest:
            return
        target = Path(dest) / Path(self.handle.output_dir.rstrip("/")).name
        run_async(self.state.executor().fetch, self.handle, target, on_done=lambda p: self.window().show_results(Path(p)),
                  on_error=lambda t: error_box(self, "Fetch failed", t))

    # ------------------------------------------------------------------ events
    def on_event(self, ev: dict):
        t = ev.get("type")
        ctx = "/".join(str(ev[k]) for k in ("variant", "seed", "stage") if ev.get(k) is not None)
        if t == "epoch":
            self._epoch(ev, ctx)
        elif t == "prune":
            self.mask.set_data(ev.get("alpha_mask"), [f"e{i}" for i in range(len(ev.get("alpha_mask") or []))],
                               list(DEFAULT_PRIMITIVES), f"pruning mask · {ev.get('group')}")
            if ev.get("shapley") is not None:
                vals = ev["shapley"]
                self.heat.set_data(vals, [f"e{i}" for i in range(len(vals))], list(DEFAULT_PRIMITIVES),
                                   f"Shapley values · {ev.get('group')} · epoch {ev.get('epoch')}")
                if pg is not None:
                    item, xs, ys = self._curve(self.ops_plot, (ctx, ev.get("group"), "ops"), ev.get("group"), "#00695c")
                    xs.append(ev.get("epoch"))
                    ys.append(ev.get("active_ops"))
                    item.setData(xs, ys)
            self.log.appendPlainText(f"[{ctx}] epoch {ev.get('epoch')}: active ops {ev.get('active_ops')}")
        elif t == "eval_case":
            self.progress.setMaximum(ev.get("total", 1))
            self.progress.setValue(ev.get("index", 0))
            self.progress.setFormat(f"evaluating {ctx}: %v/%m cases")
        elif t == "search_config":
            self.progress.setMaximum(max(ev.get("budgets", {"": 1}).values()))
        elif t == "stage_start":
            self._reset_plots(ops=ev.get("stage") == "search")
            self.status.setText(f"running: {ctx}")
            self.log.appendPlainText(f"── {ctx} started")
            if ev.get("stage") == "train":
                self.progress.setMaximum(self.state.data.get("train", {}).get("epochs", 100))
            elif ev.get("stage") == "reference":
                self.progress.setMaximum(self.state.data.get("reference", {}).get("epochs", 200))
        elif t == "genotypes":
            first = next((g for g in ev.get("genotypes", {}).values() if g), None)
            self.geno.set_genotype(first, f"{ev.get('variant')} (seed {ev.get('seed')})")
        elif t == "study_end":
            self.status.setText(f"study {ev.get('status')} after {ev.get('seconds', 0) / 60:.1f} min")
            self.log.appendPlainText(f"== study {ev.get('status')}")
            self._buttons(False)
        elif t == "error":
            self.log.appendPlainText(f"ERROR: {ev.get('message')}")
            self.status.setText(f"error: {ev.get('message')}")
        elif t == "log":
            self.log.appendPlainText(f"[{ctx}] {ev.get('message')}")
        elif t in ("variant_end", "stage_end", "eval_summary", "study_start"):
            short = {k: v for k, v in ev.items() if k not in ("time", "type", "results", "result", "summary")}
            extra = ""
            if t == "eval_summary":
                s = ev.get("summary", {})
                extra = f" Dice {s.get('dice', {}).get('mean')}  HD95 {s.get('hd95', {}).get('mean') if s.get('hd95') else '-'}"
            self.log.appendPlainText(f"[{ctx}] {t} {json.dumps(short)[:300]}{extra}")

    def _reset_plots(self, ops: bool) -> None:
        """Show one stage at a time (the log keeps the full history)."""
        if pg is None:
            return
        plots = [self.loss_plot, self.dice_plot] + ([self.ops_plot] if ops else [])
        for plot in plots:
            plot.clear()
        self.curves = {k: v for k, v in self.curves.items() if not ops and k[-1] == "ops"}

    def _curve(self, plot, key, name, color):
        if key not in self.curves:
            self.curves[key] = (plot.plot([], [], name=name, pen=pg.mkPen(color, width=2), symbol="o", symbolSize=4), [], [])
        return self.curves[key]

    def _epoch(self, ev, ctx):
        epoch = ev.get("epoch", 0)
        self.progress.setValue(min(epoch, self.progress.maximum()))
        self.progress.setFormat(f"{ctx}: epoch %v / %m")
        if pg is not None:
            for plot, key, color in ((self.loss_plot, "train_loss", "#1565c0"), (self.loss_plot, "val_loss", "#c62828"),
                                     (self.dice_plot, "val_dice", "#2e7d32")):
                if ev.get(key) is not None:
                    item, xs, ys = self._curve(plot, (ctx, key), key.replace("_", " "), color)
                    xs.append(epoch)
                    ys.append(ev[key])
                    item.setData(xs, ys)
        groups = ev.get("groups") or {}
        for g, info in groups.items():
            if pg is not None and info.get("active_ops") is not None:
                item, xs, ys = self._curve(self.ops_plot, (ctx, g, "ops"), g, "#6a1b9a")
                xs.append(epoch)
                ys.append(info.get("active_ops"))
                item.setData(xs, ys)
            imp = info.get("normalized_importance")
            if imp and info.get("method") != "iac_shapley":  # Shapley searches show their Shapley values instead
                self.heat.set_data(imp, [f"e{i}" for i in range(len(imp))], list(DEFAULT_PRIMITIVES),
                                   f"α·β importance · {g} · epoch {epoch}")
            self.geno.set_genotype(info.get("genotype"), f"{ctx}:{g} · epoch {epoch}")
        msg = f"[{ctx}] epoch {epoch} train_loss={ev.get('train_loss', float('nan')):.4f}"
        if ev.get("val_loss") is not None:
            msg += f" val_loss={ev['val_loss']:.4f} val_dice={ev.get('val_dice') or float('nan'):.4f}"
        if ev.get("peak_memory_mb"):
            msg += f" peak_mem={ev['peak_memory_mb']:.0f}MB"
        self.log.appendPlainText(msg + f" ({ev.get('time_s', 0):.1f}s)")


# ============================================================================================ results
class ResultsPage(Page):
    title = "Results"
    COLS = ["variant", "backend", "seeds", "Dice (mean ± sd over seeds)", "HD95", "search epochs", "search time (min)",
            "ΔDice vs ref [95% CI]", "ΔHD95 vs ref [95% CI]"]
    CMP_COLS = ["variant", "Dice [A]", "Dice [B]", "ΔDice B−A [95% CI]", "HD95 [A]", "HD95 [B]", "ΔHD95 B−A [95% CI]",
                "common patients"]

    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.folder: Path | None = None
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        b = QPushButton("Open study folder …")
        b.clicked.connect(self._open)
        row.addWidget(b)
        self.cmp_btn = QPushButton("Compare with …")
        self.cmp_btn.setToolTip("Second study folder (e.g. the same study run on the other backend): paired "
                                "patient-level differences on the common test patients.")
        self.cmp_btn.clicked.connect(self._compare)
        self.cmp_btn.setEnabled(False)
        row.addWidget(self.cmp_btn)
        self.label = QLabel("Open a study output folder (local, or fetched from the execution host).")
        row.addWidget(self.label, 1)
        lay.addLayout(row)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self._show_genotype)
        lay.addWidget(self.table, 2)
        self.cmp_label = QLabel()
        self.cmp_label.setWordWrap(True)
        lay.addWidget(self.cmp_label)
        self.cmp_table = QTableWidget(0, len(self.CMP_COLS))
        self.cmp_table.setHorizontalHeaderLabels(self.CMP_COLS)
        self.cmp_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.cmp_table.setVisible(False)
        lay.addWidget(self.cmp_table, 1)
        self.geno = GenotypeView()
        lay.addWidget(self.geno, 2)
        self.summary: dict = {}

    def _open(self):
        d = QFileDialog.getExistingDirectory(self, "Study output folder")
        if d:
            self.load(Path(d))

    def load(self, folder: Path):
        path = folder / "summary.json"
        if not path.exists():
            error_box(self, "Results", f"{path} does not exist (the study may still be running).")
            return
        self.folder = folder
        self.summary = json.loads(path.read_text())
        backend = self.summary.get("backend", "pytorch")
        self.label.setText(f"{folder}  ·  backend: {backend}" + ("  (results of the TensorFlow reference implementation)"
                                                                  if backend == "tensorflow" else ""))
        self.cmp_btn.setEnabled(True)
        self.cmp_table.setVisible(False)
        self.cmp_label.setText("")
        agg = self.summary.get("aggregate", {})
        paired = self.summary.get("paired_vs_reference", {})
        self.table.setRowCount(len(agg))

        def ms(d, scale=1.0, fmt="{:.4f}"):
            if not d:
                return ""
            return f"{fmt.format(d['mean'] * scale)} ± {fmt.format(d['std'] * scale)}" if d["n"] > 1 else fmt.format(d["mean"] * scale)

        def delta(d, fmt="{:+.4f}"):
            if not d or d.get("mean_delta") is None:
                return ""
            lo, hi = d["ci95"]
            return f"{fmt.format(d['mean_delta'])} [{fmt.format(lo)}, {fmt.format(hi)}]"

        for r, (name, a) in enumerate(agg.items()):
            p = paired.get(name, {})
            backends = {r.get("backend", backend) for r in self.summary.get("rows", []) if r["variant"] == name}
            vals = [name, ", ".join(sorted(backends)) or backend, (a.get("dice") or {}).get("n", ""), ms(a.get("dice")),
                    ms(a.get("hd95"), fmt="{:.2f}"),
                    ms(a.get("search_epochs"), fmt="{:.0f}"), ms(a.get("search_time_s"), 1 / 60, "{:.1f}"),
                    delta(p.get("dice")), delta(p.get("hd95"), "{:+.2f}")]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, _item(v, c > 1))

    def _compare(self):
        if self.folder is None:
            return
        d = QFileDialog.getExistingDirectory(self, "Study folder to compare with")
        if d:
            self.compare_with(Path(d))

    def compare_with(self, other: Path):
        from iacstudio.compare import compare_studies

        try:
            res = compare_studies([self.folder, other])
        except Exception as exc:  # noqa: BLE001
            error_box(self, "Compare", f"{type(exc).__name__}: {exc}")
            return
        a, b = res["studies"]
        self.cmp_label.setText(f"<b>A</b> = {a['folder']} ({a['backend']}) · <b>B</b> = {b['folder']} ({b['backend']}). "
                               "Δ = paired patient-level difference B − A on the patients present in both studies "
                               "(per-patient means over seeds, bootstrap 95% CI).")

        def m(d, f="{:.4f}"):
            return "" if not d or d.get("mean") is None else f.format(d["mean"])

        def delta(d, f="{:+.4f}"):
            if not d or d.get("mean_delta") is None:
                return ""
            lo, hi = d["ci95"]
            return f"{f.format(d['mean_delta'])} [{f.format(lo)}, {f.format(hi)}]"

        rows = [r for r in res["rows"] if all(x is not None for x in r["by_study"])]
        self.cmp_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            sa, sb = r["by_study"]
            pv = sb.get("paired_vs_first") or {}
            vals = [r["variant"], m(sa["dice"]), m(sb["dice"]), delta(pv.get("dice")), m(sa["hd95"], "{:.2f}"),
                    m(sb["hd95"], "{:.2f}"), delta(pv.get("hd95"), "{:+.2f}"), (pv.get("dice") or {}).get("n", "")]
            for c, v in enumerate(vals):
                self.cmp_table.setItem(i, c, _item(v, c > 0))
        self.cmp_table.setVisible(True)

    def _show_genotype(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        name = self.table.item(rows[0].row(), 0).text()
        for r in self.summary.get("rows", []):
            if r["variant"] == name and r.get("genotype"):
                self.geno.set_genotype(r["genotype"], f"{name} (seed {r.get('seed')}, skip 0)")
                return
        self.geno.set_genotype(None)
