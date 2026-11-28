"""Main window and application entry point (``iacstudio-gui``)."""

from __future__ import annotations

import sys
from importlib import resources
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QVBoxLayout,
)

import iacstudio
from iacstudio.config import StudyConfig
from iacstudio.executors import ExecutorProfile, make_executor, save_profiles
from iacstudio.gui.pages import (
    BackendPage,
    CostPage,
    HyperparamsPage,
    ModelPage,
    ResultsPage,
    RunPage,
    StudyPage,
    VariantsPage,
    error_box,
)
from iacstudio.gui.state import StudyState, run_async


class ExecutorDialog(QDialog):
    """Edit execution profiles (local machine, SSH GPU servers)."""

    def __init__(self, state: StudyState, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Execution hosts")
        self.resize(760, 460)
        self.state = state
        self.profiles = [ExecutorProfile(**p.to_dict()) for p in state.profiles]
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._load)
        left.addWidget(self.list)
        add = QPushButton("Add SSH host")
        add.clicked.connect(self._add)
        rm = QPushButton("Remove")
        rm.clicked.connect(self._remove)
        left.addWidget(add)
        left.addWidget(rm)
        lay.addLayout(left, 1)
        right = QVBoxLayout()
        form = QFormLayout()
        self.name = QLineEdit()
        self.kind = QComboBox()
        self.kind.addItems(["local", "ssh"])
        self.host = QLineEdit()
        self.host.setPlaceholderText("alias from ~/.ssh/config or user@server")
        self.port = QSpinBox()
        self.port.setRange(0, 65535)
        self.port.setSpecialValueText("default")
        self.identity = QLineEdit()
        self.identity.setPlaceholderText("optional, e.g. ~/.ssh/id_ed25519")
        self.python = QLineEdit()
        self.python.setPlaceholderText("python3 | /path/venv/bin/python | conda run -n iacstudio python")
        self.workdir = QLineEdit()
        self.env = QPlainTextEdit()
        self.env.setPlaceholderText("KEY=VALUE per line, e.g. CUDA_VISIBLE_DEVICES=0")
        self.env.setMaximumHeight(70)
        self.opts = QLineEdit()
        self.opts.setPlaceholderText("extra ssh options, e.g. -J jumphost")
        for label, w in (("Name", self.name), ("Kind", self.kind), ("Host", self.host), ("Port", self.port),
                         ("Identity file", self.identity), ("Python on host", self.python), ("Work directory", self.workdir),
                         ("Environment", self.env), ("SSH options", self.opts)):
            form.addRow(label, w)
        right.addLayout(form)
        self.test_btn = QPushButton("Test connection")
        self.test_btn.clicked.connect(self._test)
        self.setup_btn = QPushButton("Set up host …")
        self.setup_btn.setToolTip("Install IAC Studio (and optionally the TensorFlow backend) on this host with pinned versions")
        self.setup_btn.clicked.connect(self._setup)
        tests = QHBoxLayout()
        tests.addWidget(self.test_btn)
        tests.addWidget(self.setup_btn)
        right.addLayout(tests)
        self.result = QLabel()
        self.result.setWordWrap(True)
        right.addWidget(self.result, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        right.addWidget(buttons)
        lay.addLayout(right, 2)
        self._row = -1
        self._refresh_list()

    def _refresh_list(self):
        self.list.clear()
        for p in self.profiles:
            self.list.addItem(f"{p.name} ({p.kind})")
        self.list.setCurrentRow(0)

    def _store(self):
        if not 0 <= self._row < len(self.profiles):
            return
        p = self.profiles[self._row]
        p.name = self.name.text().strip() or p.name
        p.kind = self.kind.currentText() if p.name != "local" else "local"
        p.host = self.host.text().strip()
        p.port = self.port.value() or None
        p.identity_file = self.identity.text().strip() or None
        p.python = self.python.text().strip()
        p.workdir = self.workdir.text().strip() or "~/iacstudio-runs"
        p.env = dict(line.split("=", 1) for line in self.env.toPlainText().splitlines() if "=" in line)
        p.ssh_options = self.opts.text().split()

    def _load(self, row):
        self._store()
        self._row = row
        if not 0 <= row < len(self.profiles):
            return
        p = self.profiles[row]
        self.name.setText(p.name)
        self.name.setEnabled(p.name != "local")
        self.kind.setCurrentText(p.kind)
        self.kind.setEnabled(p.name != "local")
        self.host.setText(p.host)
        self.port.setValue(p.port or 0)
        self.identity.setText(p.identity_file or "")
        self.python.setText(p.python)
        self.workdir.setText(p.workdir)
        self.env.setPlainText("\n".join(f"{k}={v}" for k, v in p.env.items()))
        self.opts.setText(" ".join(p.ssh_options))
        self.result.clear()

    def _add(self):
        self._store()
        self.profiles.append(ExecutorProfile(name=f"gpu-server-{len(self.profiles)}", kind="ssh", python="python3"))
        self._refresh_list()
        self.list.setCurrentRow(len(self.profiles) - 1)

    def _remove(self):
        if self._row > 0:
            del self.profiles[self._row]
            self._row = -1
            self._refresh_list()

    def _test(self):
        self._store()
        prof = self.profiles[self._row]
        self.result.setText("connecting …")

        def done(info):
            gpus = info.get("gpus") or []
            text = f"OK · iacstudio {info.get('iacstudio')} · torch {info.get('torch')} · CUDA {info.get('cuda_version')}<br>"
            text += "<br>".join(f"GPU{g['index']}: {g['name']}, {g['free_mb']:.0f} / {g['total_mb']:.0f} MB free" for g in gpus) or "no CUDA GPU"
            missing = [k for k, v in (info.get("optional_packages") or {}).items() if v is None]
            if missing:
                text += f"<br>optional packages not installed: {', '.join(missing)}"
            self.result.setText(text)

        run_async(make_executor(prof).doctor, on_done=done, on_error=lambda t: self.result.setText("failed: " + t[:600]))

    def _setup(self):
        self._store()
        save_profiles(self.profiles)  # the setup stores the new interpreter in the saved profile
        prof = self.profiles[self._row]
        SetupHostDialog(prof, self).exec()
        from iacstudio.executors import load_profiles

        saved = {p.name: p for p in load_profiles()}
        if prof.name in saved:
            prof.python = saved[prof.name].python
            self.python.setText(prof.python)

    def _accept(self):
        self._store()
        names = [p.name for p in self.profiles]
        if len(names) != len(set(names)):
            QMessageBox.warning(self, "Execution hosts", "Profile names must be unique.")
            return
        save_profiles(self.profiles)
        self.state.profiles = self.profiles
        self.state.set_profile(self.state.profile.name if self.state.profile.name in names else "local")
        self.accept()


class _LineBridge(QObject):
    line = Signal(str)
    done = Signal(int)


class SetupHostDialog(QDialog):
    """Prepare an execution host with scripts/setup_host.sh: shows the plan first, installs after confirmation."""

    def __init__(self, profile: ExecutorProfile, parent=None):
        super().__init__(parent)
        self.profile = profile
        self.setWindowTitle(f"Set up host · {profile.name}")
        self.resize(900, 560)
        lay = QVBoxLayout(self)
        info = QLabel("Creates the conda environment <b>iacstudio</b> with pinned versions on this host (and, optionally, "
                      "the TensorFlow backend: environment <b>iac-tf</b>; the reference code is bundled), writes the "
                      "site configuration and runs the checks. Downloads several GB; nothing is changed outside the new "
                      "environments and the site configuration. The plan is shown before anything is installed.")
        info.setWordWrap(True)
        lay.addWidget(info)
        row = QHBoxLayout()
        self.with_tf = QCheckBox("TensorFlow backend (original implementation)")
        self.gui = QCheckBox("desktop application on that host")
        row.addWidget(self.with_tf)
        row.addWidget(self.gui)
        row.addStretch()
        lay.addLayout(row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        lay.addWidget(self.log, 1)
        buttons = QHBoxLayout()
        self.plan_btn = QPushButton("Show plan")
        self.run_btn = QPushButton("Install")
        self.run_btn.setEnabled(False)
        close = QPushButton("Close")
        self.plan_btn.clicked.connect(lambda: self._start(dry=True))
        self.run_btn.clicked.connect(lambda: self._start(dry=False))
        close.clicked.connect(self.accept)
        for b_ in (self.plan_btn, self.run_btn, close):
            buttons.addWidget(b_)
        lay.addLayout(buttons)
        self.bridge = _LineBridge()
        self.bridge.line.connect(self.log.appendPlainText)
        self.bridge.done.connect(self._finished)
        self._dry = True

    def _options(self) -> list[str]:
        return (["--with-tf"] if self.with_tf.isChecked() else []) + (["--gui"] if self.gui.isChecked() else [])

    def _start(self, dry: bool):
        import threading

        from iacstudio.executors.setup import run_setup

        if not dry and QMessageBox.question(self, "Set up host", f"Install on {self.profile.name} as shown in the plan?") \
                != QMessageBox.Yes:
            return
        self._dry = dry
        self.log.clear()
        self.plan_btn.setEnabled(False)
        self.run_btn.setEnabled(False)
        opts = self._options() + (["--dry-run"] if dry else ["--yes"])

        def work():
            try:
                rc = run_setup(make_executor(self.profile), opts, self.bridge.line.emit, update_profile=not dry)
            except Exception as exc:  # noqa: BLE001
                self.bridge.line.emit(f"ERROR: {exc}")
                rc = 1
            self.bridge.done.emit(rc)

        threading.Thread(target=work, daemon=True).start()

    def _finished(self, rc: int):
        self.plan_btn.setEnabled(True)
        self.run_btn.setEnabled(self._dry and rc == 0)
        self.log.appendPlainText(f"\n[{'plan' if self._dry else 'setup'} finished with exit code {rc}]")


class MainWindow(QMainWindow):
    def __init__(self, state: StudyState | None = None):
        super().__init__()
        self.state = state or StudyState()
        self.setWindowTitle("IAC Studio")
        self.resize(1360, 880)
        self.pages = [StudyPage(self.state), ModelPage(self.state), VariantsPage(self.state), HyperparamsPage(self.state),
                      BackendPage(self.state), CostPage(self.state), RunPage(self.state), ResultsPage(self.state)]
        self.nav = QListWidget()
        for i, p in enumerate(self.pages):
            self.nav.addItem(f"{i + 1}. {p.title}")
        self.nav.setMaximumWidth(210)
        self.stack = QStackedWidget()
        for p in self.pages:
            self.stack.addWidget(p)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.nav)
        split.addWidget(self.stack)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)
        self._menus()
        self.state.changed.connect(self._title)
        self.state.executor_changed.connect(self._sync_executor_combo)
        self.nav.setCurrentRow(0)
        self.statusBar().showMessage("New study. Start from File ▸ New from preset, or edit the pages in order.")
        self._title()

    # ------------------------------------------------------------------ menus / toolbar
    def _menus(self):
        mfile = self.menuBar().addMenu("&File")
        presets = mfile.addMenu("New from preset")
        for name in sorted(p.name[:-5] for p in (resources.files("iacstudio") / "presets").iterdir() if p.name.endswith(".yaml")):
            act = QAction(name, self)
            act.triggered.connect(lambda _=False, n=name: self.new_from_preset(n))
            presets.addAction(act)
        for text, key, fn in (("&Open study …", QKeySequence.Open, self.open), ("&Save", QKeySequence.Save, self.save),
                              ("Save &as …", QKeySequence.SaveAs, self.save_as), ("&Quit", QKeySequence.Quit, self.close)):
            act = QAction(text, self)
            act.setShortcut(key)
            act.triggered.connect(fn)
            mfile.addAction(act)
        mset = self.menuBar().addMenu("&Settings")
        act = QAction("Execution hosts …", self)
        act.triggered.connect(self.edit_executors)
        mset.addAction(act)
        self.exp_act = QAction("Show experimental methods (IAC-LTH, preprint)", self)
        self.exp_act.setCheckable(True)
        self.exp_act.setChecked(self.state.experimental)
        self.exp_act.setToolTip("IAC-LTH is described in arXiv:2604.14849 and not yet validated in a peer-reviewed "
                                "publication; it is hidden in the variant editor unless this option is on.")
        self.exp_act.toggled.connect(self.state.set_experimental)
        mset.addAction(self.exp_act)
        mhelp = self.menuBar().addMenu("&Help")
        about = QAction("About", self)
        about.triggered.connect(self.about)
        mhelp.addAction(about)

        tb = QToolBar("main")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addWidget(QLabel(" Execution host: "))
        self.exec_combo = QComboBox()
        self.exec_combo.currentTextChanged.connect(lambda n: n and self.state.set_profile(n))
        tb.addWidget(self.exec_combo)
        manage = QAction("Manage …", self)
        manage.triggered.connect(self.edit_executors)
        tb.addAction(manage)
        tb.addSeparator()
        validate = QAction("Validate configuration", self)
        validate.triggered.connect(self.validate)
        tb.addAction(validate)
        yaml_act = QAction("Show YAML", self)
        yaml_act.triggered.connect(self.show_yaml)
        tb.addAction(yaml_act)
        self._sync_executor_combo()

    def _sync_executor_combo(self):
        self.exec_combo.blockSignals(True)
        self.exec_combo.clear()
        self.exec_combo.addItems([p.name for p in self.state.profiles])
        self.exec_combo.setCurrentText(self.state.profile.name)
        self.exec_combo.blockSignals(False)

    def _title(self):
        name = self.state.path.name if self.state.path else "untitled"
        self.setWindowTitle(f"IAC Studio - {name}{' *' if self.state.dirty else ''}")

    # ------------------------------------------------------------------ actions
    def _confirm_discard(self) -> bool:
        if not self.state.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", "Discard unsaved changes?", QMessageBox.Discard | QMessageBox.Cancel)
        return r == QMessageBox.Discard

    def new_from_preset(self, name: str):
        if not self._confirm_discard():
            return
        cfg = StudyConfig.load(resources.files("iacstudio") / "presets" / f"{name}.yaml")
        self.state.path = None
        self.state.set_config(cfg)
        self.statusBar().showMessage(f"Loaded preset {name}. Next: check dataset paths, then Model ▸ Inspect.")
        self._title()

    def open(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open study", "", "Study (*.yaml *.yml)")
        if path:
            try:
                self.state.load(path)
            except Exception as exc:
                error_box(self, "Open failed", str(exc))
            self._title()

    def save(self) -> bool:
        if not self.state.path:
            return self.save_as()
        return self._save(self.state.path)

    def save_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save study", f"{self.state.data.get('name', 'study')}.yaml",
                                              "Study (*.yaml)")
        return bool(path) and self._save(Path(path))

    def _save(self, path) -> bool:
        errors = self.state.validation_errors()
        if errors:
            error_box(self, "Invalid configuration", "Fix these fields before saving:\n" + "\n".join(errors))
            return False
        self.state.save(path)
        self._title()
        self.statusBar().showMessage(f"Saved {path}", 5000)
        return True

    def validate(self):
        errors = self.state.validation_errors()
        if errors:
            error_box(self, "Invalid configuration", "\n".join(errors))
        else:
            n = len(self.state.data.get("variants", []))
            QMessageBox.information(self, "Configuration", f"Configuration is valid ({n} variant(s)).")

    def show_yaml(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Study configuration (YAML)")
        dlg.resize(720, 760)
        lay = QVBoxLayout(dlg)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        try:
            text.setPlainText(self.state.config().dump_yaml())
        except Exception as exc:
            text.setPlainText(f"# configuration is not valid yet:\n# {exc}")
        lay.addWidget(text)
        dlg.exec()

    def edit_executors(self):
        ExecutorDialog(self.state, self).exec()
        self._sync_executor_combo()

    def show_results(self, folder: Path):
        page = self.pages[-1]
        page.load(folder)
        self.nav.setCurrentRow(len(self.pages) - 1)

    def about(self):
        QMessageBox.about(self, "IAC Studio",
                          f"<b>IAC Studio</b> {iacstudio.__version__}<br>Search and train Implantable Adaptive Cells "
                          "(IAC, IAC-LTH) in the skip connections of pretrained U-Net / nnU-Net models.<br>"
                          "License: MIT.")

    def closeEvent(self, ev):
        if self._confirm_discard():
            ev.accept()
        else:
            ev.ignore()


def main(argv=None) -> int:
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("IAC Studio")
    win = MainWindow()
    args = (argv if argv is not None else sys.argv)[1:]
    if args and Path(args[0]).exists():
        win.state.load(args[0])
        win._title()
    win.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
