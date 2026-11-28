"""Application state shared by all pages and helpers for background work."""

from __future__ import annotations

import traceback
from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from iacstudio.config import StudyConfig
from iacstudio.executors import ExecutorProfile, load_profiles, make_executor


class StudyState(QObject):
    """Holds the study configuration as a plain dict (edited by forms) plus derived information."""

    changed = Signal()  # configuration edited
    reloaded = Signal()  # a new configuration was loaded (forms must refresh)
    inspected = Signal(dict)  # skip connections / dataset info from the execution host
    executor_changed = Signal()
    experimental_changed = Signal()

    def __init__(self):
        super().__init__()
        self.data: dict = StudyConfig().model_dump(mode="json")
        self.path: Path | None = None
        self.inspection: dict | None = None
        self.profiles: list[ExecutorProfile] = load_profiles()
        self.profile: ExecutorProfile = self.profiles[0]
        self.dirty = False
        from iacstudio.experimental import experimental_enabled

        self.experimental = experimental_enabled()  # show IAC-LTH and other not yet peer-reviewed methods

    def set_experimental(self, value: bool) -> None:
        from iacstudio.experimental import set_experimental_enabled

        self.experimental = bool(value)
        set_experimental_enabled(self.experimental)
        self.experimental_changed.emit()

    # ------------------------------------------------------------------ config
    def section(self, *keys) -> dict:
        d = self.data
        for k in keys:
            d = d.setdefault(k, {})
        return d

    def config(self) -> StudyConfig:
        return StudyConfig.model_validate(self.data)

    def validation_errors(self) -> list[str]:
        try:
            self.config()
            return []
        except ValidationError as exc:
            return [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]

    def load(self, path: str | Path) -> None:
        cfg = StudyConfig.load(path)
        self.set_config(cfg)
        self.path = Path(path)
        self.dirty = False

    def set_config(self, cfg: StudyConfig) -> None:
        self.data = cfg.model_dump(mode="json")
        self.inspection = None
        self.dirty = True
        self.reloaded.emit()
        self.changed.emit()

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.path)
        self.config().save(path)
        self.path = path
        self.dirty = False
        return path

    def mark_changed(self) -> None:
        self.dirty = True
        self.changed.emit()

    # ------------------------------------------------------------------ executor
    def executor(self):
        return make_executor(self.profile)

    def set_profile(self, name: str) -> None:
        for p in self.profiles:
            if p.name == name:
                self.profile = p
                self.executor_changed.emit()
                return


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, fn, args, kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()

    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # report to the GUI thread
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=3)}")
            return
        self.signals.done.emit(result)


_KEEP: set = set()


def run_async(fn, *args, on_done=None, on_error=None, **kwargs) -> None:
    """Run ``fn`` in the global thread pool; callbacks are invoked in the GUI thread."""
    task = _Task(fn, args, kwargs)
    _KEEP.add(task.signals)

    def finish(*_):
        _KEEP.discard(task.signals)

    if on_done:
        task.signals.done.connect(on_done)
    if on_error:
        task.signals.failed.connect(on_error)
    task.signals.done.connect(finish)
    task.signals.failed.connect(finish)
    QThreadPool.globalInstance().start(task)
