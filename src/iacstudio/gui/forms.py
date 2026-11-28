"""Forms generated from the pydantic configuration models (labels, tooltips and types come from config.py)."""

from __future__ import annotations

import types
import typing
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

NONE_TEXT = ""


def _args(tp):
    return typing.get_args(tp)


def _is_optional(tp) -> bool:
    return type(None) in _args(tp)


def _strip_optional(tp):
    if typing.get_origin(tp) in (typing.Union, types.UnionType):
        arms = [a for a in _args(tp) if a is not type(None)]
        if len(arms) == 1:
            return arms[0]
        return typing.Union[tuple(arms)]  # noqa: UP007
    return tp


def _is_model(tp) -> bool:
    return isinstance(tp, type) and issubclass(tp, BaseModel)


def _literal_values(tp) -> list | None:
    if typing.get_origin(tp) is Literal:
        return list(_args(tp))
    return None


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def parse_text(tp, text: str):
    """Parse free text into a value of annotation ``tp`` (comma-separated lists, empty = None)."""
    text = text.strip()
    if text == "" and (_is_optional(tp) or tp is type(None)):
        return None
    tp = _strip_optional(tp)
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        last_exc = None
        for arm in _args(tp):
            try:
                return parse_text(arm, text)
            except (ValueError, TypeError) as exc:
                last_exc = exc
        raise ValueError(str(last_exc))
    lit = _literal_values(tp)
    if lit is not None:
        for v in lit:
            if str(v) == text:
                return v
        raise ValueError(f"expected one of {lit}")
    if origin in (list, tuple):
        inner = _args(tp)[0] if _args(tp) else str
        parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
        vals = [parse_text(inner, p) for p in parts]
        return tuple(vals) if origin is tuple else vals
    if tp is int:
        return int(text)
    if tp is float:
        return float(text)
    if tp is bool:
        return text.lower() in ("1", "true", "yes", "on")
    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp(text).value
    return text


def format_value(value) -> str:
    if value is None:
        return NONE_TEXT
    if isinstance(value, (list, tuple)):
        return ", ".join(format_value(v) for v in value)
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


class PrimitiveList(QListWidget):
    changed = Signal()

    def __init__(self, available, parent=None):
        super().__init__(parent)
        for p in available:
            item = QListWidgetItem(p)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.addItem(item)
        self.setMaximumHeight(22 * len(available) + 6)
        self.itemChanged.connect(lambda *_: self.changed.emit())

    def set_values(self, values):
        self.blockSignals(True)
        for i in range(self.count()):
            it = self.item(i)
            it.setCheckState(Qt.Checked if it.text() in values else Qt.Unchecked)
        self.blockSignals(False)

    def values(self):
        return [self.item(i).text() for i in range(self.count()) if self.item(i).checkState() == Qt.Checked]


class ModelForm(QWidget):
    """Editable view of one sub-dictionary of the study configuration."""

    changed = Signal()

    def __init__(self, model_cls: type[BaseModel], data_getter, exclude=(), title: str | None = None, parent=None,
                 special: dict | None = None):
        super().__init__(parent)
        self.model_cls = model_cls
        self.get_data = data_getter
        self.exclude = set(exclude)
        self.special = special or {}
        self._editors: dict[str, tuple[Any, QWidget]] = {}
        self._children: list[ModelForm] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        box = QGroupBox(title) if title else QWidget()
        outer.addWidget(box)
        self.form = QFormLayout(box)
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._build()

    def _build(self) -> None:
        for name, field in self.model_cls.model_fields.items():
            if name in self.exclude:
                continue
            tp = field.annotation
            base = _strip_optional(tp)
            tip = field.description or ""
            if name in self.special:
                w = self.special[name]()
                w.changed.connect(lambda n=name, w=w: self._commit(n, w.values()))
                self._editors[name] = ("special", w)
                self.form.addRow(_label(name), w)
            elif _is_model(base):
                child = ModelForm(base, lambda n=name: self.get_data().setdefault(n, {}), title=_label(name))
                child.changed.connect(self.changed.emit)
                self._children.append(child)
                self.form.addRow(child)
                continue
            elif typing.get_origin(base) is dict:
                continue
            elif base is bool:
                w = QCheckBox()
                w.toggled.connect(lambda v, n=name: self._commit(n, bool(v)))
                self._editors[name] = (tp, w)
                self.form.addRow(_label(name), w)
            elif _literal_values(base) is not None or (isinstance(base, type) and issubclass(base, Enum)):
                values = _literal_values(base) or [e.value for e in base]
                w = QComboBox()
                for v in values:
                    w.addItem(str(v), v)
                w.currentIndexChanged.connect(lambda _i, n=name, w=w: self._commit(n, w.currentData()))
                self._editors[name] = (tp, w)
                self.form.addRow(_label(name), w)
            elif base is int and not _is_optional(tp):
                w = QSpinBox()
                w.setRange(-(10**9), 10**9)
                w.valueChanged.connect(lambda v, n=name: self._commit(n, int(v)))
                self._editors[name] = (tp, w)
                self.form.addRow(_label(name), w)
            else:
                w = QLineEdit()
                if _is_optional(tp):
                    w.setPlaceholderText("none")
                w.editingFinished.connect(lambda n=name, w=w, tp=tp: self._commit_text(n, w, tp))
                self._editors[name] = (tp, w)
                self.form.addRow(_label(name), w)
            if tip:
                w.setToolTip(tip)
                label = self.form.labelForField(w)
                if label:
                    label.setToolTip(tip)
        self.refresh()

    def _commit(self, name, value) -> None:
        data = self.get_data()
        if data.get(name) != value:
            data[name] = value
            self.changed.emit()

    def _commit_text(self, name, widget: QLineEdit, tp) -> None:
        try:
            value = parse_text(tp, widget.text())
            widget.setStyleSheet("")
            widget.setToolTip(self.model_cls.model_fields[name].description or "")
        except (ValueError, TypeError) as exc:
            widget.setStyleSheet("QLineEdit { border: 1px solid #c62828; }")
            widget.setToolTip(f"Invalid value: {exc}")
            return
        self._commit(name, value)

    def refresh(self) -> None:
        data = self.get_data()
        defaults = self.model_cls().model_dump(mode="json") if _has_defaults(self.model_cls) else {}
        for name, (tp, w) in self._editors.items():
            value = data.get(name, defaults.get(name))
            w.blockSignals(True)
            if tp == "special":
                w.set_values(value or [])
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(value))
            elif isinstance(w, QComboBox):
                idx = w.findData(value)
                if idx < 0:
                    idx = w.findText(str(value))
                w.setCurrentIndex(max(idx, 0))
            elif isinstance(w, QSpinBox):
                w.setValue(int(value or 0))
            else:
                w.setText(format_value(value))
                w.setStyleSheet("")
            w.blockSignals(False)
        for c in self._children:
            c.refresh()


def _has_defaults(cls) -> bool:
    try:
        cls()
        return True
    except Exception:
        return False
