"""Custom widgets: interactive U-Net diagram, genotype (cell DAG) view and heatmap."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

METHOD_COLORS = {
    "none": "#9e9e9e",
    "adapter": "#8d6e63",
    "iac": "#1565c0",
    "iac_lth": "#2e7d32",
    "iac_shapley": "#00695c",
    "random": "#ef6c00",
    "random_matched": "#f9a825",
    "random_budget": "#ad1457",
    "fixed": "#6a1b9a",
    "attention_gate": "#c62828",
    "residual_attention": "#4527a0",
    "nested": "#558b2f",
    "respath": "#795548",
    "drop": "#212121",
}
METHOD_LABELS = {
    "none": "concat (original)",
    "adapter": "adapter only",
    "iac": "IAC (full search)",
    "iac_lth": "IAC-LTH",
    "iac_shapley": "IAC + Shapley pruning",
    "random": "random (uniform)",
    "random_matched": "random (op-matched)",
    "random_budget": "random (budget-matched)",
    "fixed": "fixed genotype",
    "attention_gate": "attention gate",
    "residual_attention": "residual attention",
    "nested": "nested (UNet++)",
    "respath": "ResPath (MultiResUNet)",
    "drop": "skip removed (ablation)",
}
OP_COLORS = {"skip": "#757575", "pool": "#00838f", "conv_3x3": "#1565c0", "conv_5x5": "#6a1b9a"}
OP_SHORT = {"skip_connect": "skip", "max_pool_3x3": "max3", "avg_pool_3x3": "avg3", "dil_conv_3x3": "dil3",
            "dil_conv_5x5": "dil5", "sep_conv_3x3": "sep3", "sep_conv_5x5": "sep5"}


def _family(op: str) -> str:
    if op == "skip_connect":
        return "skip"
    if "pool" in op:
        return "pool"
    return "conv_3x3" if "3x3" in op else "conv_5x5"


class UNetDiagram(QWidget):
    """U-shaped schematic; every skip connection is a clickable badge showing its assignment."""

    skip_clicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.skips: list[dict] = []
        self.assignments: dict[int, dict] = {}
        self.selected: int | None = None
        self._badges: dict[int, QRectF] = {}
        self.setMinimumSize(520, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def set_skips(self, skips: list[dict]) -> None:
        self.skips = sorted(skips, key=lambda s: -s["index"])  # draw shallowest (largest index) at the top
        self.update()

    def set_assignments(self, assignments: dict[int, dict], selected: int | None = None) -> None:
        self.assignments = assignments
        self.selected = selected
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.base())
        fg = pal.text().color()
        if not self.skips:
            p.setPen(fg)
            p.drawText(self.rect(), Qt.AlignCenter, "Press “Inspect skip connections” on the Model page")
            return
        n = len(self.skips)
        w, h = self.width(), self.height()
        top, bottom = 30, h - 70
        row_h = (bottom - top) / max(n, 1)
        block_w = min(120, w * 0.18)
        left_x, right_x = 20, w - 20 - block_w
        self._badges = {}
        font = QFont(self.font())
        font.setPointSizeF(max(7.5, font.pointSizeF() - 1))
        p.setFont(font)
        enc_color = QColor("#546e7a")
        dec_color = QColor("#78909c")
        for row, sk in enumerate(self.skips):
            depth = n - 1 - sk["index"]
            indent = row * min(28, w * 0.04)
            y = top + row * row_h
            bh = row_h * 0.62
            enc = QRectF(left_x + indent, y, block_w, bh)
            dec = QRectF(right_x - indent, y, block_w, bh)
            for rect, color, text in ((enc, enc_color, f"enc {depth}  {sk['skip_channels']} ch"),
                                      (dec, dec_color, f"dec {depth}  {sk['out_channels']} in")):
                p.setPen(Qt.NoPen)
                p.setBrush(color)
                p.drawRoundedRect(rect, 6, 6)
                p.setPen(QColor("white"))
                p.drawText(rect, Qt.AlignCenter, text)
            # skip connection line + badge
            a = self.assignments.get(sk["index"], {"method": "none"})
            method = a.get("method", "none")
            color = QColor(METHOD_COLORS.get(method, "#9e9e9e"))
            ymid = y + bh / 2
            pen = QPen(color, 2.5 if method != "none" else 1.5, Qt.SolidLine if method != "none" else Qt.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(enc.right(), ymid), QPointF(dec.left(), ymid))
            badge_w = min(240, (dec.left() - enc.right()) * 0.8)
            badge = QRectF((enc.right() + dec.left()) / 2 - badge_w / 2, ymid - 16, badge_w, 32)
            self._badges[sk["index"]] = badge
            selected = sk["index"] == self.selected
            p.setPen(QPen(fg if selected else color, 3 if selected else 1.5))
            p.setBrush(QBrush(color.lighter(185) if method != "none" else pal.window().color()))
            p.drawRoundedRect(badge, 10, 10)
            p.setPen(fg)
            label = METHOD_LABELS.get(method, method)
            extra = a.get("inner_text")
            p.drawText(badge, Qt.AlignCenter, f"skip {sk['index']}: {label}" + (f"\n{extra}" if extra else ""))
        # bottleneck
        y = top + n * row_h
        indent = n * min(28, w * 0.04)
        bott = QRectF(left_x + indent, y, right_x - left_x - 2 * indent + block_w, row_h * 0.55)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#37474f"))
        p.drawRoundedRect(bott, 6, 6)
        p.setPen(QColor("white"))
        p.drawText(bott, Qt.AlignCenter, "bottleneck")
        p.setPen(fg)
        p.drawText(QRectF(0, 4, w, 20), Qt.AlignCenter, "Encoder (frozen)  →  skip connections  →  Decoder (frozen)")

    def mousePressEvent(self, ev):
        for idx, rect in self._badges.items():
            if rect.contains(ev.position()):
                self.selected = idx
                self.update()
                self.skip_clicked.emit(idx)
                return

    def mouseMoveEvent(self, ev):
        hover = any(r.contains(ev.position()) for r in self._badges.values())
        self.setCursor(Qt.PointingHandCursor if hover else Qt.ArrowCursor)


class GenotypeView(QWidget):
    """Draws a discrete cell: two inputs, intermediate nodes, labelled operation edges, concatenated output."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.edges: list[tuple[str, int, int]] = []
        self.num_nodes = 4
        self.concat: tuple[int, ...] = (2, 3, 4, 5)
        self.title = ""
        self.setMinimumSize(360, 200)

    def set_genotype(self, genotype_text: str | None, title: str = "") -> None:
        from iacstudio.search_space.genotype import Genotype

        self.title = title
        if not genotype_text:
            self.edges = []
        else:
            try:
                g = Genotype.parse(genotype_text)
                self.edges, self.num_nodes, self.concat = list(g.edges), g.num_nodes, g.concat
            except ValueError:
                self.edges = []
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pal = self.palette()
        p.fillRect(self.rect(), pal.base())
        fg = pal.text().color()
        w, h = self.width(), self.height()
        if not self.edges:
            p.setPen(fg)
            p.drawText(self.rect(), Qt.AlignCenter, "no genotype yet")
            return
        r = min(18, h / 10)
        n = self.num_nodes
        cy = h * 0.5
        pos = {0: QPointF(50, h * 0.22), 1: QPointF(50, h * 0.78)}
        for i in range(n):
            pos[i + 2] = QPointF(50 + (i + 1) * (w - 160) / (n + 1) + 40, cy)
        out = QPointF(w - 50, cy)
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1.5))
        p.setFont(font)
        labels = []
        for k, (op, node, src) in enumerate(self.edges):
            a, b = pos[src], pos[node + 2]
            color = QColor(OP_COLORS[_family(op)])
            p.setPen(QPen(color, 2))
            p.setBrush(Qt.NoBrush)
            mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
            if src >= 2 and node + 2 - src == 1:
                bend = 0.0  # neighbouring intermediate nodes: straight edge
            else:
                sign = -1 if (src == 0 or (src >= 2 and k % 2 == 0)) else 1
                bend = sign * min(h * 0.32, 0.22 * abs(b.x() - a.x()) + 18)
            ctrl = QPointF(mid.x(), mid.y() + bend)
            path = QPainterPath(a)
            path.quadTo(ctrl, b)
            p.drawPath(path)
            labels.append((path.pointAtPercent(0.5), OP_SHORT.get(op, op), color))
        for c in self.concat:
            p.setPen(QPen(fg, 1, Qt.DotLine))
            p.setBrush(Qt.NoBrush)
            p.drawLine(pos[c], out)
        for pt, text, color in labels:
            rect = QRectF(pt.x() - 22, pt.y() - 9, 44, 18)
            p.setPen(QPen(color, 1.2))
            p.setBrush(pal.base())
            p.drawRoundedRect(rect, 4, 4)
            p.setPen(color)
            p.drawText(rect, Qt.AlignCenter, text)
        names = {0: "dec", 1: "skip"}
        for k, pt in pos.items():
            p.setPen(QPen(fg, 1.5))
            p.setBrush(QColor("#eceff1") if k < 2 else QColor("#c8e6c9"))
            p.drawEllipse(pt, r, r)
            p.setPen(QColor("#263238"))
            p.drawText(QRectF(pt.x() - r, pt.y() - r, 2 * r, 2 * r), Qt.AlignCenter, names.get(k, str(k - 2)))
        p.setPen(QPen(fg, 1.5))
        p.setBrush(QColor("#ffe0b2"))
        p.drawRoundedRect(QRectF(out.x() - 26, out.y() - 14, 52, 28), 6, 6)
        p.setPen(QColor("#263238"))
        p.drawText(QRectF(out.x() - 26, out.y() - 14, 52, 28), Qt.AlignCenter, "concat")
        if self.title:
            p.setPen(fg)
            p.drawText(QRectF(0, 2, w, 18), Qt.AlignCenter, self.title)


class Heatmap(QWidget):
    """Small matrix view (edges x operations), e.g. normalised importance or the pruning mask."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.values: np.ndarray | None = None
        self.row_labels: list[str] = []
        self.col_labels: list[str] = []
        self.title = ""
        self.setMinimumSize(300, 260)

    def set_data(self, values, row_labels=None, col_labels=None, title: str = "") -> None:
        self.values = None if values is None else np.asarray(values, dtype=float)
        self.row_labels = row_labels or []
        self.col_labels = col_labels or []
        self.title = title
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        pal = self.palette()
        p.fillRect(self.rect(), pal.base())
        fg = pal.text().color()
        if self.values is None or self.values.size == 0:
            p.setPen(fg)
            p.drawText(self.rect(), Qt.AlignCenter, "no data yet")
            return
        v = self.values
        rows, cols = v.shape
        left, top, bottom = 60, 22, 46
        cw = (self.width() - left - 10) / cols
        ch = (self.height() - top - bottom) / rows
        finite = v[np.isfinite(v)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        span = hi - lo if hi > lo else 1.0
        img = QImage(cols, rows, QImage.Format_RGB32)
        for i in range(rows):
            for j in range(cols):
                t = 0.0 if not math.isfinite(v[i, j]) else (v[i, j] - lo) / span
                c = QColor.fromHsvF(0.33, 0.15 + 0.75 * t, 0.98 - 0.45 * t)
                img.setPixelColor(j, i, c)
        p.drawImage(QRectF(left, top, cw * cols, ch * rows), img)
        p.setPen(fg)
        font = QFont(self.font())
        font.setPointSizeF(max(6.5, font.pointSizeF() - 2))
        p.setFont(font)
        for i, lab in enumerate(self.row_labels[:rows]):
            p.drawText(QRectF(0, top + i * ch, left - 4, ch), Qt.AlignRight | Qt.AlignVCenter, lab)
        for j, lab in enumerate(self.col_labels[:cols]):
            p.save()
            p.translate(left + (j + 0.5) * cw, top + rows * ch + 4)
            p.rotate(35)
            p.drawText(QPointF(0, 8), OP_SHORT.get(lab, lab))
            p.restore()
        if self.title:
            p.drawText(QRectF(0, 2, self.width(), 18), Qt.AlignCenter, f"{self.title}  (min {lo:.3g}, max {hi:.3g})")
