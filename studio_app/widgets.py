"""Reusable Qt widgets: Card, CollapsibleSection, LossChartWidget, and ProbBarsWidget."""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from .theme import get_palette_colors


class CardWidget(QFrame):
    """Styled card container with internal vertical layout."""

    def __init__(self, title: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 12)
        self.body.setSpacing(8)
        if title:
            lbl = QLabel(title)
            lbl.setObjectName("SectionTitle")
            self.body.addWidget(lbl)


class CollapsibleSection(QWidget):
    """Simple expandable/collapsible container (collapsed by default)."""

    def __init__(self, title: str, expanded: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._expanded = expanded

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.clicked.connect(self._on_toggle)
        root.addWidget(self.toggle_btn)

        self.content = QFrame()
        self.content.setObjectName("Card")
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(12, 10, 12, 10)
        self.content_layout.setSpacing(8)
        root.addWidget(self.content)

        self._sync_ui()

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.toggle_btn.setChecked(self._expanded)
        self._sync_ui()

    def _on_toggle(self) -> None:
        self._expanded = self.toggle_btn.isChecked()
        self._sync_ui()

    def _sync_ui(self) -> None:
        arrow = "▼" if self._expanded else "▶"
        self.toggle_btn.setText(f"{arrow}  {self._title}")
        self.content.setVisible(self._expanded)


class ToggleCard(QFrame):
    """Clickable checkable source tile with clear '+ Add' / '✓ Added' indicator."""

    toggled = Signal(bool)

    def __init__(
        self,
        key: str,
        title: str,
        description: str,
        checked: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key = key
        self._checked = bool(checked)
        self.setObjectName("ToggleCard")
        self.setCursor(Qt.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.title_lbl = QLabel(f"<b>{title}</b>")
        self.title_lbl.setStyleSheet("background: transparent;")
        self.badge_lbl = QLabel()
        self.badge_lbl.setObjectName("ToggleBadge")
        top.addWidget(self.title_lbl, 1)
        top.addWidget(self.badge_lbl)
        lay.addLayout(top)

        self.desc_lbl = QLabel(description)
        self.desc_lbl.setObjectName("Muted")
        self.desc_lbl.setWordWrap(True)
        lay.addWidget(self.desc_lbl)

        self._sync_visuals()

    def isChecked(self) -> bool:
        return self._checked

    def setChecked(self, checked: bool, emit_signal: bool = False) -> None:
        new_val = bool(checked)
        if self._checked == new_val:
            return
        self._checked = new_val
        self._sync_visuals()
        if emit_signal:
            self.toggled.emit(self._checked)

    def _sync_visuals(self) -> None:
        state = "true" if self._checked else "false"
        self.setProperty("selected", state)
        self.badge_lbl.setProperty("selected", state)
        self.badge_lbl.setText("✓ Added" if self._checked else "+ Add")
        for w in (self, self.badge_lbl):
            w.style().unpolish(w)
            w.style().polish(w)
            w.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self.setChecked(not self._checked, emit_signal=True)
        super().mousePressEvent(event)


class PresetCard(QFrame):
    """Clickable model-size preset card."""

    clicked = Signal(str)

    def __init__(self, key: str, title: str, subtitle: str, meta: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key = key
        self.setObjectName("PresetCard")
        self.setCursor(Qt.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 9, 10, 9)
        lay.setSpacing(3)

        self.title_lbl = QLabel(f"<b>{title}</b>")
        self.title_lbl.setStyleSheet("background: transparent;")
        self.meta_lbl = QLabel(meta)
        self.meta_lbl.setObjectName("Muted")
        self.sub_lbl = QLabel(subtitle)
        self.sub_lbl.setObjectName("Muted")
        self.sub_lbl.setWordWrap(True)

        lay.addWidget(self.title_lbl)
        lay.addWidget(self.meta_lbl)
        lay.addWidget(self.sub_lbl)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.key)
        super().mousePressEvent(event)


class LossChartWidget(QWidget):
    """Smooth custom QPainter chart for train/val loss or perplexity."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(210)
        self.setMouseTracking(True)
        self._points: list[dict[str, Any]] = []
        self._show_ppl = False
        self._theme = "windows"
        self._hover_idx: int | None = None

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        self.update()

    def set_show_perplexity(self, show_ppl: bool) -> None:
        self._show_ppl = show_ppl
        self.update()

    def set_data(self, points: list[dict[str, Any]]) -> None:
        self._points = list(points)
        self._hover_idx = None
        self.update()

    def append_point(self, pt: dict[str, Any]) -> None:
        if self._points and self._points[-1]["step"] == pt["step"]:
            self._points[-1] = pt
        else:
            self._points.append(pt)
        self.update()

    def _chart_rect(self) -> QRectF:
        return QRectF(56, 24, max(40, self.width() - 76), max(40, self.height() - 56))

    def _y_bounds(self) -> tuple[float, float]:
        vals: list[float] = []
        for p in self._points:
            if self._show_ppl:
                vals.append(min(500.0, p.get("val_ppl", math.exp(min(10.0, p["val_loss"])))))
            else:
                vals.extend([p["train_loss"], p["val_loss"]])
        lo, hi = min(vals), max(vals)
        if abs(hi - lo) < 1e-4:
            lo -= 0.5
            hi += 0.5
        pad = (hi - lo) * 0.1
        return max(0.0, lo - pad), hi + pad

    def paintEvent(self, _event) -> None:
        c = get_palette_colors(self._theme)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = self._chart_rect()
        painter.fillRect(self.rect(), QColor(c["surface"]))
        painter.setPen(QPen(QColor(c["border"]), 1))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)

        if not self._points:
            painter.setPen(QColor(c["muted"]))
            painter.drawText(self.rect(), Qt.AlignCenter, "Start training to see live loss & perplexity curves")
            return

        y_min, y_max = self._y_bounds()
        steps = [p["step"] for p in self._points]
        x_min, x_max = min(steps), max(steps)
        if x_min == x_max:
            x_max = x_min + 1

        def map_pt(step: int, val: float) -> QPointF:
            nx = (step - x_min) / (x_max - x_min)
            ny = (val - y_min) / (y_max - y_min)
            return QPointF(rect.left() + nx * rect.width(), rect.bottom() - ny * rect.height())

        # Grid lines + axis labels
        grid_pen = QPen(QColor(c["border"]), 1, Qt.DotLine)
        label_font = QFont("Segoe UI", 8)
        painter.setFont(label_font)
        for i in range(5):
            frac = i / 4.0
            y_val = y_min + frac * (y_max - y_min)
            yp = rect.bottom() - frac * rect.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(rect.left(), yp), QPointF(rect.right(), yp))
            painter.setPen(QColor(c["muted"]))
            painter.drawText(QRectF(4, yp - 9, 48, 18), Qt.AlignRight | Qt.AlignVCenter, f"{y_val:.2f}")

        # X-axis ticks
        for i in range(5):
            frac = i / 4.0
            step_lbl = int(x_min + frac * (x_max - x_min))
            xp = rect.left() + frac * rect.width()
            painter.setPen(QColor(c["muted"]))
            painter.drawText(QRectF(xp - 26, rect.bottom() + 6, 52, 18), Qt.AlignCenter, str(step_lbl))

        if self._show_ppl:
            pts = [
                map_pt(p["step"], min(500.0, p.get("val_ppl", math.exp(min(10.0, p["val_loss"])))))
                for p in self._points
            ]
            self._draw_series(painter, pts, QColor("#2ec27e"))
            self._draw_legend(painter, rect, [("Val Perplexity", "#2ec27e")], c["text"])
        else:
            tr_pts = [map_pt(p["step"], p["train_loss"]) for p in self._points]
            va_pts = [map_pt(p["step"], p["val_loss"]) for p in self._points]
            self._draw_series(painter, tr_pts, QColor("#4f8cff"))
            self._draw_series(painter, va_pts, QColor("#f5a524"))

            best_idx = min(range(len(self._points)), key=lambda idx: self._points[idx]["val_loss"])
            bp = va_pts[best_idx]
            painter.setBrush(QColor("#2ec27e"))
            painter.setPen(QPen(QColor(c["surface"]), 2))
            painter.drawEllipse(bp, 5, 5)
            self._draw_legend(
                painter,
                rect,
                [("Train Loss", "#4f8cff"), ("Val Loss", "#f5a524"), ("Best Val", "#2ec27e")],
                c["text"],
            )

        if self._hover_idx is not None and 0 <= self._hover_idx < len(self._points):
            p = self._points[self._hover_idx]
            hx = map_pt(p["step"], p["val_loss"]).x()
            painter.setPen(QPen(QColor(c["muted"]), 1, Qt.DashLine))
            painter.drawLine(QPointF(hx, rect.top()), QPointF(hx, rect.bottom()))

    def _draw_series(self, painter: QPainter, pts: list[QPointF], color: QColor) -> None:
        if len(pts) == 1:
            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(pts[0], 4, 4)
            return
        path = QPainterPath(pts[0])
        for pt in pts[1:]:
            path.lineTo(pt)
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(color, 2.2))
        painter.drawPath(path)

    def _draw_legend(self, painter: QPainter, rect: QRectF, items: list[tuple[str, str]], text_color: str) -> None:
        x = rect.right() - 10
        y = 7
        for label, hex_col in reversed(items):
            w = painter.fontMetrics().horizontalAdvance(label) + 20
            x -= w
            painter.setBrush(QColor(hex_col))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QRectF(x, y + 3, 8, 8))
            painter.setPen(QColor(text_color))
            painter.drawText(QRectF(x + 12, y, w - 12, 16), Qt.AlignLeft | Qt.AlignVCenter, label)
            x -= 10

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if not self._points:
            return
        rect = self._chart_rect()
        pos = event.position()
        if not rect.contains(pos):
            self._hover_idx = None
            self.update()
            return
        steps = [p["step"] for p in self._points]
        x_min, x_max = min(steps), max(steps)
        if x_min == x_max:
            idx = 0
        else:
            frac = (pos.x() - rect.left()) / rect.width()
            target_step = x_min + frac * (x_max - x_min)
            idx = min(range(len(self._points)), key=lambda i: abs(self._points[i]["step"] - target_step))
        self._hover_idx = idx
        p = self._points[idx]
        QToolTip.showText(
            event.globalPosition().toPoint(),
            f"Step {p['step']} | Train: {p['train_loss']:.3f} | Val: {p['val_loss']:.3f} | PPL: {p['val_ppl']:.2f}",
            self,
        )
        self.update()


class ProbBarsWidget(QWidget):
    """Horizontal bar inspector showing raw vs filtered top next-token probabilities."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(210)
        self._candidates: list[dict[str, Any]] = []
        self._theme = "windows"
        self._header = "Generate or click any output token to inspect probabilities"

    def set_theme(self, theme_name: str) -> None:
        self._theme = theme_name
        self.update()

    def set_candidates(self, candidates: list[dict[str, Any]], header: str = "") -> None:
        self._candidates = list(candidates[:8])
        if header:
            self._header = header
        self.update()

    def paintEvent(self, _event) -> None:
        c = get_palette_colors(self._theme)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        painter.fillRect(self.rect(), QColor(c["surface"]))
        painter.setPen(QPen(QColor(c["border"]), 1))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)

        painter.setFont(QFont("Segoe UI", 9, QFont.DemiBold))
        painter.setPen(QColor(c["muted"]))
        painter.drawText(QRectF(10, 8, self.width() - 20, 18), Qt.AlignLeft | Qt.AlignVCenter, self._header)

        if not self._candidates:
            return

        y = 32.0
        row_h = max(20.0, (self.height() - 42.0) / max(1, len(self._candidates)))
        bar_left = 108.0
        bar_w = max(40.0, self.width() - bar_left - 62.0)

        mono = QFont("Cascadia Code", 9)
        small = QFont("Segoe UI", 8)
        for cand in self._candidates:
            tok_txt = repr(cand["text"])
            if len(tok_txt) > 13:
                tok_txt = tok_txt[:11] + ".."
            is_chosen = bool(cand.get("chosen"))

            painter.setFont(mono)
            painter.setPen(QColor(c["accent"] if is_chosen else c["text"]))
            painter.drawText(QRectF(8, y, bar_left - 14, row_h), Qt.AlignRight | Qt.AlignVCenter, tok_txt)

            bg_rect = QRectF(bar_left, y + 4, bar_w, row_h - 8)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(c["surface_alt"]))
            painter.drawRoundedRect(bg_rect, 4, 4)

            raw_w = max(0.0, min(1.0, float(cand["raw_prob"]))) * bar_w
            if raw_w > 1:
                painter.setBrush(QColor(130, 160, 220, 95))
                painter.drawRoundedRect(QRectF(bar_left, y + 4, raw_w, row_h - 8), 4, 4)

            flt_w = max(0.0, min(1.0, float(cand["final_prob"]))) * bar_w
            if flt_w > 1:
                painter.setBrush(QColor("#2ec27e" if is_chosen else c["accent"]))
                painter.drawRoundedRect(QRectF(bar_left, y + 6, flt_w, max(4.0, row_h - 12)), 3, 3)

            painter.setFont(small)
            painter.setPen(QColor(c["text"] if is_chosen else c["muted"]))
            pct_str = f"{cand['final_prob'] * 100:4.1f}%"
            painter.drawText(QRectF(bar_left + bar_w + 6, y, 52, row_h), Qt.AlignLeft | Qt.AlignVCenter, pct_str)
            y += row_h
