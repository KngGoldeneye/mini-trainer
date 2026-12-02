"""Native Windows (Vista/7) and custom Dark/Light themes for miniGPT Studio."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory

THEMES = {
    "windows": {
        "bg": "#f0f0f0",
        "surface": "#ffffff",
        "surface_alt": "#f1f5fb",
        "border": "#c8d0dc",
        "text": "#1e1e1e",
        "muted": "#575757",
        "accent": "#3399ff",
        "accent_hover": "#0066cc",
        "accent_text": "#ffffff",
        "success": "#16a34a",
        "warning": "#d97706",
        "danger": "#dc2626",
        "input_bg": "#ffffff",
    },
    "dark": {
        "bg": "#0f141c",
        "surface": "#161d28",
        "surface_alt": "#1d2635",
        "border": "#2a3548",
        "text": "#e7edf5",
        "muted": "#93a1b8",
        "accent": "#4f8cff",
        "accent_hover": "#679dff",
        "accent_text": "#ffffff",
        "success": "#2ec27e",
        "warning": "#f5a524",
        "danger": "#e5534b",
        "input_bg": "#111722",
    },
    "light": {
        "bg": "#f4f6fa",
        "surface": "#ffffff",
        "surface_alt": "#eef2f8",
        "border": "#d5dce8",
        "text": "#172030",
        "muted": "#5c6a82",
        "accent": "#2563eb",
        "accent_hover": "#1d4ed8",
        "accent_text": "#ffffff",
        "success": "#16a34a",
        "warning": "#d97706",
        "danger": "#dc2626",
        "input_bg": "#ffffff",
    },
}


def get_palette_colors(theme_name: str = "windows") -> dict[str, str]:
    return THEMES.get(theme_name, THEMES["windows"])


def build_stylesheet(theme_name: str = "dark") -> str:
    c = get_palette_colors(theme_name)
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg']};
        color: {c['text']};
        font-family: "Segoe UI", "Inter", system-ui, sans-serif;
        font-size: 13px;
    }}
    QFrame#Sidebar {{
        background-color: {c['surface']};
        border-right: 1px solid {c['border']};
    }}
    QFrame#Card {{
        background-color: {c['surface']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QFrame#PresetCard {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QFrame#PresetCard[selected="true"] {{
        border: 2px solid {c['accent']};
        background-color: {c['surface']};
    }}
    QFrame#ToggleCard {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 10px;
    }}
    QFrame#ToggleCard:hover {{
        border-color: {c['accent']};
    }}
    QFrame#ToggleCard[selected="true"] {{
        border: 2px solid {c['accent']};
        background-color: {c['surface']};
    }}
    QLabel#ToggleBadge {{
        background-color: {c['surface']};
        color: {c['muted']};
        border: 1px solid {c['border']};
        border-radius: 10px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#ToggleBadge[selected="true"] {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
    }}
    QFrame#MetricBox {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 8px;
    }}
    QFrame#WarnBanner {{
        background-color: rgba(245, 165, 36, 0.14);
        border: 1px solid {c['warning']};
        border-radius: 8px;
    }}
    QLabel#Title {{
        font-size: 20px;
        font-weight: 700;
        background: transparent;
    }}
    QLabel#SectionTitle {{
        font-size: 14px;
        font-weight: 600;
        background: transparent;
    }}
    QLabel#Muted {{
        color: {c['muted']};
        background: transparent;
    }}
    QLabel#MetricValue {{
        font-size: 18px;
        font-weight: 700;
        background: transparent;
    }}
    QPushButton {{
        background-color: {c['surface_alt']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 7px;
        padding: 7px 13px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        border-color: {c['accent']};
    }}
    QPushButton:disabled {{
        color: {c['muted']};
        border-color: {c['border']};
        opacity: 0.6;
    }}
    QPushButton#PrimaryButton {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border: 1px solid {c['accent']};
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: {c['accent_hover']};
    }}
    QPushButton#DangerButton {{
        background-color: {c['danger']};
        color: #ffffff;
        border: 1px solid {c['danger']};
        font-weight: 600;
    }}
    QPushButton#NavButton {{
        background-color: transparent;
        border: none;
        border-radius: 8px;
        padding: 10px 14px;
        text-align: left;
        font-size: 14px;
        font-weight: 500;
        color: {c['muted']};
    }}
    QPushButton#NavButton:hover {{
        background-color: {c['surface_alt']};
        color: {c['text']};
    }}
    QPushButton#NavButton[active="true"] {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        font-weight: 600;
    }}
    QPushButton#SegButton {{
        border-radius: 7px;
        padding: 7px 14px;
    }}
    QPushButton#SegButton:checked {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
        font-weight: 600;
    }}
    QPushButton#PillButton {{
        border-radius: 14px;
        padding: 6px 14px;
    }}
    QPushButton#PillButton:checked {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
        font-weight: 600;
    }}
    QLineEdit, QTextEdit, QPlainTextEdit, QTextBrowser, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {{
        background-color: {c['input_bg']};
        color: {c['text']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 5px 8px;
        selection-background-color: {c['accent']};
    }}
    QPlainTextEdit#MonoLog, QTextBrowser#StreamView {{
        font-family: "Cascadia Code", "Consolas", "JetBrains Mono", monospace;
        font-size: 12px;
    }}
    QTableWidget {{
        background-color: {c['input_bg']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        gridline-color: {c['border']};
    }}
    QHeaderView::section {{
        background-color: {c['surface_alt']};
        color: {c['text']};
        border: none;
        border-bottom: 1px solid {c['border']};
        padding: 6px 8px;
        font-weight: 600;
    }}
    QProgressBar {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        text-align: center;
        height: 18px;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent']};
        border-radius: 5px;
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QCheckBox, QRadioButton {{
        background: transparent;
        spacing: 7px;
    }}
    QTabWidget::pane {{
        border: 1px solid {c['border']};
        border-radius: 8px;
        background-color: {c['surface']};
    }}
    QTabBar::tab {{
        background-color: {c['surface_alt']};
        color: {c['muted']};
        border: 1px solid {c['border']};
        padding: 6px 12px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        margin-right: 2px;
    }}
    QTabBar::tab:selected {{
        background-color: {c['surface']};
        color: {c['text']};
        font-weight: 600;
    }}
    """


def build_windows_stylesheet() -> str:
    """Minimal stylesheet for custom objectNames only so standard widgets keep native Vista/7 styling."""
    c = get_palette_colors("windows")
    return f"""
    QFrame#Sidebar {{
        background-color: {c['surface_alt']};
        border-right: 1px solid {c['border']};
    }}
    QFrame#Card {{
        background-color: {c['surface']};
        border: 1px solid {c['border']};
        border-radius: 4px;
    }}
    QFrame#PresetCard {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 4px;
    }}
    QFrame#PresetCard[selected="true"] {{
        border: 2px solid {c['accent']};
        background-color: {c['surface']};
    }}
    QFrame#ToggleCard {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 4px;
    }}
    QFrame#ToggleCard:hover {{
        border-color: {c['accent']};
    }}
    QFrame#ToggleCard[selected="true"] {{
        border: 2px solid {c['accent']};
        background-color: {c['surface']};
    }}
    QLabel#ToggleBadge {{
        background-color: {c['surface']};
        color: {c['muted']};
        border: 1px solid {c['border']};
        border-radius: 3px;
        padding: 1px 7px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#ToggleBadge[selected="true"] {{
        background-color: {c['accent']};
        color: {c['accent_text']};
        border-color: {c['accent']};
    }}
    QFrame#MetricBox {{
        background-color: {c['surface_alt']};
        border: 1px solid {c['border']};
        border-radius: 3px;
    }}
    QFrame#WarnBanner {{
        background-color: #fff8e6;
        border: 1px solid {c['warning']};
        border-radius: 3px;
    }}
    QLabel#Title {{
        font-size: 18px;
        font-weight: 700;
        background: transparent;
    }}
    QLabel#SectionTitle {{
        font-size: 13px;
        font-weight: 600;
        background: transparent;
    }}
    QLabel#Muted {{
        color: {c['muted']};
        background: transparent;
    }}
    QLabel#MetricValue {{
        font-size: 16px;
        font-weight: 700;
        background: transparent;
    }}
    QPushButton#NavButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 3px;
        padding: 7px 11px;
        text-align: left;
        font-size: 13px;
        color: {c['text']};
    }}
    QPushButton#NavButton:hover {{
        background-color: #e5f1fb;
        border-color: #b8d8f5;
    }}
    QPushButton#NavButton[active="true"] {{
        background-color: #cce4f7;
        border-color: #84bced;
        color: #003366;
        font-weight: 600;
    }}
    QPushButton#SegButton:checked, QPushButton#PillButton:checked {{
        background-color: #cce4f7;
        border: 1px solid {c['accent']};
        color: #003366;
        font-weight: 600;
    }}
    QPlainTextEdit#MonoLog, QTextBrowser#StreamView {{
        font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
        font-size: 12px;
    }}
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    """


def _resolve_windows_style() -> str:
    keys = {k.lower(): k for k in QStyleFactory.keys()}
    for preferred in ("windowsvista", "windows"):
        if preferred in keys:
            return keys[preferred]
    return "Fusion"


def apply_theme(app: QApplication, theme_name: str = "windows") -> None:
    if theme_name == "windows":
        app.setStyle(_resolve_windows_style())
        app.setPalette(app.style().standardPalette())
        app.setFont(QFont("Segoe UI", 9))
        app.setStyleSheet(build_windows_stylesheet())
        return

    app.setStyle("Fusion")
    c = get_palette_colors(theme_name)
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(c["bg"]))
    pal.setColor(QPalette.WindowText, QColor(c["text"]))
    pal.setColor(QPalette.Base, QColor(c["input_bg"]))
    pal.setColor(QPalette.AlternateBase, QColor(c["surface_alt"]))
    pal.setColor(QPalette.Text, QColor(c["text"]))
    pal.setColor(QPalette.Button, QColor(c["surface_alt"]))
    pal.setColor(QPalette.ButtonText, QColor(c["text"]))
    pal.setColor(QPalette.Highlight, QColor(c["accent"]))
    pal.setColor(QPalette.HighlightedText, QColor(c["accent_text"]))
    app.setPalette(pal)
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(build_stylesheet(theme_name))
