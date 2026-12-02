"""Main application window connecting Dataset Studio, Train/Colab, Test Mode, and Settings."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .config import ensure_workspace_dirs, load_settings
from .hardware import detect_hardware
from .theme import apply_theme
from .ui_dataset import DatasetTab
from .ui_settings import SettingsTab
from .ui_test import TestTab
from .ui_train import TrainTab


class MainWindow(QMainWindow):
    """Top-level miniGPT Studio window with clean 4-tab sidebar navigation."""

    def __init__(self) -> None:
        super().__init__()
        ensure_workspace_dirs()
        self.setWindowTitle("miniGPT Studio")
        self.resize(1240, 820)
        self.setMinimumSize(960, 660)

        root = QWidget()
        self.setCentralWidget(root)
        main_lay = QHBoxLayout(root)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # Left Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(220)
        sb_lay = QVBoxLayout(sidebar)
        sb_lay.setContentsMargins(14, 18, 14, 14)
        sb_lay.setSpacing(6)

        brand = QLabel("miniGPT Studio")
        brand.setStyleSheet("font-size: 18px; font-weight: 700; background: transparent;")
        tagline = QLabel("Simple local & Colab trainer")
        tagline.setObjectName("Muted")
        sb_lay.addWidget(brand)
        sb_lay.addWidget(tagline)
        sb_lay.addSpacing(12)

        self.nav_buttons: list[QPushButton] = []
        for idx, label in enumerate((
            "1.  Dataset",
            "2.  Train / Colab",
            "3.  Test Mode",
            "4.  Settings",
        )):
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx: self.switch_tab(i))
            self.nav_buttons.append(btn)
            sb_lay.addWidget(btn)

        sb_lay.addStretch(1)

        self.hw_footer = QLabel("Detecting hardware...")
        self.hw_footer.setObjectName("Muted")
        self.hw_footer.setWordWrap(True)
        sb_lay.addWidget(self.hw_footer)

        main_lay.addWidget(sidebar)

        # Main Page Stack
        self.stack = QStackedWidget()
        main_lay.addWidget(self.stack, 1)

        self.dataset_tab = DatasetTab(self)
        self.train_tab = TrainTab(self)
        self.test_tab = TestTab(self)
        self.settings_tab = SettingsTab(self)

        self.stack.addWidget(self.dataset_tab)
        self.stack.addWidget(self.train_tab)
        self.stack.addWidget(self.test_tab)
        self.stack.addWidget(self.settings_tab)

        # Wire cross-tab events
        self.dataset_tab.datasets_changed.connect(lambda: self.train_tab.refresh_datasets())
        self.dataset_tab.use_dataset_for_training.connect(self._on_use_dataset)
        self.dataset_tab.open_settings_requested.connect(lambda: self.switch_tab(3))

        self.train_tab.models_changed.connect(self.test_tab.refresh_models)
        self.train_tab.open_test_requested.connect(self._on_open_test)
        self.train_tab.open_gpu_setup_requested.connect(lambda: self.switch_tab(3))

        self.settings_tab.theme_changed.connect(self._on_theme_changed)
        self.settings_tab.hardware_refreshed.connect(self._on_hardware_refreshed)

        # Apply initial theme & hardware badge
        theme = load_settings().get("theme", "windows")
        self._apply_theme_everywhere(theme)
        self._on_hardware_refreshed(detect_hardware())
        self.switch_tab(0)

    def switch_tab(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if index == 1:
            self.train_tab.refresh_datasets()
            self.train_tab.refresh_runs()
        elif index == 2:
            self.test_tab.refresh_models()

    def _on_use_dataset(self, path: str) -> None:
        self.switch_tab(1)
        self.train_tab.select_dataset_by_path(path)

    def _on_open_test(self) -> None:
        self.test_tab.refresh_models()
        self.switch_tab(2)

    def _on_theme_changed(self, theme: str) -> None:
        self._apply_theme_everywhere(theme)

    def _apply_theme_everywhere(self, theme: str) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, theme)
        self.train_tab.set_theme(theme)
        self.test_tab.set_theme(theme)

    def _on_hardware_refreshed(self, hw: dict) -> None:
        self.hw_footer.setText(f"Hardware:\n{hw.get('summary', 'Unknown')}")
        self.train_tab.set_hardware_info(hw)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.train_tab.controller.is_running():
            reply = QMessageBox.question(
                self,
                "Training in Progress",
                "Local training is currently running. Stop training and exit miniGPT Studio?",
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self.train_tab.controller.force_stop()
        self.test_tab.shutdown()
        super().closeEvent(event)
