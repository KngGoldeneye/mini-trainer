"""Tab 4: Settings — clean GPU setup, repo sync, tabbed AI providers, and workspace folders."""
from __future__ import annotations

import os
import sys
from typing import Any

from PySide6.QtCore import QProcess, QProcessEnvironment, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .config import (
    DATASETS_DIR,
    EXPORTS_DIR,
    REPO_DIR,
    RUNS_DIR,
    ensure_workspace_dirs,
    load_settings,
    save_settings,
)
from .datasets import list_ollama_models, test_llm_connection
from .hardware import (
    CUDA_INSTALL_PRESETS,
    detect_hardware,
    get_git_status,
    git_pull_latest,
)
from .widgets import CardWidget, CollapsibleSection


class SettingsTab(QWidget):
    """Streamlined Settings: GPU Setup & Updates, AI Providers, and Workspace Folders."""

    theme_changed = Signal(str)
    hardware_refreshed = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pip_proc: QProcess | None = None
        self._pip_buf = ""
        self._build_ui()
        self.load_into_ui()
        self.refresh_hardware()
        self.refresh_git()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(10)

        t = QLabel("4. Settings & GPU Setup")
        t.setObjectName("Title")
        sub = QLabel("Set up local NVIDIA GPU acceleration, pull repo updates, or connect an AI provider.")
        sub.setObjectName("Muted")
        outer.addWidget(t)
        outer.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body_w = QWidget()
        body = QVBoxLayout(body_w)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(12)
        scroll.setWidget(body_w)
        outer.addWidget(scroll, 1)

        # Card 1: GPU Setup & Updates
        hw_card = CardWidget("GPU Setup & App Updates")
        hw_top = QHBoxLayout()
        self.hw_info_lbl = QLabel("Probing hardware...")
        self.hw_info_lbl.setWordWrap(True)
        ref_hw_btn = QPushButton("Re-check")
        ref_hw_btn.clicked.connect(self.refresh_hardware)
        hw_top.addWidget(self.hw_info_lbl, 1)
        hw_top.addWidget(ref_hw_btn)
        hw_card.body.addLayout(hw_top)

        self.hw_warn_lbl = QLabel("")
        self.hw_warn_lbl.setStyleSheet("color: #f5a524; font-weight: 600;")
        self.hw_warn_lbl.setWordWrap(True)
        self.hw_warn_lbl.setVisible(False)
        hw_card.body.addWidget(self.hw_warn_lbl)

        cuda_row = QHBoxLayout()
        self.cuda_combo = QComboBox()
        for key, item in CUDA_INSTALL_PRESETS.items():
            self.cuda_combo.addItem(item["label"], key)
        cuda_row.addWidget(self.cuda_combo, 1)

        self.install_cuda_btn = QPushButton("Install / Upgrade PyTorch")
        self.install_cuda_btn.setObjectName("PrimaryButton")
        self.install_cuda_btn.clicked.connect(self._on_install_cuda)
        self.stop_pip_btn = QPushButton("Stop")
        self.stop_pip_btn.setEnabled(False)
        self.stop_pip_btn.setVisible(False)
        self.stop_pip_btn.clicked.connect(self._on_stop_pip)
        cuda_row.addWidget(self.install_cuda_btn)
        cuda_row.addWidget(self.stop_pip_btn)
        hw_card.body.addLayout(cuda_row)

        self.pip_log_section = CollapsibleSection("Show Installer Log", expanded=False)
        self.pip_log = QPlainTextEdit()
        self.pip_log.setObjectName("MonoLog")
        self.pip_log.setReadOnly(True)
        self.pip_log.setMaximumHeight(120)
        self.pip_log_section.content_layout.addWidget(self.pip_log)
        hw_card.body.addWidget(self.pip_log_section)

        # Repo Pull + Theme in one crisp row
        sync_row = QHBoxLayout()
        self.git_lbl = QLabel("Checking git status...")
        self.git_lbl.setObjectName("Muted")
        self.pull_btn = QPushButton("Pull Latest miniGPT Updates")
        self.pull_btn.clicked.connect(self._on_git_pull)
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("Windows Native (Vista / 7)", "windows")
        self.theme_combo.addItem("Dark Theme", "dark")
        self.theme_combo.addItem("Light Theme", "light")
        self.theme_combo.currentIndexChanged.connect(self._on_theme_selected)
        sync_row.addWidget(self.git_lbl, 1)
        sync_row.addWidget(self.pull_btn)
        sync_row.addWidget(QLabel("Theme:"))
        sync_row.addWidget(self.theme_combo)
        hw_card.body.addLayout(sync_row)
        body.addWidget(hw_card)

        # Card 2: Tabbed AI Synthetic Data Providers
        llm_card = CardWidget("AI Synthetic Data Provider (Optional)")
        self.provider_tabs = QTabWidget()

        # Tab A: Ollama
        ol_tab = QWidget()
        ol_form = QFormLayout(ol_tab)
        ol_form.setContentsMargins(10, 10, 10, 10)
        ol_form.setSpacing(8)
        self.ollama_url = QLineEdit()
        ol_mod_row = QHBoxLayout()
        self.ollama_model = QComboBox()
        self.ollama_model.setEditable(True)
        ol_ref = QPushButton("Detect Models")
        ol_ref.clicked.connect(self._on_refresh_ollama)
        ol_mod_row.addWidget(self.ollama_model, 1)
        ol_mod_row.addWidget(ol_ref)
        ol_act = self._provider_actions("ollama")
        ol_form.addRow("Ollama URL:", self.ollama_url)
        ol_form.addRow("Model:", ol_mod_row)
        ol_form.addRow("", ol_act)
        self.provider_tabs.addTab(ol_tab, "Ollama (Free Local)")

        # Tab B: Gemini
        gem_tab = QWidget()
        gem_form = QFormLayout(gem_tab)
        gem_form.setContentsMargins(10, 10, 10, 10)
        gem_form.setSpacing(8)
        self.gemini_key = QLineEdit()
        self.gemini_key.setEchoMode(QLineEdit.Password)
        self.gemini_key.setPlaceholderText("AIza...")
        self.gemini_model = QLineEdit()
        gem_form.addRow("API Key:", self.gemini_key)
        gem_form.addRow("Model:", self.gemini_model)
        gem_form.addRow("", self._provider_actions("gemini"))
        self.provider_tabs.addTab(gem_tab, "Gemini API")

        # Tab C: OpenAI-Compatible
        oai_tab = QWidget()
        oai_form = QFormLayout(oai_tab)
        oai_form.setContentsMargins(10, 10, 10, 10)
        oai_form.setSpacing(8)
        self.openai_url = QLineEdit()
        self.openai_key = QLineEdit()
        self.openai_key.setEchoMode(QLineEdit.Password)
        self.openai_key.setPlaceholderText("sk-...")
        self.openai_model = QLineEdit()
        oai_form.addRow("Base URL:", self.openai_url)
        oai_form.addRow("API Key:", self.openai_key)
        oai_form.addRow("Model:", self.openai_model)
        oai_form.addRow("", self._provider_actions("openai"))
        self.provider_tabs.addTab(oai_tab, "OpenAI-Compatible")

        llm_card.body.addWidget(self.provider_tabs)
        body.addWidget(llm_card)

        # Card 3: Workspace Folders & Colab Defaults
        fold_card = CardWidget("Workspace Folders")
        fold_row = QHBoxLayout()
        for label, path in (
            ("Datasets", DATASETS_DIR),
            ("Trained Models", RUNS_DIR),
            ("Colab Exports", EXPORTS_DIR),
            ("Repo Folder", REPO_DIR),
        ):
            btn = QPushButton(f"Open {label}")
            btn.clicked.connect(lambda _c=False, p=path: self._open_folder(p))
            fold_row.addWidget(btn)
        fold_row.addStretch(1)
        fold_card.body.addLayout(fold_row)

        colab_def = CollapsibleSection("Default Colab Paths", expanded=False)
        cform = QFormLayout()
        self.drive_root = QLineEdit()
        self.repo_url = QLineEdit()
        cform.addRow("Drive Folder:", self.drive_root)
        cform.addRow("GitHub Repo:", self.repo_url)
        save_def_btn = QPushButton("Save Defaults")
        save_def_btn.clicked.connect(lambda: self.save_from_ui(silent=False))
        cform.addRow("", save_def_btn)
        colab_def.content_layout.addLayout(cform)
        fold_card.body.addWidget(colab_def)

        body.addWidget(fold_card)
        body.addStretch(1)

    def _provider_actions(self, provider: str) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 4, 0, 0)
        test_btn = QPushButton("Test Connection")
        test_btn.clicked.connect(lambda: self._on_test_llm(provider))
        save_btn = QPushButton("Save")
        save_btn.setObjectName("PrimaryButton")
        save_btn.clicked.connect(lambda: self.save_from_ui(silent=False))
        row.addWidget(test_btn)
        row.addWidget(save_btn)
        row.addStretch(1)
        return w

    def load_into_ui(self) -> None:
        s = load_settings()
        self.ollama_url.setText(s.get("ollama_url", "http://localhost:11434"))
        self.ollama_model.setCurrentText(s.get("ollama_model", ""))
        self.gemini_key.setText(s.get("gemini_api_key", ""))
        self.gemini_model.setText(s.get("gemini_model", "gemini-2.5-flash"))
        self.openai_url.setText(s.get("openai_base_url", "https://api.openai.com/v1"))
        self.openai_key.setText(s.get("openai_api_key", ""))
        self.openai_model.setText(s.get("openai_model", "gpt-4o-mini"))
        self.drive_root.setText(s.get("colab_drive_root", "/content/drive/MyDrive/mini_gpt_runs"))
        self.repo_url.setText(s.get("colab_repo_url", "https://github.com/KngGoldeneye/mini-gpt"))
        idx = self.theme_combo.findData(s.get("theme", "windows"))
        if idx >= 0:
            self.theme_combo.blockSignals(True)
            self.theme_combo.setCurrentIndex(idx)
            self.theme_combo.blockSignals(False)

    def save_from_ui(self, silent: bool = False) -> dict[str, Any]:
        s = load_settings()
        s.update({
            "theme": self.theme_combo.currentData(),
            "ollama_url": self.ollama_url.text().strip(),
            "ollama_model": self.ollama_model.currentText().strip(),
            "gemini_api_key": self.gemini_key.text().strip(),
            "gemini_model": self.gemini_model.text().strip(),
            "openai_base_url": self.openai_url.text().strip(),
            "openai_api_key": self.openai_key.text().strip(),
            "openai_model": self.openai_model.text().strip(),
            "colab_drive_root": self.drive_root.text().strip(),
            "colab_repo_url": self.repo_url.text().strip(),
        })
        save_settings(s)
        if not silent:
            QMessageBox.information(self, "Settings Saved", "Studio settings saved.")
        return s

    def refresh_hardware(self) -> dict[str, Any]:
        hw = detect_hardware()
        smi = ", ".join(f"{g['name']} ({g['vram_gb']} GB)" for g in hw["nvidia_smi_gpus"]) or "None detected"
        torch_installed = hw.get("torch_installed", hw["torch_version"] != "not installed")
        if not torch_installed:
            cuda_txt = "Not installed"
        elif hw["cuda_available"]:
            cuda_txt = f"Yes ({hw['torch_cuda']}, bf16={hw['bf16_supported']})"
        else:
            cuda_txt = "No (CPU build)"
        self.hw_info_lbl.setText(
            f"<b>PC:</b> {hw['cpu_count']} cores, {hw['ram_gb']} GB RAM  •  "
            f"<b>Python:</b> {hw['python']}  •  "
            f"<b>PyTorch:</b> {hw['torch_version']} (CUDA: {cuda_txt})<br>"
            f"<b>NVIDIA GPU:</b> {smi}"
        )
        if not torch_installed:
            if hw["nvidia_smi_gpus"]:
                self.hw_warn_lbl.setText(
                    "PyTorch is not installed yet. NVIDIA GPU detected — click 'Install / Upgrade PyTorch' with CUDA 13.2 below."
                )
            else:
                self.hw_warn_lbl.setText(
                    "PyTorch is not installed yet. Click 'Install / Upgrade PyTorch' below for local training and Test Mode."
                )
            self.hw_warn_lbl.setVisible(True)
        elif hw["needs_cuda_pytorch"]:
            self.hw_warn_lbl.setText(
                "NVIDIA GPU found, but PyTorch is CPU-only. Click 'Install / Upgrade PyTorch' with CUDA 13.2 below."
            )
            self.hw_warn_lbl.setVisible(True)
        else:
            self.hw_warn_lbl.setVisible(False)
        self.hardware_refreshed.emit(hw)
        return hw

    def refresh_git(self) -> None:
        g = get_git_status()
        if not g["available"]:
            self.git_lbl.setText("Git status unavailable.")
            return
        dirty = " (modified)" if g["dirty"] else ""
        self.git_lbl.setText(f"Repo: {g['branch']} @ {g['commit']}{dirty}")

    def _on_git_pull(self) -> None:
        ok, msg = git_pull_latest()
        self.refresh_git()
        if ok:
            QMessageBox.information(self, "Updated", msg)
        else:
            QMessageBox.warning(self, "Git Pull Notice", msg)

    def _on_install_cuda(self) -> None:
        if self._pip_proc is not None and self._pip_proc.state() != QProcess.NotRunning:
            return
        preset_key = self.cuda_combo.currentData()
        preset = CUDA_INSTALL_PRESETS[preset_key]
        reply = QMessageBox.question(
            self,
            "Install PyTorch",
            f"Install:\n{preset['label']}\n\nCUDA builds download ~2.5 GB.",
        )
        if reply != QMessageBox.Yes:
            return

        self.pip_log.clear()
        self.pip_log_section.set_expanded(True)
        self.pip_log.appendPlainText(f"$ {sys.executable} {' '.join(preset['args'])}")
        self.install_cuda_btn.setEnabled(False)
        self.stop_pip_btn.setVisible(True)
        self.stop_pip_btn.setEnabled(True)

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._on_pip_output)
        proc.finished.connect(self._on_pip_finished)
        self._pip_proc = proc
        proc.start(sys.executable, preset["args"])

    def _on_stop_pip(self) -> None:
        if self._pip_proc is not None and self._pip_proc.state() != QProcess.NotRunning:
            self._pip_proc.kill()

    def _on_pip_output(self) -> None:
        if self._pip_proc is None:
            return
        chunk = bytes(self._pip_proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._pip_buf += chunk
        while "\n" in self._pip_buf:
            line, self._pip_buf = self._pip_buf.split("\n", 1)
            self.pip_log.appendPlainText(line.rstrip("\r"))

    def _on_pip_finished(self, code: int, _status) -> None:
        if self._pip_buf.strip():
            self.pip_log.appendPlainText(self._pip_buf.strip())
            self._pip_buf = ""
        self.install_cuda_btn.setEnabled(True)
        self.stop_pip_btn.setEnabled(False)
        self.stop_pip_btn.setVisible(False)
        if code == 0:
            self.pip_log.appendPlainText("\nPyTorch installation succeeded! Restart miniGPT Studio to load CUDA.")
            QMessageBox.information(
                self,
                "PyTorch Updated",
                "PyTorch installation completed! Restart miniGPT Studio so all modules use the new CUDA build.",
            )
        else:
            self.pip_log.appendPlainText(f"\npip exited with code {code}.")
            if "No matching distribution found for torch" in self.pip_log.toPlainText():
                self.pip_log.appendPlainText(
                    f"\nHint: No wheel matched Python {sys.version_info.major}.{sys.version_info.minor} on that CUDA index.\n"
                    "Try a newer CUDA preset (e.g. CUDA 13.2 or CUDA 13.4 for Python 3.15 / PyTorch 2.15+)."
                )
        self.refresh_hardware()

    def _on_refresh_ollama(self) -> None:
        url = self.ollama_url.text().strip() or "http://localhost:11434"
        try:
            models = list_ollama_models(url)
            cur = self.ollama_model.currentText().strip()
            self.ollama_model.clear()
            self.ollama_model.addItems(models)
            if cur:
                self.ollama_model.setCurrentText(cur)
            QMessageBox.information(
                self, "Ollama Models", f"Found {len(models)} model(s): {', '.join(models) or 'none'}"
            )
        except Exception as exc:
            QMessageBox.warning(self, "Ollama Unreachable", f"Could not reach Ollama at {url}:\n{exc}")

    def _on_test_llm(self, provider: str) -> None:
        cfg = self.save_from_ui(silent=True)
        ok, msg = test_llm_connection(provider, cfg)
        if ok:
            QMessageBox.information(self, f"{provider.title()} Connected", msg)
        else:
            QMessageBox.warning(self, f"{provider.title()} Error", msg)

    def _on_theme_selected(self) -> None:
        theme = self.theme_combo.currentData()
        self.save_from_ui(silent=True)
        self.theme_changed.emit(theme)

    def _open_folder(self, path: str) -> None:
        ensure_workspace_dirs()
        os.makedirs(path, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))
