"""Tab 2: Train Model — simple presets, local PC training monitor, and Google Colab workflow."""
from __future__ import annotations

import html
import importlib.util
import os
from typing import Any

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .colab import build_colab_cells, export_colab_bundle, format_copy_paste_guide, import_trained_model
from .config import (
    EXPORTS_DIR,
    MODEL_PRESETS,
    RUNS_DIR,
    estimate_num_params,
    estimate_train_minutes,
    estimate_vram_gb,
    load_settings,
    sanitize_name,
)
from .datasets import list_datasets
from .hardware import (
    HARDWARE_PROFILES,
    detect_hardware,
    recommend_training_config,
)
from .trainer import TrainingController, list_runs
from .widgets import CardWidget, CollapsibleSection, LossChartWidget, PresetCard


class TrainTab(QWidget):
    """Simple 2-target training workspace: On This PC or On Google Colab."""

    models_changed = Signal()
    open_test_requested = Signal()
    open_gpu_setup_requested = Signal()

    _PLAIN_DESC = {
        "nano": "Fast tests & CPU-friendly",
        "small": "Compact & quick to train",
        "medium": "Best all-around balance",
        "large": "Great for 5060 Ti / Colab",
        "xl": "Max capacity (16GB+ GPU)",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hw = detect_hardware()
        self._datasets: list[dict[str, Any]] = []
        self._runs: list[dict[str, Any]] = []
        self._preset_cards: dict[str, PresetCard] = {}
        self._selected_preset = "medium"
        self._target_mode = "local"
        self._updating_fields = False
        self._custom_run_name = False
        self._colab_cells: list[dict[str, str]] = []

        self.controller = TrainingController(self)
        self.controller.log_line.connect(self._on_log_line)
        self.controller.metrics_updated.connect(self._on_metrics_updated)
        self.controller.status_changed.connect(self._on_status_changed)
        self.controller.finished.connect(self._on_training_finished)

        self._build_ui()
        self.refresh_datasets()
        self.refresh_runs()
        self.select_preset("medium")
        self._sync_hardware_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(10)

        # Header + 2-way switch
        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        t = QLabel("2. Train Model")
        t.setObjectName("Title")
        sub = QLabel("Pick a dataset and model size — settings auto-tune for your hardware.")
        sub.setObjectName("Muted")
        tbox.addWidget(t)
        tbox.addWidget(sub)
        hdr.addLayout(tbox, 1)

        self.btn_local_mode = QPushButton("On This PC")
        self.btn_local_mode.setObjectName("SegButton")
        self.btn_local_mode.setCheckable(True)
        self.btn_local_mode.setChecked(True)
        self.btn_local_mode.clicked.connect(lambda: self.set_target_mode("local"))

        self.btn_colab_mode = QPushButton("On Google Colab")
        self.btn_colab_mode.setObjectName("SegButton")
        self.btn_colab_mode.setCheckable(True)
        self.btn_colab_mode.clicked.connect(lambda: self.set_target_mode("colab"))

        hdr.addWidget(self.btn_local_mode)
        hdr.addWidget(self.btn_colab_mode)
        outer.addLayout(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body_w = QWidget()
        body = QVBoxLayout(body_w)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(12)
        scroll.setWidget(body_w)
        outer.addWidget(scroll, 1)

        # Simple Setup Card
        setup_card = CardWidget("Model & Dataset")
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        top_row.addWidget(QLabel("Dataset:"))
        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        top_row.addWidget(self.dataset_combo, 2)

        ds_ref = QPushButton("Refresh")
        ds_ref.clicked.connect(lambda: self.refresh_datasets())
        top_row.addWidget(ds_ref)

        top_row.addSpacing(8)
        top_row.addWidget(QLabel("Model Name:"))
        self.run_name_edit = QLineEdit("minigpt_medium")
        self.run_name_edit.textEdited.connect(self._on_run_name_edited)
        top_row.addWidget(self.run_name_edit, 1)
        setup_card.body.addLayout(top_row)

        # 5 Model Size Cards
        cards_row = QHBoxLayout()
        cards_row.setSpacing(8)
        for key, p in MODEL_PRESETS.items():
            params_m = estimate_num_params(p["n_layer"], p["n_head"], p["n_embd"], p["mlp_hidden"], p["merges"]) / 1e6
            card = PresetCard(
                key,
                p["name"],
                self._PLAIN_DESC.get(key, p["tagline"]),
                f"~{params_m:.1f}M params",
            )
            card.clicked.connect(self.select_preset)
            self._preset_cards[key] = card
            cards_row.addWidget(card)
        setup_card.body.addLayout(cards_row)

        self.estimate_lbl = QLabel("")
        self.estimate_lbl.setStyleSheet("font-weight: 600; padding-top: 2px;")
        setup_card.body.addWidget(self.estimate_lbl)

        # Collapsed Advanced Section
        self.adv_section = CollapsibleSection("Advanced Model & Training Settings", expanded=False)
        self._build_advanced_drawer(self.adv_section.content_layout)
        setup_card.body.addWidget(self.adv_section)
        body.addWidget(setup_card)

        # Target stack (Local PC vs Google Colab)
        self.target_stack = QStackedWidget()
        body.addWidget(self.target_stack)
        self._build_local_page()
        self._build_colab_page()

    def _build_advanced_drawer(self, lay: QVBoxLayout) -> None:
        top = QHBoxLayout()
        top.addWidget(QLabel("Hardware Profile Preview:"))
        self.local_profile_combo = QComboBox()
        for k in ("auto", "rtx_5060_ti_16gb", "rtx_5060_ti_8gb", "cpu"):
            self.local_profile_combo.addItem(HARDWARE_PROFILES[k]["label"], k)
        top.addWidget(self.local_profile_combo, 1)

        reset_btn = QPushButton("Reset to Recommended")
        reset_btn.clicked.connect(lambda: self.apply_auto_tune())
        top.addWidget(reset_btn)

        top.addSpacing(12)
        top.addWidget(QLabel("Past Run:"))
        self.existing_runs_combo = QComboBox()
        load_run_btn = QPushButton("Load Run")
        load_run_btn.clicked.connect(self._on_load_existing_run)
        top.addWidget(self.existing_runs_combo, 1)
        top.addWidget(load_run_btn)
        lay.addLayout(top)

        adv_grid = QGridLayout()
        adv_grid.setSpacing(8)
        self.sp_layer = self._spin(1, 32, 8)
        self.sp_head = self._spin(1, 32, 8)
        self.sp_embd = self._spin(64, 2048, 384, step=32)
        self.sp_mlp = self._spin(128, 8192, 1024, step=64)
        self.sp_block = self._spin(32, 2048, 512, step=32)
        self.sp_merges = self._spin(256, 32768, 4096, step=256)

        self.sp_bs = self._spin(1, 256, 32)
        self.sp_accum = self._spin(1, 64, 1)
        self.sp_iters = self._spin(50, 200000, 6000, step=100)
        self.sp_warmup = self._spin(0, 5000, 300, step=50)
        self.ed_lr = QLineEdit("0.0008")
        self.ed_min_lr = QLineEdit("0.00008")
        self.sp_dropout = self._dspin(0.0, 0.5, 0.15, step=0.05)
        self.sp_short_frac = self._dspin(0.0, 0.9, 0.0, step=0.1)
        self.sp_eval_every = self._spin(10, 5000, 100, step=50)
        self.sp_patience = self._spin(1, 100, 5)
        self.cb_amp = QComboBox()
        for val in ("auto", "bf16", "fp16", "off"):
            self.cb_amp.addItem(val, val)
        self.chk_compile = QCheckBox("torch.compile (Linux / Colab CUDA)")

        fields = [
            ("Layers:", self.sp_layer), ("Heads:", self.sp_head), ("d_model:", self.sp_embd),
            ("SwiGLU:", self.sp_mlp), ("Context:", self.sp_block), ("BPE Merges:", self.sp_merges),
            ("Batch Size:", self.sp_bs), ("Grad Accum:", self.sp_accum), ("Iterations:", self.sp_iters),
            ("Warmup:", self.sp_warmup), ("LR:", self.ed_lr), ("Min LR:", self.ed_min_lr),
            ("Dropout:", self.sp_dropout), ("Short Frac:", self.sp_short_frac), ("Eval Every:", self.sp_eval_every),
            ("Patience:", self.sp_patience), ("Precision:", self.cb_amp), ("Compile:", self.chk_compile),
        ]
        for idx, (lbl, w) in enumerate(fields):
            r, c = idx // 3, (idx % 3) * 2
            adv_grid.addWidget(QLabel(lbl), r, c)
            adv_grid.addWidget(w, r, c + 1)
        lay.addLayout(adv_grid)

    def _build_local_page(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        self.cuda_banner = QFrame()
        self.cuda_banner.setObjectName("WarnBanner")
        b_lay = QHBoxLayout(self.cuda_banner)
        self.cuda_banner_lbl = QLabel("")
        self.cuda_banner_lbl.setWordWrap(True)
        fix_btn = QPushButton("Open GPU Setup  ->")
        fix_btn.clicked.connect(self.open_gpu_setup_requested.emit)
        b_lay.addWidget(self.cuda_banner_lbl, 1)
        b_lay.addWidget(fix_btn)
        self.cuda_banner.setVisible(False)
        lay.addWidget(self.cuda_banner)

        ctrl = CardWidget("Train On This PC")
        self.pc_hw_lbl = QLabel("Hardware: Detecting...")
        self.pc_hw_lbl.setObjectName("Muted")
        ctrl.body.addWidget(self.pc_hw_lbl)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Training")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(lambda: self._start_training(resume=False))

        self.resume_btn = QPushButton("Resume")
        self.resume_btn.clicked.connect(lambda: self._start_training(resume=True))

        self.pause_btn = QPushButton("Pause & Save")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.controller.pause_cleanly)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.controller.force_stop)

        self.test_jump_btn = QPushButton("Test Model  ->")
        self.test_jump_btn.clicked.connect(self.open_test_requested.emit)

        for b in (self.start_btn, self.resume_btn, self.pause_btn, self.stop_btn):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        btn_row.addWidget(self.test_jump_btn)
        ctrl.body.addLayout(btn_row)

        self.train_pbar = QProgressBar()
        self.train_pbar.setValue(0)
        ctrl.body.addWidget(self.train_pbar)

        # 4 clean metric tiles
        mbox_row = QHBoxLayout()
        self.metric_labels: dict[str, QLabel] = {}
        for key, title in (
            ("step", "Step"),
            ("train_loss", "Train Loss"),
            ("val_summary", "Val Loss & PPL"),
            ("eta", "Time / Status"),
        ):
            box = QFrame()
            box.setObjectName("MetricBox")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 6, 10, 6)
            bl.setSpacing(2)
            tl = QLabel(title)
            tl.setObjectName("Muted")
            vl = QLabel("-")
            vl.setObjectName("MetricValue")
            bl.addWidget(tl)
            bl.addWidget(vl)
            self.metric_labels[key] = vl
            mbox_row.addWidget(box)
        ctrl.body.addLayout(mbox_row)

        chart_hdr = QHBoxLayout()
        self.dev_badge = QLabel("Idle")
        self.dev_badge.setObjectName("Muted")
        self.ppl_chk = QCheckBox("Perplexity")
        self.ppl_chk.toggled.connect(lambda on: self.loss_chart.set_show_perplexity(on))
        chart_hdr.addWidget(self.dev_badge, 1)
        chart_hdr.addWidget(self.ppl_chk)
        ctrl.body.addLayout(chart_hdr)

        self.loss_chart = LossChartWidget()
        ctrl.body.addWidget(self.loss_chart)

        self.log_section = CollapsibleSection("Show Training Log", expanded=False)
        self.train_log = QPlainTextEdit()
        self.train_log.setObjectName("MonoLog")
        self.train_log.setReadOnly(True)
        self.train_log.setMaximumHeight(130)
        self.log_section.content_layout.addWidget(self.train_log)
        ctrl.body.addWidget(self.log_section)

        lay.addWidget(ctrl)
        self.target_stack.addWidget(page)

    def _build_colab_page(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        card = CardWidget("Train On Google Colab (2 Easy Steps)")

        acc_row = QHBoxLayout()
        acc_row.addWidget(QLabel("Colab GPU / TPU:"))
        self.colab_accel_combo = QComboBox()
        for k in ("colab_t4", "colab_l4", "colab_a100", "colab_tpu"):
            self.colab_accel_combo.addItem(HARDWARE_PROFILES[k]["label"], k)
        self.colab_accel_combo.currentIndexChanged.connect(lambda: self.apply_auto_tune())
        acc_row.addWidget(self.colab_accel_combo, 1)
        card.body.addLayout(acc_row)

        steps_lbl = QLabel(
            "1. Click <b>Create Colab Notebook</b> below, upload the saved <code>.ipynb</code> to Google Colab, and run all cells.<br>"
            "2. When Colab finishes and downloads your trained <code>.zip</code>, click <b>Import Finished Model</b> to test it here."
        )
        steps_lbl.setObjectName("Muted")
        steps_lbl.setWordWrap(True)
        card.body.addWidget(steps_lbl)

        act_row = QHBoxLayout()
        gen_btn = QPushButton("1. Create Colab Notebook (.ipynb)")
        gen_btn.setObjectName("PrimaryButton")
        gen_btn.clicked.connect(self._on_export_colab)

        open_exp_btn = QPushButton("Open Folder")
        open_exp_btn.clicked.connect(self._open_exports_dir)

        imp_btn = QPushButton("2. Import Finished Model...")
        imp_menu = QMenu(imp_btn)
        imp_menu.addAction("From Downloaded .zip Bundle...", lambda: self._on_import_trained(from_folder=False))
        imp_menu.addAction("From Extracted Folder...", lambda: self._on_import_trained(from_folder=True))
        imp_btn.setMenu(imp_menu)

        act_row.addWidget(gen_btn)
        act_row.addWidget(open_exp_btn)
        act_row.addStretch(1)
        act_row.addWidget(imp_btn)
        card.body.addLayout(act_row)

        self.colab_result_lbl = QLabel("")
        self.colab_result_lbl.setObjectName("Muted")
        self.colab_result_lbl.setWordWrap(True)
        card.body.addWidget(self.colab_result_lbl)

        # Collapsed Drive & Repo Options
        self.colab_opts_section = CollapsibleSection("Colab Drive & Repo Options", expanded=False)
        opt_form = QFormLayout()
        s = load_settings()
        self.colab_drive_edit = QLineEdit(s.get("colab_drive_root", "/content/drive/MyDrive/mini_gpt_runs"))
        self.colab_repo_edit = QLineEdit(s.get("colab_repo_url", "https://github.com/KngGoldeneye/mini-gpt"))
        self.chk_bundle_zip = QCheckBox("Bundle custom dataset .zip (when not using default Python corpus)")
        self.chk_bundle_zip.setChecked(True)
        self.chk_colab_web = QCheckBox("Include web export + download bundle cell")
        self.chk_colab_web.setChecked(True)
        opt_form.addRow("Drive Folder:", self.colab_drive_edit)
        opt_form.addRow("GitHub Repo:", self.colab_repo_edit)
        opt_form.addRow("", self.chk_bundle_zip)
        opt_form.addRow("", self.chk_colab_web)
        self.colab_opts_section.content_layout.addLayout(opt_form)
        card.body.addWidget(self.colab_opts_section)

        # Collapsed Copy-Paste Cells
        self.colab_cells_section = CollapsibleSection("Copy-Paste Cells (Manual Alternative)", expanded=False)
        c_top = QHBoxLayout()
        c_top.addWidget(QLabel("Copy cells individually or all at once into a blank Colab notebook:"))
        copy_cur_btn = QPushButton("Copy Cell")
        copy_cur_btn.clicked.connect(self._on_copy_current_cell)
        copy_all_btn = QPushButton("Copy All")
        copy_all_btn.clicked.connect(self._on_copy_all_cells)
        c_top.addStretch(1)
        c_top.addWidget(copy_cur_btn)
        c_top.addWidget(copy_all_btn)
        self.colab_cells_section.content_layout.addLayout(c_top)

        self.cells_tabs = QTabWidget()
        self.cells_tabs.setMinimumHeight(210)
        self.colab_cells_section.content_layout.addWidget(self.cells_tabs)
        card.body.addWidget(self.colab_cells_section)

        lay.addWidget(card)
        self.target_stack.addWidget(page)

    def _spin(self, lo: int, hi: int, val: int, step: int = 1) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        s.valueChanged.connect(self._on_field_changed)
        return s

    def _dspin(self, lo: float, hi: float, val: float, step: float = 0.05) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setDecimals(2)
        s.setValue(val)
        s.valueChanged.connect(self._on_field_changed)
        return s

    def set_theme(self, theme_name: str) -> None:
        self.loss_chart.set_theme(theme_name)

    def set_hardware_info(self, hw: dict[str, Any]) -> None:
        self._hw = hw
        self._sync_hardware_ui()

    def _sync_hardware_ui(self) -> None:
        self.pc_hw_lbl.setText(f"Detected on this PC: {self._hw.get('summary', 'CPU')}")
        torch_installed = self._hw.get("torch_installed", self._hw.get("torch_version") != "not installed")
        if not torch_installed:
            if self._hw.get("nvidia_smi_gpus"):
                g = self._hw["nvidia_smi_gpus"][0]
                self.cuda_banner_lbl.setText(
                    f"Detected {g['name']} ({g['vram_gb']} GB), and PyTorch is not installed yet. "
                    "Install CUDA PyTorch in Settings for local training, or switch to Google Colab mode."
                )
            else:
                self.cuda_banner_lbl.setText(
                    "PyTorch is not installed yet. Open Settings to install PyTorch for local training, "
                    "or switch to Google Colab mode."
                )
            self.cuda_banner.setVisible(True)
        elif self._hw.get("needs_cuda_pytorch") and self._hw.get("nvidia_smi_gpus"):
            g = self._hw["nvidia_smi_gpus"][0]
            self.cuda_banner_lbl.setText(
                f"Detected {g['name']} ({g['vram_gb']} GB), but PyTorch is currently CPU-only. "
                "Install CUDA PyTorch in Settings for fast local GPU training."
            )
            self.cuda_banner.setVisible(True)
        else:
            self.cuda_banner.setVisible(False)

    def set_target_mode(self, mode: str) -> None:
        self._target_mode = mode
        self.btn_local_mode.setChecked(mode == "local")
        self.btn_colab_mode.setChecked(mode == "colab")
        self.target_stack.setCurrentIndex(0 if mode == "local" else 1)
        self.apply_auto_tune()

    def refresh_datasets(self, select_path: str | None = None) -> None:
        cur = select_path or self.dataset_combo.currentData()
        self._datasets = list_datasets()
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for ds in self._datasets:
            lbl = f"{ds['label']} ({ds['train_chars'] / 1e6:.2f} MB)"
            self.dataset_combo.addItem(lbl, ds["path"])
        if not self._datasets:
            self.dataset_combo.addItem("No local dataset yet (Colab builds default Python corpus)", "")
        elif cur:
            idx = self.dataset_combo.findData(cur)
            if idx >= 0:
                self.dataset_combo.setCurrentIndex(idx)
        self.dataset_combo.blockSignals(False)
        self._update_auto_run_name()
        self._update_estimates_and_colab()

    def select_dataset_by_path(self, path: str) -> None:
        self.refresh_datasets(select_path=path)

    def refresh_runs(self) -> None:
        self._runs = list_runs()
        self.existing_runs_combo.clear()
        for r in self._runs:
            val_txt = f"val {r['best_val']:.3f}" if isinstance(r["best_val"], (int, float)) else "no eval yet"
            self.existing_runs_combo.addItem(f"{r['label']} (step {r['last_step']}, {val_txt})", r["path"])
        self._refresh_resume_button_state()

    def _on_run_name_edited(self, _txt: str) -> None:
        self._custom_run_name = True
        self._refresh_resume_button_state()
        self._refresh_colab_cells()

    def _update_auto_run_name(self) -> None:
        if self._custom_run_name:
            return
        ds = self._current_dataset_info()
        ds_part = sanitize_name(ds["id"], "custom") if ds else "minigpt"
        self.run_name_edit.setText(f"{ds_part}_{self._selected_preset}")
        self._refresh_resume_button_state()

    def _refresh_resume_button_state(self) -> None:
        if self.controller.is_running():
            return
        run_name = sanitize_name(self.run_name_edit.text().strip() or "minigpt_run", "minigpt_run")
        has_ckpt = os.path.isfile(os.path.join(RUNS_DIR, run_name, "last.pt")) or os.path.isfile(
            os.path.join(RUNS_DIR, run_name, "model.pt")
        )
        self.resume_btn.setEnabled(has_ckpt)

    def _current_dataset_info(self) -> dict[str, Any] | None:
        path = self.dataset_combo.currentData()
        for ds in self._datasets:
            if ds["path"] == path:
                return ds
        return None

    def _current_profile_key(self) -> str:
        if self._target_mode == "colab":
            return self.colab_accel_combo.currentData() or "colab_t4"
        return self.local_profile_combo.currentData() or "auto"

    def select_preset(self, key: str) -> None:
        self._selected_preset = key
        for k, card in self._preset_cards.items():
            card.set_selected(k == key)
        self._update_auto_run_name()
        self.apply_auto_tune()

    def apply_auto_tune(self) -> None:
        ds = self._current_dataset_info()
        ds_chars = ds["train_chars"] if ds else 0
        rec = recommend_training_config(
            self._selected_preset,
            dataset_chars=ds_chars,
            profile_key=self._current_profile_key(),
            hw_info=self._hw,
        )
        self._apply_config_to_fields(rec)

    def _apply_config_to_fields(self, cfg: dict[str, Any]) -> None:
        self._updating_fields = True
        try:
            self.sp_layer.setValue(int(cfg.get("n_layer", 8)))
            self.sp_head.setValue(int(cfg.get("n_head", 8)))
            self.sp_embd.setValue(int(cfg.get("n_embd", 384)))
            self.sp_mlp.setValue(int(cfg.get("mlp_hidden", 1024)))
            self.sp_block.setValue(int(cfg.get("block_size", 512)))
            self.sp_merges.setValue(int(cfg.get("merges", 4096)))
            self.sp_bs.setValue(int(cfg.get("batch_size", 32)))
            self.sp_accum.setValue(int(cfg.get("grad_accum", 1)))
            self.sp_iters.setValue(int(cfg.get("iters", 6000)))
            self.sp_warmup.setValue(int(cfg.get("warmup", 300)))
            self.ed_lr.setText(str(cfg.get("lr", 0.0008)))
            self.ed_min_lr.setText(str(cfg.get("min_lr", 0.00008)))
            self.sp_dropout.setValue(float(cfg.get("dropout", 0.15)))
            self.sp_short_frac.setValue(float(cfg.get("short_frac", 0.0)))
            self.sp_eval_every.setValue(int(cfg.get("eval_every", 100)))
            self.sp_patience.setValue(int(cfg.get("patience", 5)))
            idx = self.cb_amp.findData(cfg.get("amp", "auto"))
            if idx >= 0:
                self.cb_amp.setCurrentIndex(idx)
            self.chk_compile.setChecked(bool(cfg.get("compile", False)))
        finally:
            self._updating_fields = False
        self._update_estimates_and_colab()

    def _read_config_from_fields(self) -> dict[str, Any]:
        def _flt(txt: str, default: float) -> float:
            try:
                return float(txt)
            except ValueError:
                return default

        run_name = sanitize_name(self.run_name_edit.text().strip() or "minigpt_run", "minigpt_run")
        ds = self._current_dataset_info()
        return {
            "run_name": run_name,
            "preset": self._selected_preset,
            "data_dir": ds["path"] if ds else "",
            "out_dir": os.path.join(RUNS_DIR, run_name),
            "device": "tpu" if self._current_profile_key() == "colab_tpu" else (
                "cpu" if self._current_profile_key() == "cpu" else "auto"
            ),
            "n_layer": self.sp_layer.value(),
            "n_head": self.sp_head.value(),
            "n_embd": self.sp_embd.value(),
            "mlp_hidden": self.sp_mlp.value(),
            "block_size": self.sp_block.value(),
            "merges": self.sp_merges.value(),
            "batch_size": self.sp_bs.value(),
            "grad_accum": self.sp_accum.value(),
            "iters": self.sp_iters.value(),
            "warmup": self.sp_warmup.value(),
            "lr": _flt(self.ed_lr.text(), 8e-4),
            "min_lr": _flt(self.ed_min_lr.text(), 8e-5),
            "dropout": self.sp_dropout.value(),
            "short_block": min(256, self.sp_block.value()),
            "short_frac": self.sp_short_frac.value(),
            "eval_every": self.sp_eval_every.value(),
            "save_every": self.sp_eval_every.value(),
            "patience": self.sp_patience.value(),
            "amp": self.cb_amp.currentData(),
            "compile": self.chk_compile.isChecked(),
        }

    def _on_dataset_changed(self) -> None:
        self._update_auto_run_name()
        self.apply_auto_tune()

    def _on_field_changed(self) -> None:
        if not self._updating_fields:
            self._update_estimates_and_colab()

    def _update_estimates_and_colab(self) -> None:
        cfg = self._read_config_from_fields()
        params = estimate_num_params(
            cfg["n_layer"], cfg["n_head"], cfg["n_embd"], cfg["mlp_hidden"], cfg["merges"]
        )
        vram = estimate_vram_gb(
            params, cfg["batch_size"], cfg["block_size"], cfg["n_layer"], cfg["n_embd"], cfg["merges"], cfg["amp"]
        )
        mins = estimate_train_minutes(
            params, cfg["batch_size"], cfg["grad_accum"], cfg["block_size"], cfg["iters"], self._current_profile_key()
        )
        valid_heads = (cfg["n_embd"] % cfg["n_head"] == 0) and ((cfg["n_embd"] // cfg["n_head"]) % 2 == 0)
        head_warn = "" if valid_heads else "  •  WARNING: d_model / heads must be even!"
        self.estimate_lbl.setText(
            f"~{params / 1e6:.1f}M parameters  •  Needs ~{vram:.1f} GB GPU memory  •  Est. ~{mins:.1f} min{head_warn}"
        )
        self._refresh_colab_cells()

    def _colab_options(self) -> dict[str, Any]:
        accel = self._current_profile_key().replace("colab_", "")
        if accel not in ("t4", "l4", "a100", "tpu"):
            accel = "t4"
        return {
            "run_name": self.run_name_edit.text().strip() or "minigpt_colab",
            "accelerator": accel,
            "drive_root": self.colab_drive_edit.text().strip() or "/content/drive/MyDrive/mini_gpt_runs",
            "repo_url": self.colab_repo_edit.text().strip() or "https://github.com/KngGoldeneye/mini-gpt",
            "bundle_dataset_zip": self.chk_bundle_zip.isChecked(),
            "export_web": self.chk_colab_web.isChecked(),
        }

    def _refresh_colab_cells(self) -> None:
        cfg = self._read_config_from_fields()
        ds = self._current_dataset_info()
        self._colab_cells = build_colab_cells(ds, cfg, self._colab_options())
        cur_idx = max(0, self.cells_tabs.currentIndex())
        self.cells_tabs.clear()
        for c in self._colab_cells:
            w = QWidget()
            vl = QVBoxLayout(w)
            vl.setContentsMargins(8, 8, 8, 8)
            note = QLabel(html.escape(c["note"]).replace("**", ""))
            note.setObjectName("Muted")
            note.setWordWrap(True)
            code = QPlainTextEdit()
            code.setObjectName("MonoLog")
            code.setReadOnly(True)
            code.setPlainText(c["code"])
            vl.addWidget(note)
            vl.addWidget(code, 1)
            short_title = c["title"].split(".", 1)[0] + ". " + c["title"].split(".", 1)[-1].strip()[:18]
            self.cells_tabs.addTab(w, short_title)
        if cur_idx < self.cells_tabs.count():
            self.cells_tabs.setCurrentIndex(cur_idx)

    # ------------------------------------------------------------------ Local training actions
    def _start_training(self, resume: bool = False) -> None:
        if self.controller.is_running():
            return
        if importlib.util.find_spec("torch") is None:
            QMessageBox.warning(
                self,
                "PyTorch Required",
                "PyTorch is not installed in this Python environment.\n\n"
                "Open Tab 4 (Settings & GPU Setup) to install PyTorch, or switch to Google Colab mode.",
            )
            return
        cfg = self._read_config_from_fields()
        if (cfg["n_embd"] % cfg["n_head"] != 0) or ((cfg["n_embd"] // cfg["n_head"]) % 2 != 0):
            QMessageBox.warning(self, "Invalid Dimensions", "d_model must be divisible by heads and head_dim must be even.")
            return
        if not cfg["data_dir"] or not os.path.isfile(os.path.join(cfg["data_dir"], "train.txt")):
            QMessageBox.warning(self, "No Dataset", "Please create or select a dataset in Tab 1 first.")
            return

        self.train_log.clear()
        self.train_pbar.setValue(0)
        self.loss_chart.set_data([])
        try:
            self.controller.start(cfg, resume=resume)
            if resume and self.controller.history():
                self.loss_chart.set_data(self.controller.history())
        except Exception as exc:
            QMessageBox.critical(self, "Training Error", str(exc))

    def _on_load_existing_run(self) -> None:
        path = self.existing_runs_combo.currentData()
        run = next((r for r in self._runs if r["path"] == path), None)
        if not run:
            return
        self._custom_run_name = True
        self.run_name_edit.setText(run["id"])
        if run["config"]:
            self._apply_config_to_fields(run["config"])
            if run["config"].get("data_dir"):
                self.select_dataset_by_path(run["config"]["data_dir"])
        self.loss_chart.set_data(run["losses"])
        if run["losses"]:
            last = run["losses"][-1]
            self.metric_labels["step"].setText(str(last["step"]))
            self.metric_labels["train_loss"].setText(f"{last['train_loss']:.3f}")
            self.metric_labels["val_summary"].setText(f"{last['val_loss']:.3f} ({last['val_ppl']:.1f})")
            self.metric_labels["eta"].setText("Loaded")
        self._refresh_resume_button_state()

    def _on_log_line(self, line: str) -> None:
        self.train_log.appendPlainText(line)

    def _on_metrics_updated(self, m: dict[str, Any]) -> None:
        if "device_desc" in m:
            self.dev_badge.setText(f"Running on: {m['device_desc']}")
            return
        if "step" in m:
            step = m["step"]
            iters = max(1, m.get("target_iters", self.sp_iters.value()))
            pct = min(100, int((step / iters) * 100))
            self.train_pbar.setValue(pct)
            self.metric_labels["step"].setText(f"{step} / {iters}")
            self.metric_labels["train_loss"].setText(f"{m['train_loss']:.3f}")
            self.metric_labels["val_summary"].setText(f"{m['val_loss']:.3f} ({m['val_ppl']:.1f})")

            elapsed = max(1, m.get("elapsed", 0))
            eta_s = int(elapsed * max(0, iters - step) / max(1, step)) if step > 0 else 0
            self.metric_labels["eta"].setText(f"{elapsed}s (ETA {eta_s}s)")
            self.loss_chart.append_point(m)

    def _on_status_changed(self, state: str) -> None:
        running = state in ("running", "pausing", "stopping")
        self.start_btn.setEnabled(not running)
        self.resume_btn.setEnabled(not running)
        self.pause_btn.setEnabled(state == "running")
        self.stop_btn.setEnabled(running)
        if state == "running":
            self.metric_labels["eta"].setText("Starting...")
        elif not running:
            self._refresh_resume_button_state()

    def _on_training_finished(self, exit_code: int, state: str) -> None:
        self.refresh_runs()
        self.models_changed.emit()
        if state == "finished":
            self.train_pbar.setValue(100)
            self.metric_labels["eta"].setText("Finished")
        elif state == "paused":
            self.metric_labels["eta"].setText("Paused (Saved)")
        elif state == "stopped":
            self.metric_labels["eta"].setText("Stopped")
        else:
            self.metric_labels["eta"].setText(f"Error ({exit_code})")
            self.log_section.set_expanded(True)

    # ------------------------------------------------------------------ Colab export / import actions
    def _on_export_colab(self) -> None:
        cfg = self._read_config_from_fields()
        ds = self._current_dataset_info()
        bundle = export_colab_bundle(ds, cfg, self._colab_options())
        msg = f"Saved Colab notebook:\n{bundle['notebook_path']}"
        if bundle["dataset_zip_path"]:
            msg += f"\n\nSaved custom dataset zip (upload when Cell 3 prompts):\n{bundle['dataset_zip_path']}"
        self.colab_result_lbl.setText(msg)
        QMessageBox.information(self, "Colab Notebook Ready", msg)

    def _open_exports_dir(self) -> None:
        os.makedirs(EXPORTS_DIR, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(EXPORTS_DIR))

    def _on_copy_current_cell(self) -> None:
        idx = self.cells_tabs.currentIndex()
        if 0 <= idx < len(self._colab_cells):
            QApplication.clipboard().setText(self._colab_cells[idx]["code"])
            self.colab_result_lbl.setText(f"Copied '{self._colab_cells[idx]['title']}' to clipboard.")

    def _on_copy_all_cells(self) -> None:
        if self._colab_cells:
            QApplication.clipboard().setText(format_copy_paste_guide(self._colab_cells))
            self.colab_result_lbl.setText("Copied all Colab cells to clipboard.")

    def _on_import_trained(self, from_folder: bool) -> None:
        if from_folder:
            src = QFileDialog.getExistingDirectory(self, "Select Folder Containing model.pt + tokenizer.json")
        else:
            src, _ = QFileDialog.getOpenFileName(self, "Select Colab Trained Model Bundle (.zip)", "", "Zip Archives (*.zip)")
        if not src:
            return
        default_name = sanitize_name(os.path.splitext(os.path.basename(src))[0].replace("_trained", ""), "colab_model")
        run_name, ok = QInputDialog.getText(self, "Import Model", "Model name inside miniGPT Studio:", text=default_name)
        if not ok:
            return
        try:
            dst = import_trained_model(src, run_name)
            self.refresh_runs()
            self.models_changed.emit()
            reply = QMessageBox.question(
                self,
                "Model Imported",
                f"Imported model into:\n{dst}\n\nOpen Test Mode now?",
            )
            if reply == QMessageBox.Yes:
                self.open_test_requested.emit()
        except Exception as exc:
            QMessageBox.critical(self, "Import Failed", str(exc))
