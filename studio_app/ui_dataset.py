"""Tab 1: Dataset Studio — simple 3-step training data creator with progressive disclosure."""
from __future__ import annotations

import threading
from typing import Any

import prepare_data
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .config import load_settings
from .datasets import (
    CancelledError,
    build_dataset,
    delete_dataset,
    list_datasets,
    read_dataset_preview,
)
from .hardware import git_pull_latest
from .widgets import CardWidget, CollapsibleSection, ToggleCard


class DatasetBuildWorker(QThread):
    progress = Signal(str, int)
    finished_ok = Signal(dict)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, name: str, recipe: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.name = name
        self.recipe = recipe
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            result = build_dataset(
                self.name,
                self.recipe,
                progress_cb=lambda msg, pct: self.progress.emit(msg, pct),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit(result)
        except CancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class DatasetTab(QWidget):
    """Simple 3-step Dataset Studio with expandable advanced options."""

    datasets_changed = Signal()
    use_dataset_for_training = Signal(str)
    open_settings_requested = Signal()

    _SIZE_PRESETS = (
        (2.0, "Tiny (2 MB)"),
        (6.0, "Small (6 MB)"),
        (36.0, "Standard (36 MB)"),
        (60.0, "Large (60 MB)"),
    )
    _SHORT_TAGS = {
        "python_curated": "python",
        "english_prose": "english",
        "chat_qa": "chat",
        "local_files": "files",
        "hf_github": "web",
        "synthetic_llm": "ai",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._worker: DatasetBuildWorker | None = None
        self._datasets: list[dict[str, Any]] = []
        self._chat_files: list[str] = []
        self._local_paths: list[str] = []
        self._custom_name_edited = False
        self._syncing_size = False

        self.source_cards: dict[str, ToggleCard] = {}
        self.size_pills: dict[float, QPushButton] = {}
        self._detail_boxes: dict[str, QWidget] = {}
        self._weight_spins: dict[str, QDoubleSpinBox] = {}

        self._build_ui()
        self._sync_source_details()
        self._update_auto_name()
        self.refresh_datasets()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        t = QLabel("1. Create Training Data")
        t.setObjectName("Title")
        sub = QLabel("Pick the kind of data you want, pick a size, and click Create Dataset.")
        sub.setObjectName("Muted")
        tbox.addWidget(t)
        tbox.addWidget(sub)
        hdr.addLayout(tbox, 1)

        self.pull_btn = QPushButton("Pull Latest Updates")
        self.pull_btn.clicked.connect(self._on_git_pull)
        hdr.addWidget(self.pull_btn)
        outer.addLayout(hdr)

        # Scrollable main body
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body_w = QWidget()
        body = QVBoxLayout(body_w)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(12)
        scroll.setWidget(body_w)
        outer.addWidget(scroll, 1)

        # Step A: What should miniGPT learn?
        pick_card = CardWidget("Step 1 — What should miniGPT learn?")
        grid = QGridLayout()
        grid.setSpacing(10)

        tile_defs = [
            ("python_curated", "Python Code & Docs", "Python standard library, algorithms, libraries & docs.", True),
            ("english_prose", "English Books & Stories", "Classic books, Wikipedia articles & short stories.", False),
            ("chat_qa", "Chat & Q&A", "User / Assistant conversations for Chat mode.", False),
            ("local_files", "My Own Files", "Use your own .txt, .md, code, or chat files.", False),
            ("hf_github", "Web / Hugging Face / GitHub", "Pull a public Hugging Face dataset or GitHub repo.", False),
            ("synthetic_llm", "AI-Generated Data", "Use Ollama, Gemini, or OpenAI to write examples.", False),
        ]
        for idx, (key, title, desc, default_on) in enumerate(tile_defs):
            tc = ToggleCard(key, title, desc, checked=default_on)
            tc.toggled.connect(self._on_source_toggled)
            self.source_cards[key] = tc
            grid.addWidget(tc, idx // 3, idx % 3)
        pick_card.body.addLayout(grid)

        # Dynamic details container (shown ONLY when local_files, hf_github, or synthetic_llm is ON)
        self.details_container = QWidget()
        det_lay = QVBoxLayout(self.details_container)
        det_lay.setContentsMargins(0, 6, 0, 0)
        det_lay.setSpacing(8)
        self._build_dynamic_details(det_lay)
        pick_card.body.addWidget(self.details_container)
        body.addWidget(pick_card)

        # Step B: How much data?
        size_card = CardWidget("Step 2 — How much data?")
        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)
        for mb, label in self._SIZE_PRESETS:
            pill = QPushButton(label)
            pill.setObjectName("PillButton")
            pill.setCheckable(True)
            pill.setChecked(mb == 6.0)
            pill.clicked.connect(lambda _c=False, v=mb: self._on_size_pill_clicked(v))
            self.size_pills[mb] = pill
            pills_row.addWidget(pill)
        pills_row.addStretch(1)

        self.latest_chk = QCheckBox("Use latest live web / PyPI releases")
        self.latest_chk.setToolTip("Unchecked = reproducible pinned versions. Checked = latest releases from GitHub, PyPI, and Wikipedia.")
        pills_row.addWidget(self.latest_chk)
        size_card.body.addLayout(pills_row)

        # Collapsed "More Dataset Options" drawer
        self.more_options_section = CollapsibleSection("More Dataset Options", expanded=False)
        self._build_more_options(self.more_options_section.content_layout)
        size_card.body.addWidget(self.more_options_section)
        body.addWidget(size_card)

        # Step C: Build & Your Datasets
        build_card = CardWidget("Step 3 — Build & Train")
        act_row = QHBoxLayout()
        self.build_btn = QPushButton("Create Dataset")
        self.build_btn.setObjectName("PrimaryButton")
        self.build_btn.clicked.connect(self._on_build)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._on_cancel)

        self.status_lbl = QLabel("Ready — choose your options above and click Create Dataset.")
        self.status_lbl.setObjectName("Muted")
        act_row.addWidget(self.build_btn)
        act_row.addWidget(self.cancel_btn)
        act_row.addWidget(self.status_lbl, 1)
        build_card.body.addLayout(act_row)

        self.pbar = QProgressBar()
        self.pbar.setValue(0)
        build_card.body.addWidget(self.pbar)

        self.log_section = CollapsibleSection("Show Build Log", expanded=False)
        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("MonoLog")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(110)
        self.log_section.content_layout.addWidget(self.log_box)
        build_card.body.addWidget(self.log_section)
        body.addWidget(build_card)

        # Saved datasets card
        saved_card = CardWidget("Your Datasets")
        self.ds_table = QTableWidget(0, 3)
        self.ds_table.setHorizontalHeaderLabels(["Dataset", "Size", "Docs"])
        self.ds_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.ds_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.ds_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.ds_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.ds_table.setMinimumHeight(130)
        saved_card.body.addWidget(self.ds_table)

        ds_btns = QHBoxLayout()
        ref_btn = QPushButton("Refresh")
        ref_btn.clicked.connect(self.refresh_datasets)
        prev_btn = QPushButton("Preview")
        prev_btn.clicked.connect(self._on_preview_dataset)
        del_btn = QPushButton("Delete")
        del_btn.clicked.connect(self._on_delete_dataset)
        train_btn = QPushButton("Use for Training  ->")
        train_btn.setObjectName("PrimaryButton")
        train_btn.clicked.connect(self._on_train_with_selected)
        ds_btns.addWidget(ref_btn)
        ds_btns.addWidget(prev_btn)
        ds_btns.addWidget(del_btn)
        ds_btns.addStretch(1)
        ds_btns.addWidget(train_btn)
        saved_card.body.addLayout(ds_btns)
        body.addWidget(saved_card)

    def _build_dynamic_details(self, parent_lay: QVBoxLayout) -> None:
        # Local files box
        loc_box = CardWidget("My Own Files — Pick Files or Folders")
        loc_btns = QHBoxLayout()
        b_files = QPushButton("Add Files...")
        b_files.clicked.connect(self._on_add_local_files)
        b_dir = QPushButton("Add Folder...")
        b_dir.clicked.connect(self._on_add_local_folder)
        b_clr = QPushButton("Clear")
        b_clr.clicked.connect(self._on_clear_local)
        loc_btns.addWidget(b_files)
        loc_btns.addWidget(b_dir)
        loc_btns.addWidget(b_clr)
        loc_btns.addStretch(1)
        loc_box.body.addLayout(loc_btns)
        self.local_list = QListWidget()
        self.local_list.setMaximumHeight(64)
        loc_box.body.addWidget(self.local_list)
        self._detail_boxes["local_files"] = loc_box
        parent_lay.addWidget(loc_box)

        # HF & GitHub box
        hf_box = CardWidget("Web / Hugging Face / GitHub Source")
        hf_form = QFormLayout()
        hf_form.setSpacing(6)
        self.hf_id = QLineEdit()
        self.hf_id.setPlaceholderText("e.g. roneneldan/TinyStories or Salesforce/wikitext")
        self.gh_urls = QPlainTextEdit()
        self.gh_urls.setMaximumHeight(52)
        self.gh_urls.setPlaceholderText("Optional GitHub repo URLs (one per line)")
        hf_form.addRow("Hugging Face ID:", self.hf_id)
        hf_form.addRow("GitHub URL(s):", self.gh_urls)
        hf_box.body.addLayout(hf_form)
        self._detail_boxes["hf_github"] = hf_box
        parent_lay.addWidget(hf_box)

        # Synthetic LLM box
        syn_box = CardWidget("AI-Generated Data — What should the AI write?")
        syn_form = QFormLayout()
        syn_form.setSpacing(6)
        self.syn_topic = QLineEdit("Python programming tips, clean algorithms, and debugging Q&A")

        row2 = QHBoxLayout()
        self.syn_style = QComboBox()
        self.syn_style.addItems(["Chat / Q&A", "Python Code + Docstrings", "Short Stories / Prose", "Factual Articles"])
        self.syn_count = QSpinBox()
        self.syn_count.setRange(4, 2000)
        self.syn_count.setValue(40)
        self.syn_provider = QComboBox()
        self.syn_provider.addItem("Local Ollama", "ollama")
        self.syn_provider.addItem("Google Gemini API", "gemini")
        self.syn_provider.addItem("OpenAI-Compatible API", "openai")
        cfg_btn = QPushButton("Configure API / Ollama...")
        cfg_btn.clicked.connect(self.open_settings_requested.emit)
        row2.addWidget(self.syn_style, 1)
        row2.addWidget(QLabel("Examples:"))
        row2.addWidget(self.syn_count)
        row2.addWidget(self.syn_provider, 1)
        row2.addWidget(cfg_btn)

        syn_form.addRow("Topic:", self.syn_topic)
        syn_form.addRow("Style / AI:", row2)
        syn_box.body.addLayout(syn_form)
        self._detail_boxes["synthetic_llm"] = syn_box
        parent_lay.addWidget(syn_box)

    def _build_more_options(self, lay: QVBoxLayout) -> None:
        form = QFormLayout()
        form.setSpacing(8)

        self.name_edit = QLineEdit("python_6mb")
        self.name_edit.textEdited.connect(self._on_name_edited)

        self.size_spin = QDoubleSpinBox()
        self.size_spin.setRange(0.1, 500.0)
        self.size_spin.setSingleStep(1.0)
        self.size_spin.setValue(6.0)
        self.size_spin.setSuffix(" MB")
        self.size_spin.valueChanged.connect(self._on_size_spin_changed)

        form.addRow("Dataset Name:", self.name_edit)
        form.addRow("Exact Size (MB):", self.size_spin)

        # Mix weights
        w_row = QHBoxLayout()
        for key, label in (
            ("python_curated", "Python"),
            ("english_prose", "English"),
            ("chat_qa", "Chat"),
            ("local_files", "Files"),
            ("hf_github", "HF/Git"),
            ("synthetic_llm", "AI"),
        ):
            sp = QDoubleSpinBox()
            sp.setRange(0.1, 10.0)
            sp.setSingleStep(0.5)
            sp.setValue(1.0)
            sp.setFixedWidth(60)
            self._weight_spins[key] = sp
            w_row.addWidget(QLabel(f"{label}:"))
            w_row.addWidget(sp)
        w_row.addStretch(1)
        form.addRow("Mix Weights:", w_row)

        # Python categories
        self.py_cats: dict[str, QCheckBox] = {}
        cat_grid = QGridLayout()
        for idx, cat in enumerate(prepare_data.TARGETS.keys()):
            cb = QCheckBox(cat)
            cb.setChecked(True)
            self.py_cats[cat] = cb
            cat_grid.addWidget(cb, idx // 3, idx % 3)
        form.addRow("Python Subsets:", cat_grid)

        # English prose options
        eng_row = QHBoxLayout()
        self.eng_gutenberg = QCheckBox("Gutenberg Books")
        self.eng_gutenberg.setChecked(True)
        self.eng_wiki = QCheckBox("Wikipedia")
        self.eng_wiki.setChecked(True)
        self.eng_tiny = QCheckBox("TinyStories")
        self.eng_tiny.setChecked(True)
        self.wiki_topics = QLineEdit("Python, artificial intelligence, space, mathematics")
        eng_row.addWidget(self.eng_gutenberg)
        eng_row.addWidget(self.eng_wiki)
        eng_row.addWidget(self.eng_tiny)
        eng_row.addWidget(self.wiki_topics, 1)
        form.addRow("English Options:", eng_row)

        # Chat options
        chat_row = QHBoxLayout()
        self.chat_preset = QComboBox()
        self.chat_preset.addItem("Alpaca 52K (tatsu-lab/alpaca)", "alpaca")
        self.chat_preset.addItem("Databricks Dolly 15K", "dolly")
        self.chat_preset.addItem("No Robots (HuggingFaceH4/no_robots)", "no_robots")
        self.chat_preset.addItem("Local Chat Files Only", "local_only")
        add_chat_btn = QPushButton("Add Chat .json/.jsonl...")
        add_chat_btn.clicked.connect(self._on_add_chat_files)
        self.chat_files_lbl = QLabel("No local chat files.")
        self.chat_files_lbl.setObjectName("Muted")
        chat_row.addWidget(self.chat_preset, 1)
        chat_row.addWidget(add_chat_btn)
        chat_row.addWidget(self.chat_files_lbl)
        form.addRow("Chat Source:", chat_row)

        # Local & HF/GitHub extra options
        extra_row = QHBoxLayout()
        self.local_clean_chk = QCheckBox("Strip MD/RST markup from local files")
        self.local_clean_chk.setChecked(True)
        self.hf_col = QLineEdit()
        self.hf_col.setPlaceholderText("HF Column (auto)")
        self.gh_exts = QLineEdit(".py,.md,.txt")
        self.gh_exts.setFixedWidth(110)
        extra_row.addWidget(self.local_clean_chk)
        extra_row.addWidget(QLabel("HF Col:"))
        extra_row.addWidget(self.hf_col)
        extra_row.addWidget(QLabel("Git Exts:"))
        extra_row.addWidget(self.gh_exts)
        form.addRow("Parsing Options:", extra_row)

        lay.addLayout(form)

    # ------------------------------------------------------------------ Interactions & auto-defaults
    def _on_source_toggled(self, _checked: bool) -> None:
        self._sync_source_details()
        self._update_auto_name()

    def _sync_source_details(self) -> None:
        any_visible = False
        for key, box in self._detail_boxes.items():
            vis = self.source_cards[key].isChecked()
            box.setVisible(vis)
            if vis:
                any_visible = True
        self.details_container.setVisible(any_visible)

    def _on_size_pill_clicked(self, mb: float) -> None:
        self._syncing_size = True
        try:
            for val, btn in self.size_pills.items():
                btn.setChecked(abs(val - mb) < 1e-6)
            self.size_spin.setValue(mb)
        finally:
            self._syncing_size = False
        self._update_auto_name()

    def _on_size_spin_changed(self, mb: float) -> None:
        if not self._syncing_size:
            for val, btn in self.size_pills.items():
                btn.setChecked(abs(val - mb) < 1e-6)
            self._update_auto_name()

    def _on_name_edited(self, _text: str) -> None:
        self._custom_name_edited = True

    def _update_auto_name(self) -> None:
        if self._custom_name_edited:
            return
        active = [self._SHORT_TAGS[k] for k, card in self.source_cards.items() if card.isChecked()]
        stem = "_".join(active[:3]) if active else "custom"
        mb = float(self.size_spin.value())
        mb_str = f"{int(mb)}mb" if mb.is_integer() else f"{mb:.1f}mb".replace(".", "_")
        self.name_edit.setText(f"{stem}_{mb_str}")

    def _on_git_pull(self) -> None:
        self.pull_btn.setEnabled(False)
        ok, msg = git_pull_latest()
        self.pull_btn.setEnabled(True)
        self.log_box.appendPlainText(f"[git pull] {msg}")
        if ok:
            QMessageBox.information(self, "Repo Synced", msg or "Repository is up to date.")
        else:
            QMessageBox.warning(self, "Git Pull Notice", msg)

    def _on_add_chat_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Chat JSON / JSONL / Text Files", "", "Chat Files (*.json *.jsonl *.txt);;All Files (*)"
        )
        if files:
            for f in files:
                if f not in self._chat_files:
                    self._chat_files.append(f)
            self.chat_files_lbl.setText(f"{len(self._chat_files)} file(s)")

    def _on_add_local_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Training Files", "", "Text & Code (*.txt *.md *.rst *.py *.json *.jsonl *.js *.ts);;All Files (*)"
        )
        for f in files:
            if f not in self._local_paths:
                self._local_paths.append(f)
                self.local_list.addItem(f)

    def _on_add_local_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of Text/Code Files")
        if folder and folder not in self._local_paths:
            self._local_paths.append(folder)
            self.local_list.addItem(folder)

    def _on_clear_local(self) -> None:
        self._local_paths.clear()
        self.local_list.clear()

    def _collect_recipe(self) -> dict[str, Any]:
        settings = load_settings()
        return {
            "name": self.name_edit.text().strip() or "my_dataset",
            "target_mb": float(self.size_spin.value()),
            "mode": "latest" if self.latest_chk.isChecked() else "pinned",
            "sources": {
                "python_curated": {
                    "enabled": self.source_cards["python_curated"].isChecked(),
                    "weight": float(self._weight_spins["python_curated"].value()),
                    "options": {
                        "categories": [k for k, cb in self.py_cats.items() if cb.isChecked()],
                    },
                },
                "english_prose": {
                    "enabled": self.source_cards["english_prose"].isChecked(),
                    "weight": float(self._weight_spins["english_prose"].value()),
                    "options": {
                        "subtypes": [
                            s for s, cb in (
                                ("gutenberg", self.eng_gutenberg),
                                ("wikipedia", self.eng_wiki),
                                ("tinystories", self.eng_tiny),
                            ) if cb.isChecked()
                        ],
                        "wiki_topics": self.wiki_topics.text().strip(),
                    },
                },
                "chat_qa": {
                    "enabled": self.source_cards["chat_qa"].isChecked(),
                    "weight": float(self._weight_spins["chat_qa"].value()),
                    "options": {
                        "preset": self.chat_preset.currentData(),
                        "local_files": list(self._chat_files),
                    },
                },
                "local_files": {
                    "enabled": self.source_cards["local_files"].isChecked(),
                    "weight": float(self._weight_spins["local_files"].value()),
                    "options": {
                        "paths": list(self._local_paths),
                        "clean_markup": self.local_clean_chk.isChecked(),
                    },
                },
                "hf_github": {
                    "enabled": self.source_cards["hf_github"].isChecked(),
                    "weight": float(self._weight_spins["hf_github"].value()),
                    "options": {
                        "hf_dataset": self.hf_id.text().strip(),
                        "hf_column": self.hf_col.text().strip(),
                        "github_urls": [u.strip() for u in self.gh_urls.toPlainText().splitlines() if u.strip()],
                        "github_exts": self.gh_exts.text().strip(),
                    },
                },
                "synthetic_llm": {
                    "enabled": self.source_cards["synthetic_llm"].isChecked(),
                    "weight": float(self._weight_spins["synthetic_llm"].value()),
                    "options": {
                        "provider": self.syn_provider.currentData(),
                        "style": self.syn_style.currentText(),
                        "num_examples": int(self.syn_count.value()),
                        "topic": self.syn_topic.text().strip(),
                        "llm_config": settings,
                    },
                },
            },
        }

    def _on_build(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        recipe = self._collect_recipe()
        if not any(v["enabled"] for v in recipe["sources"].values()):
            QMessageBox.warning(self, "Nothing Selected", "Click at least one source tile above to include it.")
            return
        if recipe["sources"]["local_files"]["enabled"] and not self._local_paths:
            QMessageBox.warning(self, "No Files Added", "Add at least one file or folder under 'My Own Files'.")
            return
        if (
            recipe["sources"]["hf_github"]["enabled"]
            and not recipe["sources"]["hf_github"]["options"]["hf_dataset"]
            and not recipe["sources"]["hf_github"]["options"]["github_urls"]
        ):
            QMessageBox.warning(self, "No Web Source", "Enter a Hugging Face Dataset ID or GitHub URL.")
            return

        self.log_box.clear()
        self.pbar.setValue(0)
        self.build_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.status_lbl.setText("Starting dataset build...")

        self._worker = DatasetBuildWorker(recipe["name"], recipe, self)
        self._worker.progress.connect(self._on_build_progress)
        self._worker.finished_ok.connect(self._on_build_done)
        self._worker.cancelled.connect(self._on_build_cancelled)
        self._worker.failed.connect(self._on_build_failed)
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.status_lbl.setText("Cancelling...")
            self.cancel_btn.setEnabled(False)

    def _on_build_progress(self, msg: str, pct: int) -> None:
        self.pbar.setValue(pct)
        self.status_lbl.setText(msg)
        self.log_box.appendPlainText(msg)

    def _on_build_done(self, res: dict[str, Any]) -> None:
        self.build_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.pbar.setValue(100)
        msg = f"Ready! '{res['name']}' created ({res['train_chars'] / 1e6:.2f} MB, {res['train_docs']} docs)."
        self.status_lbl.setText(msg)
        self.log_box.appendPlainText(msg)
        self.refresh_datasets()
        self.datasets_changed.emit()

    def _on_build_cancelled(self) -> None:
        self.build_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.status_lbl.setText("Build cancelled.")
        self.log_box.appendPlainText("Build cancelled.")

    def _on_build_failed(self, err: str) -> None:
        self.build_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setVisible(False)
        self.status_lbl.setText("Build failed — see log below.")
        self.log_box.appendPlainText(f"ERROR: {err}")
        self.log_section.set_expanded(True)
        QMessageBox.critical(self, "Dataset Build Failed", err)

    def refresh_datasets(self) -> None:
        self._datasets = list_datasets()
        self.ds_table.setRowCount(len(self._datasets))
        for row, ds in enumerate(self._datasets):
            self.ds_table.setItem(row, 0, QTableWidgetItem(ds["label"]))
            self.ds_table.setItem(row, 1, QTableWidgetItem(f"{ds['train_chars'] / 1e6:.2f} MB"))
            self.ds_table.setItem(row, 2, QTableWidgetItem(str(ds["train_docs"] or "-")))
        if self._datasets and self.ds_table.currentRow() < 0:
            self.ds_table.selectRow(0)

    def _selected_dataset(self) -> dict[str, Any] | None:
        row = self.ds_table.currentRow()
        if 0 <= row < len(self._datasets):
            return self._datasets[row]
        return None

    def _on_preview_dataset(self) -> None:
        ds = self._selected_dataset()
        if not ds:
            QMessageBox.information(self, "Select Dataset", "Select a dataset row first.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Preview: {ds['label']}")
        dlg.resize(720, 480)
        lay = QVBoxLayout(dlg)
        txt = QPlainTextEdit()
        txt.setObjectName("MonoLog")
        txt.setReadOnly(True)
        txt.setPlainText(read_dataset_preview(ds["path"], 6000))
        lay.addWidget(txt)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        lay.addWidget(close_btn, alignment=Qt.AlignRight)
        dlg.exec()

    def _on_train_with_selected(self) -> None:
        ds = self._selected_dataset()
        if not ds:
            if self._datasets:
                ds = self._datasets[0]
            else:
                QMessageBox.information(self, "No Dataset", "Create a dataset first.")
                return
        self.use_dataset_for_training.emit(ds["path"])

    def _on_delete_dataset(self) -> None:
        ds = self._selected_dataset()
        if not ds:
            return
        if ds["is_legacy"]:
            QMessageBox.information(self, "Default Dataset", "The built-in data/ folder cannot be deleted from here.")
            return
        reply = QMessageBox.question(self, "Delete Dataset", f"Delete dataset '{ds['label']}'?")
        if reply == QMessageBox.Yes:
            delete_dataset(ds["id"])
            self.refresh_datasets()
            self.datasets_changed.emit()
