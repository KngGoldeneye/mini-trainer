"""Tab 3: Test Mode — spacious Completion & Chat playground with toggleable Controls & Inspector."""
from __future__ import annotations

import html
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .inference import (
    GenerationWorker,
    WebPreviewServer,
    discover_models,
    export_model_to_web,
    load_model_entry,
)
from .widgets import CardWidget, CollapsibleSection, ProbBarsWidget


class TestTab(QWidget):
    """Spacious Completion + Chat playground with collapsible Controls & Inspector sidebar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._models: list[dict[str, Any]] = []
        self._loaded_id: str | None = None
        self._loaded_bundle: tuple[Any, Any, dict[str, Any], Any] | None = None
        self._worker: GenerationWorker | None = None
        self._mode = "completion"
        self._stream_tokens: list[dict[str, Any]] = []
        self._prompt_html = ""
        self._chat_history: list[tuple[str, str]] = []
        self._current_chat_reply = ""
        self._selected_tok_idx: int | None = None
        self._preview_server = WebPreviewServer()

        self._build_ui()
        self.refresh_models()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        tbox = QVBoxLayout()
        t = QLabel("3. Test Mode")
        t.setObjectName("Title")
        sub = QLabel("Try your trained miniGPT in Complete Text or Chat mode, or preview it in your browser.")
        sub.setObjectName("Muted")
        tbox.addWidget(t)
        tbox.addWidget(sub)
        hdr.addLayout(tbox, 1)

        self.btn_mode_comp = QPushButton("Complete Text")
        self.btn_mode_comp.setObjectName("SegButton")
        self.btn_mode_comp.setCheckable(True)
        self.btn_mode_comp.setChecked(True)
        self.btn_mode_comp.clicked.connect(lambda: self.set_test_mode("completion"))

        self.btn_mode_chat = QPushButton("Chat")
        self.btn_mode_chat.setObjectName("SegButton")
        self.btn_mode_chat.setCheckable(True)
        self.btn_mode_chat.clicked.connect(lambda: self.set_test_mode("chat"))

        self.inspector_toggle_btn = QPushButton("Controls & Inspector")
        self.inspector_toggle_btn.setObjectName("SegButton")
        self.inspector_toggle_btn.setCheckable(True)
        self.inspector_toggle_btn.setChecked(False)
        self.inspector_toggle_btn.toggled.connect(self._on_toggle_inspector)

        hdr.addWidget(self.btn_mode_comp)
        hdr.addWidget(self.btn_mode_chat)
        hdr.addSpacing(6)
        hdr.addWidget(self.inspector_toggle_btn)
        outer.addLayout(hdr)

        # Compact Model + Web Export Bar
        mbar = CardWidget()
        mrow = QHBoxLayout()
        mrow.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._on_model_combo_changed)
        mrow.addWidget(self.model_combo, 1)

        ref_btn = QPushButton("Refresh")
        ref_btn.clicked.connect(self.refresh_models)

        self.export_web_btn = QPushButton("Export to Web Demo")
        self.export_web_btn.clicked.connect(self._on_export_web)

        self.preview_web_btn = QPushButton("Preview in Browser")
        self.preview_web_btn.setObjectName("PrimaryButton")
        self.preview_web_btn.clicked.connect(self._on_preview_web)

        for b in (ref_btn, self.export_web_btn, self.preview_web_btn):
            mrow.addWidget(b)
        mbar.body.addLayout(mrow)

        self.model_status_lbl = QLabel("Pick a model and click Generate or Send.")
        self.model_status_lbl.setObjectName("Muted")
        mbar.body.addWidget(self.model_status_lbl)
        outer.addWidget(mbar)

        # Main Splitter
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split, 1)

        # Left side: Spacious Completion / Chat stack
        self.play_stack = QStackedWidget()
        split.addWidget(self.play_stack)
        self._build_completion_page()
        self._build_chat_page()

        # Right side: Toggleable Controls & Inspector (hidden by default)
        self.right_panel = QWidget()
        rlay = QVBoxLayout(self.right_panel)
        rlay.setContentsMargins(8, 0, 0, 0)
        rlay.setSpacing(10)

        samp_card = CardWidget("Generation Controls")
        sform = QFormLayout()
        sform.setSpacing(8)

        self.sl_temp, self.lb_temp = self._slider(0, 150, 70, lambda v: f"{v / 100:.2f}")
        self.sl_len, self.lb_len = self._slider(20, 800, 200, lambda v: f"{v} tok")
        sform.addRow(self._slider_label("Creativity", self.lb_temp), self.sl_temp)
        sform.addRow(self._slider_label("Max Length", self.lb_len), self.sl_len)
        samp_card.body.addLayout(sform)

        self.more_sampling_section = CollapsibleSection("More Sampling Knobs", expanded=False)
        mform = QFormLayout()
        mform.setSpacing(8)
        self.sl_topk, self.lb_topk = self._slider(0, 100, 40, lambda v: "Off" if v == 0 else str(v))
        self.sl_topp, self.lb_topp = self._slider(50, 100, 95, lambda v: f"{v / 100:.2f}")
        self.sl_rep, self.lb_rep = self._slider(100, 150, 110, lambda v: f"{v / 100:.2f}")
        self.seed_edit = QLineEdit()
        self.seed_edit.setPlaceholderText("Random (optional int)")
        mform.addRow(self._slider_label("Top-k", self.lb_topk), self.sl_topk)
        mform.addRow(self._slider_label("Top-p", self.lb_topp), self.sl_topp)
        mform.addRow(self._slider_label("Rep. Penalty", self.lb_rep), self.sl_rep)
        mform.addRow("Seed:", self.seed_edit)
        self.more_sampling_section.content_layout.addLayout(mform)

        rst_btn = QPushButton("Reset Defaults")
        rst_btn.clicked.connect(self._reset_sampling)
        self.more_sampling_section.content_layout.addWidget(rst_btn)
        samp_card.body.addWidget(self.more_sampling_section)
        rlay.addWidget(samp_card)

        prob_card = CardWidget("Next-Token Probabilities")
        self.prob_bars = ProbBarsWidget()
        prob_card.body.addWidget(self.prob_bars, 1)
        rlay.addWidget(prob_card, 1)

        split.addWidget(self.right_panel)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.right_panel.setVisible(False)

    def _build_completion_page(self) -> None:
        page = CardWidget()
        chips = QHBoxLayout()
        presets = [
            ("Binary Search", 'def binary_search(arr, target):\n    """'),
            ("Stack Class", "class Stack:\n    def __init__(self):\n"),
            ("Essay", "The main argument for this change is"),
            ("Story", "Once upon a time, in a quiet forest,"),
        ]
        for label, txt in presets:
            b = QPushButton(label)
            b.clicked.connect(lambda _c=False, p=txt: self.prompt_edit.setPlainText(p))
            chips.addWidget(b)
        chips.addStretch(1)
        page.body.addLayout(chips)

        self.prompt_edit = QPlainTextEdit('def binary_search(arr, target):\n    """')
        self.prompt_edit.setObjectName("MonoLog")
        self.prompt_edit.setMaximumHeight(100)
        page.body.addWidget(self.prompt_edit)

        act = QHBoxLayout()
        self.gen_btn = QPushButton("Generate")
        self.gen_btn.setObjectName("PrimaryButton")
        self.gen_btn.clicked.connect(self._on_generate_completion)

        self.stop_gen_btn = QPushButton("Stop")
        self.stop_gen_btn.setObjectName("DangerButton")
        self.stop_gen_btn.setEnabled(False)
        self.stop_gen_btn.clicked.connect(self._on_stop_generation)

        clr_btn = QPushButton("Clear")
        clr_btn.clicked.connect(self._on_clear_completion)

        act.addWidget(self.gen_btn)
        act.addWidget(self.stop_gen_btn)
        act.addWidget(clr_btn)
        act.addStretch(1)
        tip = QLabel("Tip: click any highlighted token to inspect its probabilities")
        tip.setObjectName("Muted")
        act.addWidget(tip)
        page.body.addLayout(act)

        self.comp_browser = QTextBrowser()
        self.comp_browser.setObjectName("StreamView")
        self.comp_browser.setOpenLinks(False)
        self.comp_browser.anchorClicked.connect(self._on_token_clicked)
        page.body.addWidget(self.comp_browser, 1)

        self.play_stack.addWidget(page)

    def _build_chat_page(self) -> None:
        page = CardWidget()
        self.chat_browser = QTextBrowser()
        self.chat_browser.setObjectName("StreamView")
        self.chat_browser.setOpenLinks(False)
        self.chat_browser.anchorClicked.connect(self._on_token_clicked)
        page.body.addWidget(self.chat_browser, 1)

        in_row = QHBoxLayout()
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Ask miniGPT something...")
        self.chat_input.returnPressed.connect(self._on_send_chat)

        self.chat_send_btn = QPushButton("Send")
        self.chat_send_btn.setObjectName("PrimaryButton")
        self.chat_send_btn.clicked.connect(self._on_send_chat)

        self.chat_stop_btn = QPushButton("Stop")
        self.chat_stop_btn.setObjectName("DangerButton")
        self.chat_stop_btn.setEnabled(False)
        self.chat_stop_btn.clicked.connect(self._on_stop_generation)

        clr_chat = QPushButton("Clear")
        clr_chat.clicked.connect(self._on_clear_chat)

        in_row.addWidget(self.chat_input, 1)
        in_row.addWidget(self.chat_send_btn)
        in_row.addWidget(self.chat_stop_btn)
        in_row.addWidget(clr_chat)
        page.body.addLayout(in_row)

        self.play_stack.addWidget(page)

    def _slider(self, lo: int, hi: int, val: int, fmt) -> tuple[QSlider, QLabel]:
        sl = QSlider(Qt.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(val)
        lb = QLabel(fmt(val))
        lb.setObjectName("Muted")
        sl.valueChanged.connect(lambda v: lb.setText(fmt(v)))
        return sl, lb

    def _slider_label(self, name: str, val_lbl: QLabel) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel(name))
        h.addWidget(val_lbl)
        return w

    def _on_toggle_inspector(self, visible: bool) -> None:
        self.right_panel.setVisible(visible)

    def _reset_sampling(self) -> None:
        self.sl_temp.setValue(70)
        self.sl_topk.setValue(40)
        self.sl_topp.setValue(95)
        self.sl_rep.setValue(110)
        self.sl_len.setValue(200)
        self.seed_edit.clear()

    def set_theme(self, theme_name: str) -> None:
        self.prob_bars.set_theme(theme_name)
        self._render_stream()

    def set_test_mode(self, mode: str) -> None:
        self._mode = mode
        self.btn_mode_comp.setChecked(mode == "completion")
        self.btn_mode_chat.setChecked(mode == "chat")
        self.play_stack.setCurrentIndex(0 if mode == "completion" else 1)

    def refresh_models(self) -> None:
        cur_id = self.model_combo.currentData()
        self._models = discover_models()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for m in self._models:
            self.model_combo.addItem(m["label"], m["id"])
        if cur_id:
            idx = self.model_combo.findData(cur_id)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        self.model_combo.blockSignals(False)
        if not self._models:
            self.model_status_lbl.setText("No models found yet — train or import one in Tab 2.")
        else:
            self._loaded_id = None
            self._loaded_bundle = None
            self.model_status_lbl.setText("Ready — click Generate or Send.")

    def _selected_model_entry(self) -> dict[str, Any] | None:
        mid = self.model_combo.currentData()
        return next((m for m in self._models if m["id"] == mid), None)

    def _on_model_combo_changed(self) -> None:
        self._loaded_id = None
        self._loaded_bundle = None
        entry = self._selected_model_entry()
        if entry:
            self.model_status_lbl.setText(f"Selected: {entry['label']}")

    def _ensure_model_loaded(self) -> bool:
        entry = self._selected_model_entry()
        if not entry:
            QMessageBox.information(self, "No Model", "No trained models available. Train or import a model first.")
            return False
        if self._loaded_id == entry["id"] and self._loaded_bundle is not None:
            return True
        try:
            self.model_status_lbl.setText(f"Loading {entry['label']}...")
            model, tok, ck, dev = load_model_entry(entry)
            self._loaded_id = entry["id"]
            self._loaded_bundle = (model, tok, ck, dev)
            self.model_status_lbl.setText(
                f"Loaded: {model.num_params() / 1e6:.2f}M params  •  ctx {model.cfg.block_size}  •  device {dev}"
            )
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Load Failed", str(exc))
            self.model_status_lbl.setText("Model load failed.")
            return False

    def _sampling_kwargs(self) -> dict[str, Any]:
        seed_txt = self.seed_edit.text().strip()
        seed = None
        if seed_txt:
            try:
                seed = int(seed_txt)
            except ValueError:
                seed = None
        return {
            "temperature": self.sl_temp.value() / 100.0,
            "top_k": self.sl_topk.value(),
            "top_p": self.sl_topp.value() / 100.0,
            "repetition_penalty": self.sl_rep.value() / 100.0,
            "max_tokens": self.sl_len.value(),
            "seed": seed,
        }

    def _set_generating(self, active: bool) -> None:
        self.gen_btn.setEnabled(not active)
        self.chat_send_btn.setEnabled(not active)
        self.stop_gen_btn.setEnabled(active)
        self.chat_stop_btn.setEnabled(active)

    def _on_generate_completion(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if not self._ensure_model_loaded():
            return
        model, tok, _ck, dev = self._loaded_bundle  # type: ignore[misc]
        prompt = self.prompt_edit.toPlainText()
        self._stream_tokens = []
        self._selected_tok_idx = None
        self._prompt_html = f"<span style='opacity:0.78;'>{self._html_escape_pre(prompt)}</span>"
        self._render_stream()

        self._set_generating(True)
        self._worker = GenerationWorker(
            model, tok, dev, prompt, mode="completion", parent=self, **self._sampling_kwargs()
        )
        self._worker.token_generated.connect(self._on_token_generated)
        self._worker.finished_ok.connect(self._on_generation_done)
        self._worker.failed.connect(self._on_generation_failed)
        self._worker.start()

    def _on_send_chat(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        msg = self.chat_input.text().strip()
        if not msg:
            return
        if not self._ensure_model_loaded():
            return

        model, tok, _ck, dev = self._loaded_bundle  # type: ignore[misc]
        self.chat_input.clear()
        self._chat_history.append(("User", msg))
        self._current_chat_reply = ""
        self._stream_tokens = []
        self._selected_tok_idx = None

        prompt_parts = [f"{role}: {text}" for role, text in self._chat_history]
        prompt = "\n".join(prompt_parts) + "\nAssistant:"

        self._render_chat()
        self._set_generating(True)
        self._worker = GenerationWorker(
            model, tok, dev, prompt, mode="chat", parent=self, **self._sampling_kwargs()
        )
        self._worker.token_generated.connect(self._on_token_generated)
        self._worker.finished_ok.connect(self._on_generation_done)
        self._worker.failed.connect(self._on_generation_failed)
        self._worker.start()

    def _on_stop_generation(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()

    def _on_clear_completion(self) -> None:
        self._stream_tokens = []
        self._prompt_html = ""
        self._selected_tok_idx = None
        self.comp_browser.clear()
        self.prob_bars.set_candidates([], "Generate or click any output token to inspect probabilities")

    def _on_clear_chat(self) -> None:
        self._chat_history = []
        self._current_chat_reply = ""
        self._stream_tokens = []
        self.chat_browser.clear()

    def _on_token_generated(self, data: dict[str, Any]) -> None:
        idx = len(self._stream_tokens)
        self._stream_tokens.append(data)
        self._selected_tok_idx = idx
        self.prob_bars.set_candidates(
            data["candidates"],
            f"Token #{idx + 1}: {data['text']!r} ({data['final_prob'] * 100:.1f}%)",
        )
        if self._mode == "completion":
            self._render_stream()
        else:
            self._current_chat_reply += data["text"]
            self._render_chat()

    def _on_generation_done(self, full_gen: str) -> None:
        self._set_generating(False)
        if self._mode == "chat":
            cleaned = full_gen.split("\n\n\n", 1)[0].split("\nUser:", 1)[0].split("\nSystem:", 1)[0].strip()
            self._chat_history.append(("Assistant", cleaned))
            self._current_chat_reply = ""
            self._render_chat()

    def _on_generation_failed(self, err: str) -> None:
        self._set_generating(False)
        QMessageBox.critical(self, "Generation Failed", err)

    def _on_token_clicked(self, url: QUrl) -> None:
        s = url.toString()
        if not s.startswith("tok:"):
            return
        try:
            idx = int(s.split(":", 1)[1])
        except ValueError:
            return
        if 0 <= idx < len(self._stream_tokens):
            self._selected_tok_idx = idx
            d = self._stream_tokens[idx]
            self.prob_bars.set_candidates(
                d["candidates"],
                f"Token #{idx + 1}: {d['text']!r} (raw {d['raw_prob'] * 100:.1f}% -> final {d['final_prob'] * 100:.1f}%)",
            )
            if not self.inspector_toggle_btn.isChecked():
                self.inspector_toggle_btn.setChecked(True)
            if self._mode == "chat":
                self._render_chat()
            else:
                self._render_stream()

    def _html_escape_pre(self, txt: str) -> str:
        return html.escape(txt).replace("\n", "<br>").replace(" ", "&nbsp;")

    def _render_tokens_html(self) -> str:
        parts = []
        for idx, t in enumerate(self._stream_tokens):
            sel = idx == self._selected_tok_idx
            bg = "rgba(46, 194, 126, 0.35)" if sel else "rgba(79, 140, 255, 0.12)"
            txt = self._html_escape_pre(t["text"])
            parts.append(
                f"<a href='tok:{idx}' style='text-decoration:none; color:inherit; "
                f"background:{bg}; border-radius:3px;'>{txt}</a>"
            )
        return "".join(parts)

    def _render_stream(self) -> None:
        body = self._prompt_html + self._render_tokens_html()
        self.comp_browser.setHtml(f"<pre style='white-space:pre-wrap; font-family:inherit;'>{body}</pre>")
        self.comp_browser.moveCursor(QTextCursor.End)

    def _render_chat(self) -> None:
        blocks = []
        for role, msg in self._chat_history:
            col = "#4f8cff" if role == "User" else "#2ec27e"
            blocks.append(
                f"<div style='margin-bottom:8px;'><b style='color:{col};'>{role}:</b> "
                f"<span>{self._html_escape_pre(msg)}</span></div>"
            )
        if self._worker is not None and self._worker.isRunning():
            blocks.append(
                f"<div style='margin-bottom:8px;'><b style='color:#2ec27e;'>Assistant:</b> "
                f"{self._render_tokens_html()}</div>"
            )
        self.chat_browser.setHtml("".join(blocks))
        self.chat_browser.moveCursor(QTextCursor.End)

    def _on_export_web(self) -> None:
        entry = self._selected_model_entry()
        if not entry:
            return
        data_dir = entry.get("config", {}).get("data_dir")
        ok, msg = export_model_to_web(entry, data_dir=data_dir)
        self.refresh_models()
        if ok:
            QMessageBox.information(self, "Web Demo Exported", msg or "Exported model to web/model.json + web/model.bin.")
        else:
            QMessageBox.warning(self, "Web Export Failed", msg)

    def _on_preview_web(self) -> None:
        url = self._preview_server.start(open_browser=True)
        self.model_status_lbl.setText(f"Web Demo preview running at {url}")

    def shutdown(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(1500)
        self._preview_server.stop()
