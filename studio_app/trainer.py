"""Local training process controller (QProcess) with live metrics parsing and run discovery."""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from typing import Any

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from .config import REPO_DIR, RUNS_DIR, sanitize_name

_STEP_RE = re.compile(
    r"step\s+(\d+)\s+\|\s+train\s+([\d.]+)\s+\|\s+val\s+([\d.]+)\s+\|\s+val ppl\s+([\d.]+)\s+\|\s+lr\s+([\deE.+-]+)\s+\|\s+(\d+)s(.*)$"
)
_TOKENS_RE = re.compile(r"vocab\s+(\d+)\s+\|\s+train\s+([\d,]+)\s+tokens.*\|\s+val\s+([\d,]+)\s+tokens")
_MODEL_RE = re.compile(r"model:\s+([\d.]+)M\s+parameters")
_DEVICE_RE = re.compile(r"device:\s+(.+)")


def load_losses_csv(csv_path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not os.path.isfile(csv_path):
        return rows
    try:
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({
                    "step": int(r["step"]),
                    "train_loss": float(r["train_loss"]),
                    "val_loss": float(r["val_loss"]),
                    "val_ppl": float(r["val_ppl"]),
                    "lr": float(r["lr"]),
                })
    except Exception:
        pass
    return rows


def list_runs() -> list[dict[str, Any]]:
    """Discover training runs in runs/*/ and built-in checkpoints/."""
    items: list[dict[str, Any]] = []
    if os.path.isdir(RUNS_DIR):
        for name in sorted(os.listdir(RUNS_DIR)):
            d = os.path.join(RUNS_DIR, name)
            if os.path.isdir(d):
                items.append(_inspect_run_dir(name, d, is_legacy=False))

    legacy = os.path.join(REPO_DIR, "checkpoints")
    if os.path.isdir(legacy) and (
        os.path.isfile(os.path.join(legacy, "model.pt")) or os.path.isfile(os.path.join(legacy, "last.pt"))
    ):
        items.append(_inspect_run_dir("checkpoints (default)", legacy, is_legacy=True))
    return items


def _inspect_run_dir(name: str, path: str, is_legacy: bool) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    cfg_file = os.path.join(path, "run_config.json")
    if os.path.isfile(cfg_file):
        try:
            with open(cfg_file, encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            cfg = {}
    losses = load_losses_csv(os.path.join(path, "losses.csv"))
    best_val = min((r["val_loss"] for r in losses), default=cfg.get("val_loss"))
    last_step = losses[-1]["step"] if losses else cfg.get("step", 0)
    return {
        "id": "checkpoints" if is_legacy else name,
        "label": name,
        "path": path,
        "is_legacy": is_legacy,
        "has_model": os.path.isfile(os.path.join(path, "model.pt")),
        "has_last": os.path.isfile(os.path.join(path, "last.pt")),
        "has_tokenizer": os.path.isfile(os.path.join(path, "tokenizer.json")),
        "last_step": last_step,
        "best_val": best_val,
        "losses": losses,
        "config": cfg,
    }


class TrainingController(QObject):
    """Manage a background train.py QProcess and emit parsed progress signals."""

    log_line = Signal(str)
    metrics_updated = Signal(dict)
    status_changed = Signal(str)
    finished = Signal(int, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._proc: QProcess | None = None
        self._buffer = ""
        self._out_dir = ""
        self._run_name = ""
        self._target_iters = 0
        self._best_val = float("inf")
        self._history: list[dict[str, Any]] = []
        self._start_wall = 0.0
        self._pausing = False
        self._killing = False

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.state() != QProcess.NotRunning

    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def start(self, config: dict[str, Any], resume: bool = False) -> None:
        if self.is_running():
            raise RuntimeError("A training process is already running.")

        run_name = sanitize_name(config.get("run_name") or "minigpt_run", "minigpt_run")
        out_dir = config.get("out_dir") or os.path.join(RUNS_DIR, run_name)
        os.makedirs(out_dir, exist_ok=True)
        stop_file = os.path.join(out_dir, ".stop")
        if os.path.exists(stop_file):
            try:
                os.remove(stop_file)
            except OSError:
                pass

        data_dir = config.get("data_dir") or os.path.join(REPO_DIR, "data")
        if not os.path.isfile(os.path.join(data_dir, "train.txt")):
            raise FileNotFoundError(f"Dataset missing train.txt in: {data_dir}")

        self._run_name = run_name
        self._out_dir = out_dir
        self._target_iters = int(config.get("iters", 1600))
        self._best_val = float("inf")
        self._pausing = False
        self._killing = False
        self._buffer = ""
        self._start_wall = time.time()

        if resume:
            self._history = load_losses_csv(os.path.join(out_dir, "losses.csv"))
            if self._history:
                self._best_val = min(r["val_loss"] for r in self._history)
        else:
            self._history = []

        # Persist run metadata
        meta = dict(config)
        meta["run_name"] = run_name
        meta["out_dir"] = out_dir
        meta["data_dir"] = data_dir
        meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        args = [
            "-u",
            os.path.join(REPO_DIR, "train.py"),
            "--data_dir", data_dir,
            "--out_dir", out_dir,
            "--device", str(config.get("device", "auto")),
            "--amp", str(config.get("amp", "auto")),
            "--iters", str(int(config.get("iters", 1600))),
            "--batch_size", str(int(config.get("batch_size", 16))),
            "--grad_accum", str(int(config.get("grad_accum", 1))),
            "--block_size", str(int(config.get("block_size", 512))),
            "--n_layer", str(int(config.get("n_layer", 8))),
            "--n_head", str(int(config.get("n_head", 8))),
            "--n_embd", str(int(config.get("n_embd", 384))),
            "--mlp_hidden", str(int(config.get("mlp_hidden", 1024))),
            "--merges", str(int(config.get("merges", 4096))),
            "--lr", str(config.get("lr", 8e-4)),
            "--min_lr", str(config.get("min_lr", 8e-5)),
            "--warmup", str(int(config.get("warmup", 150))),
            "--weight_decay", str(config.get("weight_decay", 0.1)),
            "--grad_clip", str(config.get("grad_clip", 1.0)),
            "--dropout", str(config.get("dropout", 0.15)),
            "--short_block", str(int(config.get("short_block", 256))),
            "--short_frac", str(config.get("short_frac", 0.0)),
            "--eval_every", str(int(config.get("eval_every", 100))),
            "--save_every", str(int(config.get("save_every", config.get("eval_every", 100)))),
            "--patience", str(int(config.get("patience", 5))),
        ]
        if config.get("compile"):
            args.append("--compile")
        if resume:
            args.append("--resume")

        proc = QProcess(self)
        proc.setWorkingDirectory(REPO_DIR)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.finished.connect(self._on_finished)
        self._proc = proc

        self.status_changed.emit("running")
        self.log_line.emit(f"$ {sys.executable} {' '.join(args)}")
        proc.start(sys.executable, args)

    def pause_cleanly(self) -> None:
        if not self.is_running() or not self._out_dir:
            return
        self._pausing = True
        self.status_changed.emit("pausing")
        with open(os.path.join(self._out_dir, ".stop"), "w", encoding="utf-8") as f:
            f.write("stop\n")
        self.log_line.emit("[Studio] Pause requested — finishing current step and saving checkpoint...")

    def force_stop(self) -> None:
        if not self.is_running() or self._proc is None:
            return
        self._killing = True
        self.status_changed.emit("stopping")
        self._proc.terminate()
        if not self._proc.waitForFinished(2500):
            self._proc.kill()

    def _on_output(self) -> None:
        if self._proc is None:
            return
        chunk = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._buffer += chunk
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.rstrip("\r")
            self.log_line.emit(line)
            self._parse_line(line)

    def _parse_line(self, line: str) -> None:
        m_step = _STEP_RE.search(line)
        if m_step:
            step = int(m_step.group(1))
            tr = float(m_step.group(2))
            va = float(m_step.group(3))
            ppl = float(m_step.group(4))
            lr = float(m_step.group(5))
            elapsed = int(m_step.group(6))
            self._best_val = min(self._best_val, va)
            point = {
                "step": step,
                "train_loss": tr,
                "val_loss": va,
                "val_ppl": ppl,
                "lr": lr,
                "elapsed": elapsed,
                "best_val": self._best_val,
                "target_iters": self._target_iters,
            }
            if self._history and self._history[-1]["step"] == step:
                self._history[-1] = point
            else:
                self._history.append(point)
            self.metrics_updated.emit(point)
            return

        m_dev = _DEVICE_RE.search(line)
        if m_dev:
            self.metrics_updated.emit({"device_desc": m_dev.group(1).strip()})
            return

        m_tok = _TOKENS_RE.search(line)
        if m_tok:
            self.metrics_updated.emit({
                "vocab": int(m_tok.group(1)),
                "train_tokens": m_tok.group(2),
                "val_tokens": m_tok.group(3),
            })
            return

        m_mod = _MODEL_RE.search(line)
        if m_mod:
            self.metrics_updated.emit({"params_m": float(m_mod.group(1))})

    def _on_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        if self._buffer.strip():
            self.log_line.emit(self._buffer.strip())
            self._parse_line(self._buffer.strip())
            self._buffer = ""
        if self._killing:
            state = "stopped"
        elif self._pausing and exit_code == 0:
            state = "paused"
        elif exit_code == 0:
            state = "finished"
        else:
            state = "error"
        self.status_changed.emit(state)
        self.finished.emit(exit_code, state)
