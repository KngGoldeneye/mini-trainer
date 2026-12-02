"""Model discovery, streaming generation with top-k probability inspection, web export & preview server."""
from __future__ import annotations

import functools
import http.server
import json
import math
import os
import socketserver
import subprocess
import sys
import threading
import webbrowser
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QThread, Signal

from bpe import BPETokenizer
from .config import REPO_DIR, RUNS_DIR, estimate_num_params
from .trainer import load_losses_csv

if TYPE_CHECKING:
    import torch
    from model import GPT


def discover_models() -> list[dict[str, Any]]:
    """Find all trained models across runs/*/, checkpoints/, and web/ (int8 export)."""
    models: list[dict[str, Any]] = []

    if os.path.isdir(RUNS_DIR):
        for name in sorted(os.listdir(RUNS_DIR)):
            d = os.path.join(RUNS_DIR, name)
            if os.path.isdir(d):
                entry = _inspect_ckpt_dir(name, d, source_type="run")
                if entry:
                    models.append(entry)

    ckpt_dir = os.path.join(REPO_DIR, "checkpoints")
    if os.path.isdir(ckpt_dir):
        entry = _inspect_ckpt_dir("checkpoints (Built-in)", ckpt_dir, source_type="checkpoints")
        if entry:
            models.append(entry)

    web_dir = os.path.join(REPO_DIR, "web")
    w_json = os.path.join(web_dir, "model.json")
    w_bin = os.path.join(web_dir, "model.bin")
    if os.path.isfile(w_json) and os.path.isfile(w_bin):
        try:
            with open(w_json, encoding="utf-8") as f:
                meta = json.load(f)
            cfg = meta.get("config", {})
            params = estimate_num_params(
                cfg.get("n_layer", 8),
                cfg.get("n_head", 8),
                cfg.get("n_embd", 384),
                cfg.get("mlp_hidden", 1024),
                max(0, cfg.get("vocab_size", 4192) - 96),
            )
            models.append({
                "id": "web_int8",
                "label": f"web/ Live Demo (int8, {params / 1e6:.1f}M, step {meta.get('step', '?')})",
                "source_type": "web_int8",
                "path": web_dir,
                "ckpt_path": w_json,
                "tokenizer_path": w_json,
                "step": meta.get("step", 0),
                "val_loss": meta.get("val_loss", 0.0),
                "config": cfg,
                "params": params,
            })
        except Exception:
            pass

    return models


def _inspect_ckpt_dir(label: str, folder: str, source_type: str) -> dict[str, Any] | None:
    tok_path = os.path.join(folder, "tokenizer.json")
    if not os.path.isfile(tok_path):
        return None
    ckpt_name = next((fn for fn in ("model.pt", "final.pt", "last.pt") if os.path.isfile(os.path.join(folder, fn))), None)
    if not ckpt_name:
        return None
    ckpt_path = os.path.join(folder, ckpt_name)

    cfg: dict[str, Any] = {}
    step = 0
    val_loss = None
    run_cfg_path = os.path.join(folder, "run_config.json")
    if os.path.isfile(run_cfg_path):
        try:
            with open(run_cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
            step = cfg.get("step", 0)
            val_loss = cfg.get("val_loss")
        except Exception:
            cfg = {}

    losses = load_losses_csv(os.path.join(folder, "losses.csv"))
    if losses:
        step = max(step, losses[-1]["step"])
        val_loss = min(r["val_loss"] for r in losses)

    params = 0
    if "n_layer" in cfg and "n_embd" in cfg and "mlp_hidden" in cfg:
        merges = cfg.get("merges", max(0, cfg.get("vocab_size", 4192) - 96))
        params = estimate_num_params(cfg["n_layer"], cfg.get("n_head", 8), cfg["n_embd"], cfg["mlp_hidden"], merges)
    else:
        try:
            import torch

            ck = torch.load(ckpt_path, map_location="cpu")
            c = ck.get("config", {})
            cfg = c
            step = ck.get("step", step)
            val_loss = ck.get("val_loss", val_loss)
            params = estimate_num_params(
                c.get("n_layer", 8),
                c.get("n_head", 8),
                c.get("n_embd", 384),
                c.get("mlp_hidden", 1024),
                max(0, c.get("vocab_size", 4192) - 96),
            )
        except Exception:
            pass

    val_str = f", val {val_loss:.2f}" if isinstance(val_loss, (int, float)) else ""
    p_str = f"{params / 1e6:.1f}M" if params else "?"
    return {
        "id": f"{source_type}:{label}",
        "label": f"{label} ({p_str}, step {step}{val_str})",
        "source_type": source_type,
        "path": folder,
        "ckpt_path": ckpt_path,
        "tokenizer_path": tok_path,
        "step": step,
        "val_loss": val_loss,
        "config": cfg,
        "params": params,
    }


def load_model_entry(entry: dict[str, Any], device_pref: str = "auto") -> tuple[GPT, BPETokenizer, dict[str, Any], torch.device]:
    """Load PyTorch checkpoint or dequantized web int8 model."""
    try:
        import torch
        import runtime
        from model import GPT, GPTConfig
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to load and run models locally.\n"
            "Open Tab 4 (Settings & GPU Setup) to install PyTorch, or run:\n"
            "  pip install torch numpy"
        ) from exc

    dev = runtime.device(device_pref)
    if entry.get("source_type") == "web_int8":
        web_dir = entry["path"]
        with open(os.path.join(web_dir, "model.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(web_dir, "model.bin"), "rb") as f:
            blob = f.read()
        try:
            import numpy as np
        except ImportError:
            np = None  # type: ignore[assignment]

        buf = bytearray(blob) if np is None else None
        sd: dict[str, torch.Tensor] = {}
        for name, t in meta["tensors"].items():
            if name.endswith(".scale"):
                continue
            n = int(math.prod(t["shape"]))
            if np is not None:
                if t["dtype"] == "float32":
                    w = np.frombuffer(blob, dtype="<f4", count=n, offset=t["offset"]).reshape(t["shape"])
                elif t["dtype"] == "int8":
                    q = np.frombuffer(blob, dtype=np.int8, count=n, offset=t["offset"]).reshape(t["shape"])
                    st = meta["tensors"][t["scale"]]
                    scale = np.frombuffer(blob, dtype="<f4", count=t["shape"][0], offset=st["offset"])
                    w = q.astype(np.float32) * scale[:, None]
                else:
                    raise ValueError(f"Unsupported tensor dtype in web model: {t['dtype']}")
                sd[name] = torch.from_numpy(np.array(w, dtype=np.float32))
            else:
                if t["dtype"] == "float32":
                    sd[name] = (
                        torch.frombuffer(buf, dtype=torch.float32, count=n, offset=t["offset"])
                        .reshape(t["shape"])
                        .clone()
                    )
                elif t["dtype"] == "int8":
                    q = (
                        torch.frombuffer(buf, dtype=torch.int8, count=n, offset=t["offset"])
                        .reshape(t["shape"])
                        .float()
                    )
                    st = meta["tensors"][t["scale"]]
                    scale = torch.frombuffer(buf, dtype=torch.float32, count=t["shape"][0], offset=st["offset"])
                    sd[name] = (q * scale[:, None]).clone()
                else:
                    raise ValueError(f"Unsupported tensor dtype in web model: {t['dtype']}")
        sd["head.weight"] = sd["tok_emb.weight"]
        model = GPT(GPTConfig(**meta["config"]))
        model.load_state_dict(sd)
        model.to(dev).eval()
        tok = BPETokenizer(meta["tokenizer"]["merges"])
        return model, tok, meta, dev

    ck = torch.load(entry["ckpt_path"], map_location="cpu")
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    tok = BPETokenizer.load(entry["tokenizer_path"])
    return model, tok, ck, dev


def _compute_filtered_probs(
    logits: torch.Tensor,
    context: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> torch.Tensor:
    """Apply repetition penalty -> temperature -> top-k -> top-p to produce final distribution."""
    import torch

    flt = logits.float().clone()
    if repetition_penalty != 1.0:
        seen = torch.unique(context)
        v = flt[seen]
        flt[seen] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
    if temperature <= 0:
        out = torch.zeros_like(flt)
        out[flt.argmax()] = 1.0
        return out
    flt = flt / temperature
    if top_k and top_k > 0:
        kth = torch.topk(flt, min(top_k, flt.numel())).values[-1]
        flt[flt < kth] = -float("inf")
    if top_p < 1.0:
        sorted_logits, order = torch.sort(flt, descending=True)
        probs = torch.softmax(sorted_logits, -1)
        cum = probs.cumsum(-1)
        drop = cum - probs >= top_p
        flt[order[drop]] = -float("inf")
    return torch.softmax(flt, -1)


class GenerationWorker(QThread):
    """Stream tokens and next-token probability distributions off the UI thread."""

    token_generated = Signal(dict)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        model: GPT,
        tokenizer: BPETokenizer,
        device: torch.device,
        prompt: str,
        mode: str = "completion",
        max_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        seed: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.prompt = prompt
        self.mode = mode
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        self._stop_flag = threading.Event()

    def request_stop(self) -> None:
        self._stop_flag.set()

    def run(self) -> None:
        try:
            import torch
            from model import sample_next

            if self.seed is not None:
                torch.manual_seed(int(self.seed))
            ids = self.tok.encode(self.prompt) or self.tok.encode("\n")
            idx = torch.tensor([ids], dtype=torch.long, device=self.device)
            generated_text = ""

            with torch.no_grad():
                for step in range(self.max_tokens):
                    if self._stop_flag.is_set():
                        break
                    ctx = idx[:, -self.model.cfg.block_size:]
                    logits = self.model(ctx)[0][:, -1, :][0].detach().cpu().float()
                    raw_probs = torch.softmax(logits, dim=-1)
                    final_probs = _compute_filtered_probs(
                        logits, ctx[0].detach().cpu(),
                        self.temperature, self.top_k, self.top_p, self.repetition_penalty,
                    )
                    nxt_id = int(
                        sample_next(
                            logits,
                            ctx[0].detach().cpu(),
                            temperature=self.temperature,
                            top_k=self.top_k,
                            top_p=self.top_p,
                            repetition_penalty=self.repetition_penalty,
                        ).item()
                    )

                    # Top candidate list (top 8 by final prob, supplemented by raw prob)
                    top_final = torch.topk(final_probs, min(8, final_probs.numel())).indices.tolist()
                    top_raw = torch.topk(raw_probs, min(4, raw_probs.numel())).indices.tolist()
                    seen_ids: list[int] = []
                    for tid in top_final + top_raw:
                        if tid not in seen_ids:
                            seen_ids.append(tid)
                        if len(seen_ids) >= 8:
                            break
                    seen_ids.sort(key=lambda tid: (float(final_probs[tid]), float(raw_probs[tid])), reverse=True)

                    candidates = [
                        {
                            "token_id": tid,
                            "text": self.tok.decode([tid]),
                            "raw_prob": float(raw_probs[tid]),
                            "final_prob": float(final_probs[tid]),
                            "chosen": tid == nxt_id,
                        }
                        for tid in seen_ids
                    ]

                    tok_text = self.tok.decode([nxt_id])
                    generated_text += tok_text
                    idx = torch.cat([idx, torch.tensor([[nxt_id]], dtype=torch.long, device=self.device)], dim=1)

                    self.token_generated.emit({
                        "step": step,
                        "token_id": nxt_id,
                        "text": tok_text,
                        "raw_prob": float(raw_probs[nxt_id]),
                        "final_prob": float(final_probs[nxt_id]),
                        "candidates": candidates,
                    })

                    if "\n\n\n" in generated_text:
                        break
                    if self.mode == "chat" and ("\nUser:" in generated_text or "\nSystem:" in generated_text):
                        break

            self.finished_ok.emit(generated_text)
        except Exception as exc:
            self.failed.emit(str(exc))


def export_model_to_web(entry: dict[str, Any], data_dir: str | None = None) -> tuple[bool, str]:
    """Run export_web.py for a PyTorch checkpoint entry to update web/model.json + web/model.bin."""
    if entry.get("source_type") == "web_int8":
        return True, "The web demo is already using web/model.json + web/model.bin."

    cmd = [
        sys.executable,
        os.path.join(REPO_DIR, "export_web.py"),
        entry["ckpt_path"],
        entry["tokenizer_path"],
        "--web_dir", os.path.join(REPO_DIR, "web"),
    ]
    if data_dir and os.path.isfile(os.path.join(data_dir, "val.txt")):
        cmd.extend(["--data_dir", data_dir])
    elif os.path.isfile(os.path.join(REPO_DIR, "data", "val.txt")):
        cmd.extend(["--data_dir", os.path.join(REPO_DIR, "data")])
    else:
        # Avoid stale val.txt mismatch if no matching data_dir passed
        cmd.extend(["--data_dir", os.path.join(REPO_DIR, ".nonexistent_val_skip")])

    res = subprocess.run(cmd, cwd=REPO_DIR, capture_output=True, text=True, timeout=120)
    output = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode == 0, output


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebPreviewServer:
    """Lightweight localhost static server for index.html + web/."""

    def __init__(self, root_dir: str = REPO_DIR) -> None:
        self.root_dir = root_dir
        self._server: _ReusableTCPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    def start(self, open_browser: bool = True) -> str:
        if self._server is None:
            handler = functools.partial(_QuietHandler, directory=self.root_dir)
            self._server = _ReusableTCPServer(("127.0.0.1", 0), handler)
            self.port = self._server.server_address[1]
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        url = f"http://127.0.0.1:{self.port}/index.html"
        if open_browser:
            webbrowser.open(url)
        return url

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
            self._thread = None
            self.port = None
