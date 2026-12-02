"""Shared paths, model presets, parameter/VRAM estimators, and persistent settings."""
from __future__ import annotations

import copy
import json
import os
from typing import Any

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(REPO_DIR, "datasets")
RUNS_DIR = os.path.join(REPO_DIR, "runs")
EXPORTS_DIR = os.path.join(REPO_DIR, "exports", "colab")
CACHE_DIR = os.path.join(REPO_DIR, ".cache")
SETTINGS_PATH = os.path.join(REPO_DIR, ".studio_settings.json")

BASE_VOCAB_SIZE = 96  # newline + 95 printable ASCII chars in bpe.BASE_CHARS

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "nano": {
        "name": "Nano",
        "tagline": "Fast tests & CPU-friendly",
        "n_layer": 4,
        "n_head": 4,
        "n_embd": 192,
        "mlp_hidden": 512,
        "block_size": 256,
        "merges": 2048,
        "recommended_mb": 2.0,
    },
    "small": {
        "name": "Small (v2)",
        "tagline": "Classic miniGPT v2 — compact & fast",
        "n_layer": 6,
        "n_head": 6,
        "n_embd": 288,
        "mlp_hidden": 576,
        "block_size": 512,
        "merges": 3000,
        "recommended_mb": 6.0,
    },
    "medium": {
        "name": "Medium (v3)",
        "tagline": "Recommended default — balanced code & prose",
        "n_layer": 8,
        "n_head": 8,
        "n_embd": 384,
        "mlp_hidden": 1024,
        "block_size": 512,
        "merges": 4096,
        "recommended_mb": 36.0,
    },
    "large": {
        "name": "Large",
        "tagline": "High quality — RTX 5060 Ti / Colab T4 & L4",
        "n_layer": 12,
        "n_head": 8,
        "n_embd": 512,
        "mlp_hidden": 1408,
        "block_size": 512,
        "merges": 6144,
        "recommended_mb": 60.0,
    },
    "xl": {
        "name": "XL",
        "tagline": "Maximum capacity — 5060 Ti 16GB / Colab L4 & A100",
        "n_layer": 14,
        "n_head": 12,
        "n_embd": 768,
        "mlp_hidden": 2048,
        "block_size": 512,
        "merges": 8192,
        "recommended_mb": 100.0,
    },
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "theme": "windows",
    "source_mode": "pinned",
    "ollama_url": "http://localhost:11434",
    "ollama_model": "",
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "openai_base_url": "https://api.openai.com/v1",
    "openai_api_key": "",
    "openai_model": "gpt-4o-mini",
    "colab_drive_root": "/content/drive/MyDrive/mini_gpt_runs",
    "colab_repo_url": "https://github.com/KngGoldeneye/mini-gpt",
}


def ensure_workspace_dirs() -> None:
    """Create standard workspace directories when needed."""
    for d in (DATASETS_DIR, RUNS_DIR, EXPORTS_DIR, CACHE_DIR):
        os.makedirs(d, exist_ok=True)


def sanitize_name(name: str, fallback: str = "custom") -> str:
    """Turn a user-entered dataset or run name into a safe folder name."""
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (name or "").strip())
    cleaned = cleaned.strip("_-")
    return cleaned or fallback


def estimate_num_params(n_layer: int, n_head: int, n_embd: int, mlp_hidden: int, merges: int) -> int:
    """Exact parameter count matching model.GPT(GPTConfig(...)).num_params()."""
    _ = n_head  # validated for divisibility; parameter count depends on n_embd
    vocab = BASE_VOCAB_SIZE + merges
    tok_emb = vocab * n_embd  # head.weight is tied to tok_emb.weight
    per_block = (
        2 * n_embd                  # norm1 + norm2 RMSNorm gains
        + 4 * n_embd * n_embd       # qkv (3*n_embd^2) + proj (n_embd^2)
        + 3 * n_embd * mlp_hidden   # SwiGLU w1, w2, w3
    )
    return tok_emb + n_layer * per_block + n_embd  # + final norm_f


def estimate_vram_gb(
    params: int,
    batch_size: int,
    block_size: int,
    n_layer: int,
    n_embd: int,
    merges: int,
    amp_mode: str = "auto",
) -> float:
    """Estimate peak GPU VRAM usage in GB for local/Colab training."""
    vocab = BASE_VOCAB_SIZE + merges
    bytes_per_param = 16.0  # fp32 weights (4) + grads (4) + AdamW m,v (8)
    model_bytes = params * bytes_per_param
    act_dtype = 2.0 if amp_mode != "off" else 4.0
    # Per-layer activations + causal attention scores + output logits
    act_per_token = n_layer * (10 * n_embd + 2 * block_size) * act_dtype
    logits_bytes = batch_size * block_size * vocab * 4.0
    act_bytes = batch_size * block_size * act_per_token + logits_bytes
    cuda_overhead = 0.45 * (1024 ** 3)
    return round((model_bytes + act_bytes + cuda_overhead) / (1024 ** 3), 2)


def estimate_train_minutes(
    params: int,
    batch_size: int,
    grad_accum: int,
    block_size: int,
    iters: int,
    profile_key: str = "auto",
) -> float:
    """Rough training duration estimate in minutes for a given hardware profile."""
    tokens_total = max(1, batch_size * max(1, grad_accum) * block_size * iters)
    # Approximate effective TFLOP/s (small transformers get lower utilization than huge ones)
    tflops_map = {
        "rtx_5060_ti_16gb": 22.0,
        "rtx_5060_ti_8gb": 20.0,
        "colab_a100": 45.0,
        "colab_l4": 14.0,
        "colab_t4": 5.5,
        "colab_tpu": 24.0,
        "cpu": 0.12,
    }
    eff_tflops = tflops_map.get(profile_key, 8.0)
    flops_per_token = 6.0 * max(1, params)
    # Kernel launch overhead floor per step (~1.5 ms on GPU, ~15 ms on CPU)
    step_floor = 0.015 if profile_key == "cpu" else 0.0025
    compute_secs = (tokens_total * flops_per_token) / (eff_tflops * 1e12)
    eval_overhead = (iters / 100.0) * (1.2 if profile_key != "cpu" else 4.0)
    total_secs = compute_secs + iters * grad_accum * step_floor + eval_overhead
    return max(0.2, round(total_secs / 60.0, 1))


def load_settings() -> dict[str, Any]:
    """Load persisted studio settings merged with defaults."""
    data = copy.deepcopy(DEFAULT_SETTINGS)
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                data.update(saved)
        except Exception:
            pass
    return data


def save_settings(settings: dict[str, Any]) -> None:
    """Save studio settings atomically."""
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp, SETTINGS_PATH)
