"""Hardware detection, RTX 5060 Ti / Colab auto-tuning, CUDA PyTorch helper, and git sync."""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from typing import Any

from .config import MODEL_PRESETS, REPO_DIR, estimate_num_params, estimate_train_minutes, estimate_vram_gb

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "auto": {"label": "Auto (Detected Hardware)", "vram_gb": None, "kind": "auto"},
    "rtx_5060_ti_16gb": {"label": "NVIDIA RTX 5060 Ti (16 GB)", "vram_gb": 16.0, "kind": "cuda", "bf16": True},
    "rtx_5060_ti_8gb": {"label": "NVIDIA RTX 5060 Ti (8 GB)", "vram_gb": 8.0, "kind": "cuda", "bf16": True},
    "colab_t4": {"label": "Google Colab T4 (15 GB, Free)", "vram_gb": 15.0, "kind": "cuda", "bf16": False},
    "colab_l4": {"label": "Google Colab L4 (24 GB)", "vram_gb": 24.0, "kind": "cuda", "bf16": True},
    "colab_a100": {"label": "Google Colab A100 (40 GB)", "vram_gb": 40.0, "kind": "cuda", "bf16": True},
    "colab_tpu": {"label": "Google Colab TPU (v5e-1)", "vram_gb": 16.0, "kind": "tpu", "bf16": True},
    "cpu": {"label": "Local CPU Only", "vram_gb": 0.0, "kind": "cpu", "bf16": False},
}

CUDA_INSTALL_PRESETS: dict[str, dict[str, Any]] = {
    "cu132": {
        "label": "PyTorch + CUDA 13.2 (Recommended for RTX 50-series / PyTorch 2.15+)",
        "args": [
            "-m", "pip", "install", "--upgrade", "--force-reinstall",
            "torch", "--index-url", "https://download.pytorch.org/whl/cu132",
        ],
    },
    "cu134": {
        "label": "PyTorch + CUDA 13.4 (Latest CUDA 13.4+ drivers)",
        "args": [
            "-m", "pip", "install", "--upgrade", "--force-reinstall",
            "torch", "--index-url", "https://download.pytorch.org/whl/cu134",
        ],
    },
    "cu130": {
        "label": "PyTorch + CUDA 13.0",
        "args": [
            "-m", "pip", "install", "--upgrade", "--force-reinstall",
            "torch", "--index-url", "https://download.pytorch.org/whl/cu130",
        ],
    },
    "cu128": {
        "label": "PyTorch + CUDA 12.8 (Older drivers / Python 3.10-3.13)",
        "args": [
            "-m", "pip", "install", "--upgrade", "--force-reinstall",
            "torch", "--index-url", "https://download.pytorch.org/whl/cu128",
        ],
    },
    "cu126": {
        "label": "PyTorch + CUDA 12.6 (Legacy RTX 20/30/40 drivers)",
        "args": [
            "-m", "pip", "install", "--upgrade", "--force-reinstall",
            "torch", "--index-url", "https://download.pytorch.org/whl/cu126",
        ],
    },
    "cpu": {
        "label": "PyTorch CPU-only",
        "args": [
            "-m", "pip", "install", "--upgrade", "--force-reinstall",
            "torch", "--index-url", "https://download.pytorch.org/whl/cpu",
        ],
    },
}


def _find_nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    for candidate in (
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ):
        if os.path.exists(candidate):
            return candidate
    return None


def _probe_nvidia_smi() -> list[dict[str, Any]]:
    exe = _find_nvidia_smi()
    if not exe:
        return []
    try:
        res = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode != 0:
            return []
        gpus = []
        for line in res.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    vram_gb = round(float(parts[1]) / 1024.0, 1)
                except ValueError:
                    vram_gb = 0.0
                gpus.append({
                    "name": parts[0],
                    "vram_gb": vram_gb,
                    "driver": parts[2] if len(parts) >= 3 else "",
                })
        return gpus
    except Exception:
        return []


def _system_ram_gb() -> float:
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024 ** 3), 1)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024 ** 3), 1)
    except Exception:
        pass
    return 0.0


def detect_hardware() -> dict[str, Any]:
    """Inspect CPU, RAM, PyTorch CUDA/MPS support, and nvidia-smi GPUs."""
    info: dict[str, Any] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "python_exe": sys.executable,
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": _system_ram_gb(),
        "torch_installed": False,
        "torch_version": "not installed",
        "torch_cuda": None,
        "cuda_available": False,
        "mps_available": False,
        "bf16_supported": False,
        "cuda_gpus": [],
        "nvidia_smi_gpus": _probe_nvidia_smi(),
        "active_device": "cpu",
        "needs_cuda_pytorch": False,
        "summary": "CPU only",
    }

    try:
        import torch
        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if info["cuda_available"]:
            info["bf16_supported"] = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
            gpus = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpus.append({
                    "index": idx,
                    "name": props.name,
                    "vram_gb": round(props.total_memory / (1024 ** 3), 1),
                    "cc": f"{props.major}.{props.minor}",
                })
            info["cuda_gpus"] = gpus
            if gpus:
                g0 = gpus[0]
                info["active_device"] = "cuda"
                info["summary"] = f"CUDA: {g0['name']} ({g0['vram_gb']} GB VRAM)"
        elif info["mps_available"]:
            info["active_device"] = "mps"
            info["summary"] = "Apple MPS GPU"
        else:
            info["active_device"] = "cpu"
            info["summary"] = f"CPU ({info['cpu_count']} cores, {info['ram_gb']} GB RAM)"
            if info["nvidia_smi_gpus"]:
                g0 = info["nvidia_smi_gpus"][0]
                info["needs_cuda_pytorch"] = True
                info["summary"] += f" — Detected {g0['name']} ({g0['vram_gb']} GB), needs CUDA PyTorch"
    except ImportError:
        info["summary"] = f"PyTorch not installed ({info['cpu_count']} cores, {info['ram_gb']} GB RAM)"
        if info["nvidia_smi_gpus"]:
            g0 = info["nvidia_smi_gpus"][0]
            info["needs_cuda_pytorch"] = True
            info["summary"] += f" — Detected {g0['name']} ({g0['vram_gb']} GB), install PyTorch in Settings"

    return info


def infer_profile_key(hw_info: dict[str, Any]) -> str:
    """Pick the closest hardware profile key from detected hardware."""
    if hw_info.get("cuda_available") and hw_info.get("cuda_gpus"):
        gpu = hw_info["cuda_gpus"][0]
        name = gpu["name"].lower()
        vram = gpu["vram_gb"]
        if "5060" in name:
            return "rtx_5060_ti_16gb" if vram >= 12 else "rtx_5060_ti_8gb"
        if vram >= 32:
            return "colab_a100"
        if vram >= 20:
            return "colab_l4"
        if vram >= 12:
            return "rtx_5060_ti_16gb" if hw_info.get("bf16_supported") else "colab_t4"
        return "rtx_5060_ti_8gb"
    if hw_info.get("mps_available"):
        return "rtx_5060_ti_8gb"
    return "cpu"


def recommend_training_config(
    preset_key: str,
    dataset_chars: int = 0,
    profile_key: str = "auto",
    hw_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recommend safe, fast training settings for a model preset, dataset size, and hardware."""
    preset = MODEL_PRESETS.get(preset_key, MODEL_PRESETS["medium"])
    hw = hw_info or detect_hardware()
    resolved_profile = infer_profile_key(hw) if profile_key == "auto" else profile_key
    prof = HARDWARE_PROFILES.get(resolved_profile, HARDWARE_PROFILES["cpu"])
    kind = prof["kind"]
    vram_gb = prof["vram_gb"] or 0.0
    bf16 = prof.get("bf16", False)

    n_layer = preset["n_layer"]
    n_head = preset["n_head"]
    n_embd = preset["n_embd"]
    mlp_hidden = preset["mlp_hidden"]
    block_size = preset["block_size"]
    merges = preset["merges"]

    # Guard against tiny custom/synthetic datasets (estimate ~3.3 chars per token, val=2%)
    if dataset_chars > 0:
        est_val_tokens = int((dataset_chars * 0.02) / 3.5)
        if est_val_tokens < block_size + 16:
            block_size = max(64, min(block_size, max(64, (est_val_tokens // 32) * 32)))
        est_train_tokens = int((dataset_chars * 0.98) / 3.5)
        if est_train_tokens < block_size + 16:
            block_size = max(32, min(block_size, max(32, (est_train_tokens // 32) * 32)))

    # Batch size & gradient accumulation targeting ~16,384 tokens/step on GPU, ~4,096 on CPU
    if kind == "cpu":
        batch_size = 8 if preset_key == "nano" else 4
        grad_accum = 2 if preset_key in ("medium", "large", "xl") else 1
        amp = "off"
        short_frac = 0.5
        compile_flag = False
        device = "cpu"
    elif kind == "tpu":
        batch_size = 32 if preset_key in ("nano", "small", "medium") else 16
        grad_accum = 1 if batch_size >= 32 else 2
        amp = "bf16"
        short_frac = 0.0
        compile_flag = False
        device = "tpu"
    else:
        # CUDA GPU (5060 Ti, T4, L4, A100)
        amp = "bf16" if bf16 else "fp16"
        if vram_gb >= 22:
            batch_size = 32 if preset_key != "xl" else 24
        elif vram_gb >= 12:
            batch_size = 32 if preset_key in ("nano", "small", "medium") else (16 if preset_key == "large" else 8)
        else:  # 8 GB class (e.g., 5060 Ti 8GB)
            batch_size = 32 if preset_key in ("nano", "small") else (16 if preset_key == "medium" else (8 if preset_key == "large" else 4))
        target_eff_bs = 32
        grad_accum = max(1, (target_eff_bs + batch_size - 1) // batch_size)
        short_frac = 0.0
        # torch.compile works great on Colab Linux CUDA, keep opt-in on Windows due to Triton setup
        compile_flag = resolved_profile.startswith("colab_")
        device = "auto"

    # Choose sensible iteration count & learning rate by model size & dataset size
    lr_by_size = {"nano": 1.2e-3, "small": 1.0e-3, "medium": 8e-4, "large": 6e-4, "xl": 4e-4}
    lr = lr_by_size.get(preset_key, 8e-4)
    min_lr = round(lr * 0.1, 7)

    est_tokens = max(50_000, int((dataset_chars or (preset["recommended_mb"] * 1_000_000)) / 3.5))
    tokens_per_step = max(1, batch_size * grad_accum * block_size)
    # Aim for ~8 epochs capped to practical range
    raw_iters = int((est_tokens * 8.0) / tokens_per_step)
    if kind == "cpu":
        iters = max(400, min(2000, ((raw_iters + 99) // 100) * 100))
    else:
        iters = max(800, min(12000, ((raw_iters + 199) // 200) * 200))
        if preset_key in ("medium", "large", "xl") and dataset_chars >= 20_000_000:
            iters = max(iters, 6000)

    warmup = max(50, min(500, iters // 20))
    eval_every = 100 if iters <= 3000 else 200

    params = estimate_num_params(n_layer, n_head, n_embd, mlp_hidden, merges)
    vram_est = estimate_vram_gb(params, batch_size, block_size, n_layer, n_embd, merges, amp)
    time_est = estimate_train_minutes(params, batch_size, grad_accum, block_size, iters, resolved_profile)

    return {
        "preset": preset_key,
        "profile": resolved_profile,
        "device": device,
        "amp": amp,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": n_embd,
        "mlp_hidden": mlp_hidden,
        "block_size": block_size,
        "merges": merges,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "iters": iters,
        "warmup": warmup,
        "lr": lr,
        "min_lr": min_lr,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "dropout": 0.15 if params >= 5_000_000 else 0.1,
        "short_block": min(256, block_size),
        "short_frac": short_frac,
        "eval_every": eval_every,
        "save_every": eval_every,
        "patience": 5,
        "compile": compile_flag,
        "est_params": params,
        "est_vram_gb": vram_est,
        "est_minutes": time_est,
    }


def get_git_status() -> dict[str, Any]:
    """Return current repository branch, commit, and remote info."""
    out = {"available": False, "branch": "unknown", "commit": "unknown", "remote": "", "dirty": False}
    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        return out
    try:
        branch = subprocess.check_output(
            ["git", "-C", REPO_DIR, "rev-parse", "--abbrev-ref", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        commit = subprocess.check_output(
            ["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        remote = subprocess.check_output(
            ["git", "-C", REPO_DIR, "remote", "get-url", "origin"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", REPO_DIR, "status", "--porcelain"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
        out.update({"available": True, "branch": branch, "commit": commit, "remote": remote, "dirty": bool(status)})
    except Exception:
        pass
    return out


def git_pull_latest() -> tuple[bool, str]:
    """Run git pull --ff-only on the repository."""
    if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
        return False, "Not a git repository."
    try:
        res = subprocess.run(
            ["git", "-C", REPO_DIR, "pull", "--ff-only"],
            capture_output=True, text=True, timeout=60,
        )
        output = (res.stdout + "\n" + res.stderr).strip()
        return res.returncode == 0, output or f"git pull exited with code {res.returncode}"
    except Exception as exc:
        return False, str(exc)


def parse_nvidia_driver_major(driver_str: str) -> int:
    m = re.match(r"(\d+)", (driver_str or "").strip())
    return int(m.group(1)) if m else 0
