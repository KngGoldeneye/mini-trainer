"""Google Colab notebook generator (.ipynb), copy-paste guide, dataset bundler, and model importer."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import tempfile
import zipfile
from typing import Any

from .config import EXPORTS_DIR, RUNS_DIR, sanitize_name


def _build_train_flags(train_config: dict[str, Any], out_dir_expr: str, data_dir: str, is_tpu: bool) -> str:
    raw_amp = str(train_config.get("amp", "auto")).lower()
    amp = raw_amp if raw_amp in ("auto", "on", "off") else "auto"
    flags = [
        f"--data_dir {data_dir}",
        f"--out_dir {out_dir_expr}",
        f"--iters {int(train_config.get('iters', 6000))}",
        f"--batch_size {int(train_config.get('batch_size', 32))}",
        f"--block_size {int(train_config.get('block_size', 512))}",
        f"--n_layer {int(train_config.get('n_layer', 8))}",
        f"--n_head {int(train_config.get('n_head', 8))}",
        f"--n_embd {int(train_config.get('n_embd', 384))}",
        f"--mlp_hidden {int(train_config.get('mlp_hidden', 1024))}",
        f"--merges {int(train_config.get('merges', 4096))}",
        f"--lr {train_config.get('lr', 8e-4)}",
        f"--min_lr {train_config.get('min_lr', 8e-5)}",
        f"--warmup {int(train_config.get('warmup', 300))}",
        f"--dropout {train_config.get('dropout', 0.15)}",
        f"--short_frac {train_config.get('short_frac', 0.0)}",
        f"--eval_every {int(train_config.get('eval_every', 100))}",
        f"--patience {int(train_config.get('patience', 5))}",
        f"--amp {amp}",
    ]
    if is_tpu:
        flags.append("--device tpu")
    elif train_config.get("compile", True):
        flags.append("--compile")
    return " ".join(flags)


def build_colab_cells(
    dataset_info: dict[str, Any] | None,
    train_config: dict[str, Any],
    colab_options: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Build structured notebook cells for both .ipynb export and copy-paste view."""
    opts = colab_options or {}
    run_name = sanitize_name(opts.get("run_name") or train_config.get("run_name") or "minigpt_colab", "minigpt_colab")
    accel = (opts.get("accelerator") or "t4").lower()
    is_tpu = accel == "tpu"
    repo_url = (opts.get("repo_url") or "https://github.com/KngGoldeneye/mini-gpt").strip()
    drive_root = (opts.get("drive_root") or "/content/drive/MyDrive/mini_gpt_runs").rstrip("/")
    drive_out = f"{drive_root}/{run_name}"

    ds_name = sanitize_name((dataset_info or {}).get("id") or "custom", "custom")
    pure_pinned = bool((dataset_info or {}).get("pure_pinned_python", dataset_info is None))
    zip_name = f"{ds_name}_dataset.zip"

    runtime_hint = "v5e-1 TPU" if is_tpu else f"{accel.upper()} GPU"
    hw_check = (
        "import torch\n"
        "print('torch:', torch.__version__)\n"
        "print('native tpu:', hasattr(torch, 'tpu') and torch.tpu.is_available())"
        if is_tpu
        else "!nvidia-smi --query-gpu=name,memory.total --format=csv"
    )

    cell1 = (
        "from google.colab import drive\n"
        "import os\n"
        "drive.mount('/content/drive')\n"
        f"{hw_check}"
    )

    cell2 = (
        "import os\n"
        "DRIVE_REPO = '/content/drive/MyDrive/mini-gpt'\n"
        "if not os.path.exists(DRIVE_REPO):\n"
        f"    !git clone {shlex.quote(repo_url)} {{DRIVE_REPO}}\n"
        "%cd /content/drive/MyDrive/mini-gpt\n"
        "!git pull --ff-only || true\n"
        "!pip install -q -r requirements.txt"
    )

    if pure_pinned:
        cell3 = (
            "import os\n"
            "os.environ['MINI_GPT_DATA_DIR'] = '/content/mini_gpt_data'\n"
            "!python prepare_data.py --download --sources /content/mini_gpt_sources"
        )
        cell3_title = "3. Build Pinned Python Dataset on Fast Local Disk"
        cell3_note = "Builds the exact reproducible miniGPT corpus into Colab's fast `/content/mini_gpt_data` disk."
    else:
        cell3 = (
            "import os, zipfile\n"
            "from google.colab import files\n\n"
            "DATA_DIR = '/content/mini_gpt_data'\n"
            "os.makedirs(DATA_DIR, exist_ok=True)\n"
            f"DRIVE_ZIP = '/content/drive/MyDrive/mini_gpt_datasets/{zip_name}'\n"
            f"LOCAL_ZIP = '/content/{zip_name}'\n\n"
            "zip_path = DRIVE_ZIP if os.path.exists(DRIVE_ZIP) else LOCAL_ZIP\n"
            "if not os.path.exists(zip_path):\n"
            f"    print('Please upload {zip_name} (exported by miniGPT Studio)...')\n"
            "    uploaded = files.upload()\n"
            "    zip_path = next(iter(uploaded.keys()))\n\n"
            "with zipfile.ZipFile(zip_path, 'r') as z:\n"
            "    z.extractall(DATA_DIR)\n"
            "print('Dataset ready:', os.listdir(DATA_DIR))"
        )
        cell3_title = "3. Load Your Custom Dataset (.zip)"
        cell3_note = (
            f"Looks for `{zip_name}` in Drive (`/MyDrive/mini_gpt_datasets/`) or prompts you to upload it directly."
        )

    flags_str = _build_train_flags(train_config, "{OUT_DIR}", "/content/mini_gpt_data", is_tpu)
    grad_accum = max(1, int(train_config.get("grad_accum", 1)))
    tpu_env = "os.environ['PJRT_DEVICE'] = 'TPU'\n" if is_tpu else ""
    if grad_accum > 1:
        accum_line = f"accum_flag = '--grad_accum {grad_accum}' if '--grad_accum' in open('train.py').read() else ''\n"
        cmd_line = f"cmd = f'python train.py {flags_str} {{accum_flag}} {{resume_flag}}'\n"
    else:
        accum_line = ""
        cmd_line = f"cmd = f'python train.py {flags_str} {{resume_flag}}'\n"
    cell4 = (
        "import os\n"
        f"{tpu_env}"
        f"OUT_DIR = {drive_out!r}\n"
        "os.makedirs(OUT_DIR, exist_ok=True)\n"
        "resume_flag = '--resume' if os.path.exists(os.path.join(OUT_DIR, 'last.pt')) else ''\n"
        f"{accum_line}"
        f"{cmd_line}"
        "print('Running:', cmd)\n"
        "!{cmd}"
    )

    cell5 = (
        "import csv, os\n"
        "import matplotlib.pyplot as plt\n\n"
        f"csv_path = os.path.join({drive_out!r}, 'losses.csv')\n"
        "if os.path.exists(csv_path):\n"
        "    steps, tr, va = [], [], []\n"
        "    with open(csv_path) as f:\n"
        "        for r in csv.DictReader(f):\n"
        "            steps.append(int(r['step']))\n"
        "            tr.append(float(r['train_loss']))\n"
        "            va.append(float(r['val_loss']))\n"
        "    plt.figure(figsize=(8, 4))\n"
        "    plt.plot(steps, tr, label='Train Loss')\n"
        "    plt.plot(steps, va, label='Val Loss')\n"
        "    plt.xlabel('Step'); plt.ylabel('Loss'); plt.title('miniGPT Training Curve')\n"
        "    plt.grid(alpha=0.3); plt.legend(); plt.show()\n"
        "else:\n"
        "    print('No losses.csv found yet.')"
    )

    export_line = (
        "\n!python export_web.py --out_dir {OUT_DIR} --data_dir /content/mini_gpt_data"
        if opts.get("export_web", True)
        else ""
    )
    cell6 = (
        "import os, zipfile\n"
        "from google.colab import files\n\n"
        f"OUT_DIR = {drive_out!r}\n"
        "!python generate.py --out_dir {OUT_DIR} \"def binary_search(arr, target):\" -n 120\n"
        f"{export_line}\n"
        f"bundle = '/content/{run_name}_trained.zip'\n"
        "with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as z:\n"
        "    for fn in ('model.pt', 'tokenizer.json', 'losses.csv', 'final.pt'):\n"
        "        fp = os.path.join(OUT_DIR, fn)\n"
        "        if os.path.exists(fp):\n"
        "            z.write(fp, arcname=fn)\n"
        "print('Created import bundle:', bundle)\n"
        "files.download(bundle)"
    )

    return [
        {
            "title": "1. Mount Google Drive & Check Hardware",
            "note": f"Before running: in Colab menu choose **Runtime > Change runtime type > {runtime_hint}**.",
            "code": cell1,
        },
        {
            "title": "2. Clone / Pull Latest miniGPT Repo",
            "note": "Keeps your Colab copy synced with the latest miniGPT code in Google Drive.",
            "code": cell2,
        },
        {
            "title": cell3_title,
            "note": cell3_note,
            "code": cell3,
        },
        {
            "title": "4. Train miniGPT (Auto-Resumes on Disconnect)",
            "note": "Saves checkpoints to Google Drive automatically. Re-run this cell if Colab disconnects.",
            "code": cell4,
        },
        {
            "title": "5. Plot Training Curves",
            "note": "Visualizes train and validation loss directly inside Colab.",
            "code": cell5,
        },
        {
            "title": "6. Test, Export & Download Model Bundle for miniGPT Studio",
            "note": "Downloads a `.zip` you can import back into miniGPT Studio in 1 click.",
            "code": cell6,
        },
    ]


def format_copy_paste_guide(cells: list[dict[str, str]]) -> str:
    """Render cells into clean copy-pasteable markdown/python text."""
    lines = ["# miniGPT Google Colab Copy-Paste Guide", ""]
    for c in cells:
        lines.append(f"## {c['title']}")
        lines.append(c["note"])
        lines.append("")
        lines.append("```python")
        lines.append(c["code"])
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def _cells_to_notebook(cells: list[dict[str, str]], is_tpu: bool = False) -> dict[str, Any]:
    nb_cells = []
    for c in cells:
        nb_cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"### {c['title']}\n\n{c['note']}\n"],
        })
        nb_cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in c["code"].splitlines()],
        })

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "colab": {
                "provenance": [],
                "accelerator": "TPU" if is_tpu else "GPU",
            },
        },
        "cells": nb_cells,
    }


def export_colab_bundle(
    dataset_info: dict[str, Any] | None,
    train_config: dict[str, Any],
    colab_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write .ipynb notebook and optional custom dataset .zip into exports/colab/."""
    opts = colab_options or {}
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    run_name = sanitize_name(opts.get("run_name") or train_config.get("run_name") or "minigpt_colab", "minigpt_colab")
    is_tpu = (opts.get("accelerator") or "t4").lower() == "tpu"

    cells = build_colab_cells(dataset_info, train_config, opts)
    nb_path = os.path.join(EXPORTS_DIR, f"{run_name}_colab.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(_cells_to_notebook(cells, is_tpu=is_tpu), f, indent=2)

    zip_path = None
    if dataset_info and not dataset_info.get("pure_pinned_python") and opts.get("bundle_dataset_zip", True):
        ds_dir = dataset_info.get("path", "")
        tr = os.path.join(ds_dir, "train.txt")
        va = os.path.join(ds_dir, "val.txt")
        if os.path.isfile(tr) and os.path.isfile(va):
            ds_name = sanitize_name(dataset_info.get("id") or "custom", "custom")
            zip_path = os.path.join(EXPORTS_DIR, f"{ds_name}_dataset.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
                z.write(tr, arcname="train.txt")
                z.write(va, arcname="val.txt")
                mf = os.path.join(ds_dir, "manifest.json")
                if os.path.isfile(mf):
                    z.write(mf, arcname="manifest.json")

    return {
        "notebook_path": nb_path,
        "dataset_zip_path": zip_path,
        "cells": cells,
        "copy_paste_text": format_copy_paste_guide(cells),
    }


def import_trained_model(source_path: str, run_name: str = "") -> str:
    """Import a trained miniGPT model (.zip bundle or folder) into runs/<run_name>/."""
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Source path not found: {source_path}")

    wanted = ("model.pt", "tokenizer.json", "losses.csv", "last.pt", "final.pt", "run_config.json")
    base_name = os.path.splitext(os.path.basename(source_path.rstrip("/\\")))[0]
    safe_run = sanitize_name(run_name or base_name.replace("_trained", ""), "imported_model")
    dst_dir = os.path.join(RUNS_DIR, safe_run)
    os.makedirs(dst_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        src_root = source_path
        if os.path.isfile(source_path) and source_path.lower().endswith(".zip"):
            with zipfile.ZipFile(source_path, "r") as z:
                for member in z.infolist():
                    norm = os.path.normpath(member.filename)
                    if norm.startswith("..") or os.path.isabs(norm):
                        continue
                    z.extract(member, tmp)
            src_root = tmp

        found: dict[str, str] = {}
        for root, _dirs, files in os.walk(src_root):
            for fn in files:
                if fn in wanted and fn not in found:
                    found[fn] = os.path.join(root, fn)

        if "model.pt" not in found or "tokenizer.json" not in found:
            raise ValueError("Import requires at least 'model.pt' and 'tokenizer.json'.")

        for fn, fp in found.items():
            shutil.copy2(fp, os.path.join(dst_dir, fn))

    # Populate run_config.json from checkpoint if absent
    cfg_path = os.path.join(dst_dir, "run_config.json")
    if not os.path.exists(cfg_path):
        import torch
        ck = torch.load(os.path.join(dst_dir, "model.pt"), map_location="cpu")
        meta = {
            "run_name": safe_run,
            "source": "colab_import",
            "step": ck.get("step", 0),
            "val_loss": ck.get("val_loss", 0.0),
            **(ck.get("config") or {}),
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return dst_dir
