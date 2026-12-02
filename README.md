# mini-trainer (miniGPT Studio)

A native desktop application (PySide6 / Qt) and CLI toolkit for building datasets, training small GPT language models from scratch in PyTorch, exporting them to Google Colab or the browser, and testing generation with live next-token probability inspection.

Built on top of the [`mini-gpt`](https://github.com/KngGoldeneye/mini-gpt) from-scratch transformer (RoPE, RMSNorm, SwiGLU, tied embeddings, 512-token context) and hand-written BPE tokenizer.

---

## Features

### 1. Dataset Studio
- **Multi-source dataset builder**: Combine pinned Python code & documentation sources, local files/directories, Chat/Q&A `.jsonl` files, or AI-generated synthetic data.
- **Synthetic data providers**: Optional integration with local **Ollama**, **Google Gemini**, or **OpenAI-compatible** APIs.
- **Configurable size presets** and automatic clean-ASCII normalization, deduplication, and `train.txt` / `val.txt` splitting with `manifest.json` and `recipe.json` tracking.

### 2. Train / Colab
- **Hardware-aware presets**: `Nano`, `Small`, `Medium`, `Large`, and `XL` model presets with automatic batch size, gradient accumulation, context length, and mixed-precision (`bf16` / `fp16` / `off`) recommendations based on detected GPU/CPU hardware.
- **Local training**: Live training & validation loss / perplexity chart, log output, clean pause & `--resume` support, and automatic checkpointing (`model.pt`, `last.pt`, `final.pt`, `tokenizer.json`, `losses.csv`).
- **Google Colab workflow**: Export a ready-to-run `.ipynb` notebook and dataset `.zip` bundle (or copy-paste cells) for free Colab T4 / L4 / A100 training, and import trained `.zip` bundles back into `runs/`.

### 3. Test Mode
- **Completion & Chat modes**: Test any trained run in `runs/`, the built-in `checkpoints/`, or the quantized `web/` int8 model.
- **Token probability inspector**: Click any generated token to inspect top candidate tokens and probabilities after temperature, top-k, top-p, and repetition-penalty sampling.
- **Web export & preview**: Launch a local HTTP server to preview the zero-backend JavaScript int8 demo (`index.html` + `web/`).

### 4. Settings & Native Windows UI
- **Windows Native (Vista / 7) theme** by default using Qt's `windowsvista` style, with **Dark** and **Light** Fusion themes also selectable in **Settings**.
- **Hardware & environment tools**: Detect GPU/CUDA availability, install CUDA-enabled PyTorch from the UI, pull latest repository updates, and configure AI data providers.

---

## Quick Start

### Windows (One-Click)
Double-click [`launch_studio.bat`](launch_studio.bat). It will locate Python (or `.venv`), install `PySide6` if needed, and launch **miniGPT Studio**.

### Manual Launch (Windows / macOS / Linux)
```bash
git clone https://github.com/KngGoldeneye/mini-trainer.git
cd mini-trainer
pip install -r requirements.txt -r requirements-gui.txt
python studio.py
```

---

## CLI Usage (Headless / Scripting)

You can also run the underlying pipeline directly from the command line:

```bash
# 1. Prepare default ~36 MB Python code + docs dataset
python prepare_data.py --download

# 2. Train a model (auto-detects CUDA / MPS / CPU)
python train.py

# Resume an interrupted run
python train.py --resume

# 3. Generate text from the CLI
python generate.py "def bubble_sort(arr):"
python generate.py -i

# 4. Export int8 weights for the browser demo (web/model.bin)
python export_web.py
```

### Shared Paths & Environment Variables

| Purpose | CLI Flag | Environment Variable | Default |
|---|---|---|---|
| Training data | `--data_dir` | `MINI_GPT_DATA_DIR` | `data/` |
| Checkpoints & logs | `--out_dir` | `MINI_GPT_OUT_DIR` | `checkpoints/` |
| Compute device | `--device` | `MINI_GPT_DEVICE` | auto (`cuda`, `mps`, `cpu`) |

---

## Project Structure

| Path | Description |
|---|---|
| `studio.py` | Desktop GUI entry point |
| `launch_studio.bat` | Windows launcher script |
| `studio_app/` | PySide6 UI tabs (`ui_dataset.py`, `ui_train.py`, `ui_test.py`, `ui_settings.py`), themes (`theme.py`), hardware detection, dataset builder, trainer controller, Colab exporter, and inference worker |
| `model.py` | GPT architecture (RoPE, RMSNorm, SwiGLU, tied embeddings) |
| `bpe.py` | Byte-pair-encoding subword tokenizer from scratch |
| `prepare_data.py` | Deterministic dataset builder from 42 pinned permissively licensed sources |
| `train.py` | Training loop with AdamW, warmup + cosine LR, gradient accumulation, AMP, and resume support |
| `generate.py` | CLI text generation with temperature, top-k, top-p, and repetition penalty |
| `export_web.py` | Int8 quantization exporter for `web/model.bin` |
| `index.html`, `web/` | Browser-based JavaScript inference & attention/probability visualizer |
| `tests/` | Studio backend & headless GUI smoke tests (`test_studio.py`) and JS/PyTorch parity tests (`make_ref.py`, `parity.mjs`) |

---

## Running Tests

Run the studio backend, training smoke test, and headless PySide6 GUI suite:

```bash
python -m unittest tests/test_studio.py
```

Verify JavaScript vs. PyTorch logit parity for the web export:

```bash
python tests/make_ref.py tests/ref.json --web web
node tests/parity.mjs tests/ref.json
```
