"""Comprehensive verification tests for miniGPT Studio backend, train.py upgrades, and headless PySide6 UI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import torch
from model import GPT, GPTConfig
from studio_app import colab, config, datasets, hardware, inference


class StudioBackendTests(unittest.TestCase):
    def test_preset_param_counts_match_gpt(self) -> None:
        for key, p in config.MODEL_PRESETS.items():
            est = config.estimate_num_params(
                p["n_layer"], p["n_head"], p["n_embd"], p["mlp_hidden"], p["merges"]
            )
            vocab = config.BASE_VOCAB_SIZE + p["merges"]
            m = GPT(
                GPTConfig(
                    vocab_size=vocab,
                    block_size=p["block_size"],
                    n_layer=p["n_layer"],
                    n_head=p["n_head"],
                    n_embd=p["n_embd"],
                    mlp_hidden=p["mlp_hidden"],
                )
            )
            self.assertEqual(est, m.num_params(), f"Parameter mismatch for preset {key}")

    def test_hardware_recommendations(self) -> None:
        for prof in ("rtx_5060_ti_16gb", "rtx_5060_ti_8gb", "colab_t4", "colab_tpu", "cpu"):
            rec = hardware.recommend_training_config("large", dataset_chars=36_000_000, profile_key=prof)
            self.assertGreaterEqual(rec["batch_size"], 1)
            self.assertGreaterEqual(rec["grad_accum"], 1)
            self.assertGreater(rec["iters"], 0)
            if prof.startswith("rtx_5060_ti"):
                self.assertEqual(rec["amp"], "bf16")
            elif prof == "colab_t4":
                self.assertEqual(rec["amp"], "fp16")
            elif prof == "colab_tpu":
                self.assertEqual(rec["amp"], "bf16")
                self.assertEqual(rec["device"], "tpu")
            elif prof == "cpu":
                self.assertEqual(rec["amp"], "off")

        # Tiny dataset clamps block_size safely
        tiny_rec = hardware.recommend_training_config("medium", dataset_chars=12_000, profile_key="cpu")
        self.assertLessEqual(tiny_rec["block_size"], 128)

    def test_ascii_normalization_and_dataset_builder(self) -> None:
        raw = "\u201cHello,\u201d she said \u2014 it\u2019s 2\u00d73\u2026"
        clean = datasets.to_clean_ascii(raw)
        self.assertEqual(clean, '"Hello," she said -- it\'s 2x3...')

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "raw_sources")
            os.makedirs(src_dir, exist_ok=True)
            txt_file = os.path.join(src_dir, "notes.txt")
            with open(txt_file, "w", encoding="utf-8") as f:
                f.write(("Python transformers use attention and RMSNorm.\n\n" * 12).strip())

            chat_file = os.path.join(src_dir, "chats.jsonl")
            with open(chat_file, "w", encoding="utf-8") as f:
                for i in range(6):
                    f.write(json.dumps({"instruction": f"What is {i}+{i}?", "output": f"It equals {i + i}."}) + "\n")

            orig_ds_dir = datasets.DATASETS_DIR
            datasets.DATASETS_DIR = os.path.join(tmp, "datasets")
            try:
                recipe = {
                    "name": "unit_test_ds",
                    "target_mb": 0.05,
                    "mode": "pinned",
                    "sources": {
                        "local_files": {
                            "enabled": True,
                            "weight": 1.0,
                            "options": {"paths": [src_dir], "clean_markup": True},
                        },
                        "chat_qa": {
                            "enabled": True,
                            "weight": 1.0,
                            "options": {"preset": "local_only", "local_files": [chat_file]},
                        },
                    },
                }
                res = datasets.build_dataset("unit_test_ds", recipe)
                self.assertTrue(os.path.isfile(os.path.join(res["path"], "train.txt")))
                self.assertTrue(os.path.isfile(os.path.join(res["path"], "val.txt")))
                self.assertTrue(os.path.isfile(os.path.join(res["path"], "manifest.json")))
                self.assertTrue(os.path.isfile(os.path.join(res["path"], "recipe.json")))

                listed = [d for d in datasets.list_datasets() if d["id"] == "unit_test_ds"]
                self.assertEqual(len(listed), 1)
                self.assertFalse(listed[0]["pure_pinned_python"])
                self.assertTrue(datasets.delete_dataset("unit_test_ds"))
            finally:
                datasets.DATASETS_DIR = orig_ds_dir

    def test_colab_notebook_zip_and_import_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = os.path.join(tmp, "my_ds")
            os.makedirs(ds_dir, exist_ok=True)
            with open(os.path.join(ds_dir, "train.txt"), "w", encoding="utf-8") as f:
                f.write("User: Hi\nAssistant: Hello!\n\n\n" * 20)
            with open(os.path.join(ds_dir, "val.txt"), "w", encoding="utf-8") as f:
                f.write("User: Bye\nAssistant: Goodbye!\n\n\n" * 5)

            ds_info = {"id": "my_ds", "path": ds_dir, "pure_pinned_python": False}
            train_cfg = hardware.recommend_training_config("small", dataset_chars=20000, profile_key="colab_t4")
            train_cfg["run_name"] = "colab_test_run"

            orig_exp = colab.EXPORTS_DIR
            orig_runs = colab.RUNS_DIR
            colab.EXPORTS_DIR = os.path.join(tmp, "exports")
            colab.RUNS_DIR = os.path.join(tmp, "runs")
            try:
                bundle = colab.export_colab_bundle(
                    ds_info, train_cfg, {"run_name": "colab_test_run", "accelerator": "t4", "bundle_dataset_zip": True}
                )
                self.assertTrue(os.path.isfile(bundle["notebook_path"]))
                self.assertIsNotNone(bundle["dataset_zip_path"])
                self.assertTrue(os.path.isfile(bundle["dataset_zip_path"]))
                self.assertIn("```python", bundle["copy_paste_text"])

                # Verify upstream Colab compatibility: no bf16/fp16, and no --grad_accum when == 1
                cell4_code = bundle["cells"][3]["code"]
                self.assertIn("--amp auto", cell4_code)
                self.assertNotIn("--amp fp16", cell4_code)
                self.assertNotIn("--amp bf16", cell4_code)
                self.assertNotIn("--grad_accum", cell4_code)

                # Verify grad_accum > 1 is guarded against upstream train.py
                accum_cfg = dict(train_cfg, grad_accum=2, amp="bf16")
                accum_cells = colab.build_colab_cells(ds_info, accum_cfg, {"run_name": "colab_test_run", "accelerator": "l4"})
                accum_code = accum_cells[3]["code"]
                self.assertIn("--amp auto", accum_code)
                self.assertIn("'--grad_accum' in open('train.py').read()", accum_code)

                with open(bundle["notebook_path"], encoding="utf-8") as f:
                    nb = json.load(f)
                self.assertEqual(nb["nbformat"], 4)
                self.assertGreaterEqual(len(nb["cells"]), 10)

                # Create a fake trained bundle zip from real checkpoints/ and import it
                fake_zip = os.path.join(tmp, "colab_trained.zip")
                ckpt_dir = os.path.join(REPO_DIR, "checkpoints")
                with zipfile.ZipFile(fake_zip, "w") as z:
                    z.write(os.path.join(ckpt_dir, "model.pt"), arcname="model.pt")
                    z.write(os.path.join(ckpt_dir, "tokenizer.json"), arcname="tokenizer.json")
                    z.write(os.path.join(ckpt_dir, "losses.csv"), arcname="losses.csv")

                imported_dir = colab.import_trained_model(fake_zip, "imported_v2")
                self.assertTrue(os.path.isfile(os.path.join(imported_dir, "model.pt")))
                self.assertTrue(os.path.isfile(os.path.join(imported_dir, "tokenizer.json")))
                self.assertTrue(os.path.isfile(os.path.join(imported_dir, "run_config.json")))
            finally:
                colab.EXPORTS_DIR = orig_exp
                colab.RUNS_DIR = orig_runs

    def test_train_grad_accum_stop_and_resume_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(data_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)

            sample = ("def add(a, b):\n    return a + b\n\n\n" * 60)
            with open(os.path.join(data_dir, "train.txt"), "w", encoding="utf-8") as f:
                f.write(sample)
            with open(os.path.join(data_dir, "val.txt"), "w", encoding="utf-8") as f:
                f.write("def sub(a, b):\n    return a - b\n\n\n" * 20)

            # Pre-create .stop so step 0 finishes, saves last.pt & final.pt, and pauses cleanly
            with open(os.path.join(out_dir, ".stop"), "w", encoding="utf-8") as f:
                f.write("stop\n")

            base_cmd = [
                sys.executable, os.path.join(REPO_DIR, "train.py"),
                "--data_dir", data_dir, "--out_dir", out_dir,
                "--device", "cpu", "--amp", "off",
                "--iters", "4", "--batch_size", "2", "--grad_accum", "2",
                "--block_size", "32", "--short_block", "32", "--short_frac", "0",
                "--n_layer", "2", "--n_head", "2", "--n_embd", "32", "--mlp_hidden", "64",
                "--merges", "40", "--eval_every", "2", "--save_every", "2", "--warmup", "1",
            ]
            r1 = subprocess.run(base_cmd, cwd=REPO_DIR, capture_output=True, text=True, timeout=60)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            self.assertIn("paused at step 0", r1.stdout)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "last.pt")))
            self.assertFalse(os.path.exists(os.path.join(out_dir, ".stop")))

            # Resume from last.pt to completion
            r2 = subprocess.run(base_cmd + ["--resume"], cwd=REPO_DIR, capture_output=True, text=True, timeout=60)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertIn("resuming at step 1", r2.stdout)
            self.assertIn("finished at step 4", r2.stdout)

    def test_inference_checkpoint_and_web_int8(self) -> None:
        models = inference.discover_models()
        ids = {m["id"] for m in models}
        self.assertIn("checkpoints:checkpoints (Built-in)", ids)
        self.assertIn("web_int8", ids)

        for target_id in ("checkpoints:checkpoints (Built-in)", "web_int8"):
            entry = next(m for m in models if m["id"] == target_id)
            model, tok, _ck, dev = inference.load_model_entry(entry, device_pref="cpu")
            tokens_seen = []
            worker = inference.GenerationWorker(
                model, tok, dev, "def add(a, b):", mode="completion", max_tokens=6, temperature=0.7, seed=42
            )
            worker.token_generated.connect(lambda d: tokens_seen.append(d))
            worker.run()
            self.assertGreaterEqual(len(tokens_seen), 1)
            self.assertTrue(tokens_seen[0]["candidates"])
            self.assertAlmostEqual(sum(c["final_prob"] for c in tokens_seen[0]["candidates"]), 1.0, delta=0.5)

    def test_headless_pyside6_gui_smoke(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from studio_app.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        win.show()
        try:
            for idx in range(4):
                win.switch_tab(idx)
                app.processEvents()

            # Tab 1: Dataset Studio simplified UI checks
            win.switch_tab(0)
            app.processEvents()
            ds_tab = win.dataset_tab
            self.assertFalse(ds_tab.details_container.isVisible())
            self.assertFalse(ds_tab.more_options_section.content.isVisible())
            self.assertEqual(ds_tab.name_edit.text(), "python_6mb")

            ds_tab.source_cards["local_files"].setChecked(True, emit_signal=True)
            app.processEvents()
            self.assertTrue(ds_tab.details_container.isVisible())
            self.assertTrue(ds_tab._detail_boxes["local_files"].isVisible())
            self.assertIn("files", ds_tab.name_edit.text())

            ds_tab.size_pills[36.0].click()
            app.processEvents()
            self.assertEqual(ds_tab.size_spin.value(), 36.0)
            self.assertIn("36mb", ds_tab.name_edit.text())

            # Manual edit stops auto-renaming
            ds_tab._on_name_edited("my_custom_name")
            ds_tab.name_edit.setText("my_custom_name")
            ds_tab.source_cards["local_files"].setChecked(False, emit_signal=True)
            app.processEvents()
            self.assertFalse(ds_tab.details_container.isVisible())
            self.assertEqual(ds_tab.name_edit.text(), "my_custom_name")

            # Tab 2: Train & Colab simplified UI checks
            win.switch_tab(1)
            app.processEvents()
            tr_tab = win.train_tab
            self.assertFalse(tr_tab.adv_section.content.isVisible())
            tr_tab.select_preset("nano")
            tr_tab.select_preset("xl")
            tr_tab.set_target_mode("colab")
            app.processEvents()
            self.assertFalse(tr_tab.colab_cells_section.content.isVisible())
            self.assertGreaterEqual(tr_tab.cells_tabs.count(), 5)
            tr_tab.colab_cells_section.set_expanded(True)
            app.processEvents()
            self.assertTrue(tr_tab.colab_cells_section.content.isVisible())
            tr_tab.set_target_mode("local")

            # Tab 3: Test Mode simplified UI checks
            win.switch_tab(2)
            app.processEvents()
            tst_tab = win.test_tab
            self.assertFalse(tst_tab.right_panel.isVisible())
            tst_tab.inspector_toggle_btn.setChecked(True)
            app.processEvents()
            self.assertTrue(tst_tab.right_panel.isVisible())
            tst_tab.set_test_mode("chat")
            tst_tab.set_test_mode("completion")
            self.assertGreaterEqual(tst_tab.model_combo.count(), 2)

            # Tab 4: Settings tabbed providers check
            win.switch_tab(3)
            app.processEvents()
            self.assertEqual(win.settings_tab.provider_tabs.count(), 3)

            win._on_theme_changed("windows")
            win._on_theme_changed("light")
            win._on_theme_changed("dark")
        finally:
            win.test_tab.shutdown()
            win.close()


if __name__ == "__main__":
    unittest.main()
