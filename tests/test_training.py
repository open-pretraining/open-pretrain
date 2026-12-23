import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src import train
from src.model import ModelConfig, OpenLLM
from src.schedule import lr_multiplier

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


class PresetTests(unittest.TestCase):
    def test_preset_sizes_and_budgets(self):
        cases = [
            ("nano_124m", 123_883_776, 2_516_582_400, "uint16"),
            ("small_500m", 500_272_800, 25_165_824_000, "uint16"),
            ("medium_1b", 1_099_243_936, 20_027_801_600, "uint32"),
        ]
        for key, params, tokens, dtype in cases:
            with self.subTest(key=key):
                cfg = json.loads((ROOT / "configs" / f"{key}.json").read_text())
                with torch.device("meta"):
                    model = OpenLLM(ModelConfig(**cfg["model"]))
                self.assertEqual(sum(p.numel() for p in model.parameters()), params)
                self.assertEqual(train.token_dtype(model.cfg.vocab_size), dtype)
                t = cfg["training"]
                self.assertEqual(t["batch_size"] * t["grad_accum"] * t["seq_len"] * t["steps"], tokens)
                self.assertIn(f"{params:,}", cfg["notes"])
                self.assertIn(f"{tokens:,}", cfg["notes"])

    def test_decay_reaches_floor_on_last_step(self):
        for schedule in ("cosine", "wsd"):
            values = [lr_multiplier(i, 10, schedule, warmup_steps=2) for i in range(10)]
            self.assertEqual(values[:2], [0.5, 1.0])
            self.assertEqual(values[-1], 0.05)
            self.assertGreater(values[-2], values[-1])

    def test_tying_does_not_remove_output_compute(self):
        with torch.device("meta"):
            tied = OpenLLM(ModelConfig(tie_embeddings=True))
            untied = OpenLLM(ModelConfig(tie_embeddings=False))
        self.assertEqual(tied.flops_per_token(128), untied.flops_per_token(128))

    def test_shard_boundary_and_range(self):
        self.assertEqual(train.token_dtype(65536), "uint16")
        self.assertEqual(train.token_dtype(65537), "uint32")
        with self.assertRaises(ValueError):
            train.token_dtype(128256, "uint16")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard.bin"
            for dtype, vocab, high in [("uint16", 65536, 65535), ("uint32", 128256, 128255)]:
                np.array([1, high, 3], dtype=dtype).tofile(path)
                x, y = train.TokenShardLoader(path, vocab, 1, 2).next_batch(CPU)
                self.assertEqual(x.tolist(), [[1, high]])
                self.assertEqual(y.tolist(), [[high, 3]])
            with self.assertRaisesRegex(ValueError, "Token ID"):
                train.TokenShardLoader(path, 100, 1, 2, "uint32").next_batch(CPU)


class ResumeTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_run(self):
        for optimizer, schedule in [("muon", "wsd"), ("adamw", "cosine")]:
            with self.subTest(optimizer=optimizer), tempfile.TemporaryDirectory() as tmp:
                self.compare_runs(Path(tmp), optimizer, schedule)

    def compare_runs(self, root, optimizer, schedule):
        cfg = root / "config.json"
        cfg.write_text(
            json.dumps(
                {
                    "model": {
                        "vocab_size": 64,
                        "n_layer": 1,
                        "n_head": 2,
                        "n_kv_head": 1,
                        "d_model": 16,
                        "d_ff": 32,
                        "max_seq_len": 8,
                        "mtp_depth": 1,
                    },
                    "training": {
                        "steps": 4,
                        "warmup_steps": 1,
                        "batch_size": 2,
                        "grad_accum": 2,
                        "seq_len": 8,
                    },
                }
            )
        )
        data, val = root / "train.bin", root / "val.bin"
        np.arange(64, dtype=np.uint32).tofile(data)
        np.arange(63, -1, -1, dtype=np.uint32).tofile(val)
        args = [
            "--config",
            str(cfg),
            "--data",
            str(data),
            "--data-dtype",
            "uint32",
            "--optimizer",
            optimizer,
            "--schedule",
            schedule,
            "--save-every",
            "2",
        ]
        full, resumed = root / "full", root / "resumed"

        def run(options):
            output = io.StringIO()
            with (
                patch.object(train, "detect_device_and_peak_tflops", return_value=(CPU, 1, "CPU")),
                contextlib.redirect_stdout(output),
            ):
                train.main(args + options)
            return output.getvalue()

        run(["--save-dir", str(full)])
        validation = ["--val-data", str(val), "--eval-every", "1", "--eval-batches", "2"]
        save = train.save_checkpoint

        def interrupt(*args):
            save(*args)
            raise InterruptedError

        with patch.object(train, "save_checkpoint", interrupt), self.assertRaises(InterruptedError):
            run(["--save-dir", str(resumed)] + validation)
        path = resumed / "checkpoint.pt"
        self.assertEqual(torch.load(path, weights_only=True)["step"], 2)
        output = run(["--resume", str(path)] + validation)
        self.assertEqual(output.count("val_ce"), 2)
        actual = torch.load(path, weights_only=True)
        expected = torch.load(full / "checkpoint.pt", weights_only=True)
        self.assertEqual(actual["step"], 4)
        self.assertEqual(actual["rng"], expected["rng"])
        for name, weight in expected["model"].items():
            torch.testing.assert_close(actual["model"][name], weight, rtol=0, atol=0)

    def test_resume_dataset_switch_requires_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            cfg.write_text(
                json.dumps(
                    {
                        "model": {
                            "vocab_size": 64,
                            "n_layer": 1,
                            "n_head": 2,
                            "n_kv_head": 1,
                            "d_model": 16,
                            "d_ff": 32,
                            "max_seq_len": 8,
                            "mtp_depth": 0,
                        },
                        "training": {
                            "steps": 4,
                            "warmup_steps": 1,
                            "batch_size": 2,
                            "grad_accum": 1,
                            "seq_len": 8,
                        },
                    }
                )
            )
            stage1, stage2 = root / "stage1.bin", root / "stage2.bin"
            np.arange(64, dtype=np.uint16).tofile(stage1)
            np.arange(63, -1, -1, dtype=np.uint16).tofile(stage2)
            save_dir = root / "ckpt"

            def run(options):
                output = io.StringIO()
                with (
                    patch.object(train, "detect_device_and_peak_tflops", return_value=(CPU, 1, "CPU")),
                    contextlib.redirect_stdout(output),
                    contextlib.redirect_stderr(output),
                ):
                    train.main(options)
                return output.getvalue()

            run(
                [
                    "--config",
                    str(cfg),
                    "--data",
                    str(stage1),
                    "--optimizer",
                    "muon",
                    "--schedule",
                    "wsd",
                    "--steps",
                    "4",
                    "--stop-at",
                    "2",
                    "--save-dir",
                    str(save_dir),
                ]
            )
            ckpt_path = save_dir / "checkpoint.pt"
            self.assertEqual(torch.load(ckpt_path, weights_only=True)["step"], 2)

            stage2_base = [
                "--config",
                str(cfg),
                "--data",
                str(stage2),
                "--optimizer",
                "muon",
                "--schedule",
                "wsd",
                "--steps",
                "4",
                "--resume",
                str(ckpt_path),
            ]
            with self.assertRaises(SystemExit):
                run(stage2_base)

            out = run(stage2_base + ["--allow-data-change"])
            self.assertIn("--allow-data-change", out)
            final = torch.load(ckpt_path, weights_only=True)
            self.assertEqual(final["step"], 4)
            self.assertEqual(final["settings"]["data"], str(stage2.resolve()))


class DragonEstimatorTests(unittest.TestCase):
    def test_dragon_vram_estimator_distinguishes_fp32_and_bf16(self):
        from scripts import dragon_train

        cfg = dragon_train.DragonConfig(**dragon_train.PRESETS["dragon-8gb"]["model"])
        with torch.device("meta"):
            model = dragon_train.Dragon(cfg)
        fp32 = dragon_train.estimate_vram_gb(model, 4, 1024, "muon", precision="fp32")
        bf16 = dragon_train.estimate_vram_gb(model, 4, 1024, "muon", precision="bf16")
        self.assertEqual(fp32["precision"], "fp32")
        self.assertEqual(bf16["precision"], "bf16")
        self.assertEqual(fp32["fp32_master_gb"], 0.0)
        self.assertGreater(bf16["fp32_master_gb"], 0.0)
        # FP32 weights+grads = 8N == BF16 weights+grads+master = 2N+2N+4N, while FP32 activations are 2x BF16
        self.assertAlmostEqual(
            fp32["weights_gb"] + fp32["grads_gb"],
            bf16["weights_gb"] + bf16["grads_gb"] + bf16["fp32_master_gb"],
            places=3,
        )
        self.assertAlmostEqual(fp32["activations_gb"], 2.0 * bf16["activations_gb"], places=3)


if __name__ == "__main__":
    unittest.main()
