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

        # Overrides let callers compare checkpointed vs uncheckpointed and chunked vs unchunked CE
        no_ckpt = dragon_train.estimate_vram_gb(model, 4, 1024, "muon", precision="bf16", grad_checkpoint=False)
        no_chunk = dragon_train.estimate_vram_gb(model, 4, 1024, "muon", precision="bf16", ce_chunk_size=0)
        self.assertGreater(no_ckpt["activations_gb"], bf16["activations_gb"])
        self.assertGreater(no_chunk["logits_ce_gb"], bf16["logits_ce_gb"])
        self.assertEqual(no_ckpt["runtime_overhead_gb"], 0.80)

    def test_newton_schulz5_singular_value_compression(self):
        from scripts import dragon_train

        g = torch.diag(torch.tensor([1.0, 0.05], dtype=torch.float32))
        out = dragon_train.newton_schulz5(g, steps=5)
        s_in = torch.linalg.svdvals(g).tolist()
        s_out = torch.linalg.svdvals(out).tolist()
        self.assertAlmostEqual(s_out[0], 0.758, delta=0.02)
        self.assertAlmostEqual(s_out[1], 0.698, delta=0.02)
        compression = (s_in[0] / s_in[1]) / (s_out[0] / s_out[1])
        self.assertGreater(compression, 15.0)

    def test_export_dragon_specs_matches_committed_json(self):
        from scripts import export_dragon_specs

        specs_path = ROOT / "runs" / "dragon_specs.json"
        self.assertTrue(specs_path.exists(), "runs/dragon_specs.json must be committed")
        committed = json.loads(specs_path.read_text(encoding="utf-8"))
        fresh = export_dragon_specs.build_specs()
        self.assertEqual(committed, fresh)
        for preset in ("hatchling", "hatchling-42m", "dragon-8gb", "elder-124m", "trap-250m"):
            self.assertIn(preset, committed["presets"])
            self.assertEqual(committed["presets"][preset]["chinchilla_projected"]["status"], "projected")

    def test_dragon_resume_two_stage_wsd_and_corpus_change(self):
        from scripts import dragon_train

        tiny_preset = {
            "model": dict(vocab_size=320, n_layer=1, n_q=2, n_kv=1, d_model=32, d_ff=64, max_seq_len=32, grad_checkpoint=False, ce_chunk_size=0),
            "train": dict(batch_size=2, grad_accum=1, seq_len=16, steps=4, warmup=1, muon_lr=0.02, adam_lr=1e-3, wd=0.1),
        }
        doc_a = "Language modeling with pretraining corpora and rotary embeddings improves scaling.\n" * 6
        doc_b = "High quality curated mathematics and code cooldown mixtures sharpen reasoning.\n" * 6

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(dragon_train.PRESETS, {"hatchling": tiny_preset}),
            patch.object(dragon_train, "select_device", return_value=CPU),
        ):
            root = Path(tmp)
            corpus_a = root / "stage1.txt"
            corpus_b = root / "stage2.txt"
            corpus_a.write_text("\n\n".join([f"Paper {i}\n{doc_a}" for i in range(6)]), encoding="utf-8")
            corpus_b.write_text("\n\n".join([f"Cooldown {i}\n{doc_b}" for i in range(6)]), encoding="utf-8")

            def run_cli(argv):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    dragon_train.main(argv)
                return buf.getvalue()

            full_dir, staged_dir, s2_dir = root / "full", root / "staged", root / "stage2"
            run_cli([
                "--preset", "hatchling", "--corpus", str(corpus_a),
                "--steps", "4", "--eval-every", "2", "--seed", "7",
                "--out-dir", str(full_dir),
            ])
            run_cli([
                "--preset", "hatchling", "--corpus", str(corpus_a),
                "--steps", "4", "--stop-at", "2", "--eval-every", "2", "--seed", "7",
                "--out-dir", str(staged_dir),
            ])
            ckpt_path = staged_dir / "checkpoint.pt"
            stage1_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(stage1_ckpt["step"], 2)

            # Resuming on same corpus matches uninterrupted 4-step run bit-for-bit
            run_cli([
                "--preset", "hatchling", "--corpus", str(corpus_a),
                "--steps", "4", "--resume", str(ckpt_path), "--eval-every", "2", "--seed", "7",
                "--out-dir", str(staged_dir),
            ])
            full_ckpt = torch.load(full_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
            resumed_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(resumed_ckpt["step"], 4)
            self.assertEqual(resumed_ckpt["rng_np"], full_ckpt["rng_np"])
            for k, v in full_ckpt["model"].items():
                torch.testing.assert_close(resumed_ckpt["model"][k], v, rtol=0, atol=0)

            # Re-save stage1 checkpoint at step 2 for corpus-change test
            torch.save(stage1_ckpt, ckpt_path)
            s2_base = [
                "--preset", "hatchling", "--corpus", str(corpus_b),
                "--steps", "4", "--resume", str(ckpt_path), "--eval-every", "2", "--seed", "7",
                "--out-dir", str(s2_dir), "--manifest-out", str(s2_dir / "manifest.json"),
            ]
            with self.assertRaises(SystemExit):
                run_cli(s2_base)

            out = run_cli(s2_base + ["--allow-corpus-change"])
            self.assertIn("--allow-corpus-change", out)
            s2_ckpt = torch.load(s2_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
            self.assertEqual(s2_ckpt["step"], 4)
            self.assertEqual(s2_ckpt["tokenizer_sha256"], stage1_ckpt["tokenizer_sha256"])
            manifest = json.loads((s2_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["shard_stats"]["reused_tokenizer"])
            self.assertTrue(manifest["train_config"]["allow_corpus_change"])
            self.assertEqual(manifest["final_metrics"]["steps_completed"], 4)

    def test_committed_manifests_schema_and_signals(self):
        required_keys = {
            "schema_version", "command", "git_commit", "timestamp_utc", "environment",
            "seed", "preset", "model_config", "train_config", "param_counts",
            "corpus_sha256", "tokenizer_sha256", "shard_stats", "vram_estimate_active",
            "vram_estimate_bf16", "peak_memory", "history", "samples", "final_metrics",
        }
        names = [
            "dragon_8gb_dryrun.json",
            "hatchling_baseline.json",
            "hatchling_lr_explosion.json",
            "hatchling_memorization.json",
        ]
        loaded = {}
        for name in names:
            path = ROOT / "runs" / name
            self.assertTrue(path.exists(), f"Missing committed manifest {name}")
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn("/Users/", raw)
            self.assertNotIn("/home/", raw)
            data = json.loads(raw)
            self.assertTrue(required_keys.issubset(data.keys()), f"{name} missing keys")
            self.assertEqual(len(data["corpus_sha256"]), 64)
            self.assertGreaterEqual(len(data["git_commit"]), 7)
            for env_key in ("python", "torch", "numpy", "platform", "device", "active_precision"):
                self.assertIn(env_key, data["environment"])
            if not data["train_config"]["dry_run"]:
                self.assertEqual(len(data["tokenizer_sha256"]), 64)
                self.assertGreaterEqual(len(data["history"]), 3)
                self.assertGreaterEqual(len(data["samples"]), 2)
                for h in data["history"]:
                    self.assertTrue({"step", "train_loss", "val_loss", "val_bpb", "lr_mult", "elapsed_s"}.issubset(h.keys()))
                for s in data["samples"]:
                    self.assertTrue({"step", "prompt", "text"}.issubset(s.keys()))
            loaded[name] = data

        base = loaded["hatchling_baseline.json"]["final_metrics"]
        self.assertLess(base["val_bpb_end"], base["val_bpb_start"] - 1.0)

        lrexp_max_bpb = max(h["val_bpb"] for h in loaded["hatchling_lr_explosion.json"]["history"] if h["val_bpb"] is not None)
        self.assertGreater(lrexp_max_bpb, base["val_bpb_start"] + 1.0)

        mem = loaded["hatchling_memorization.json"]["final_metrics"]
        self.assertLess(mem["train_loss_end"], 0.5)
        self.assertGreater(mem["val_bpb_end"], mem["val_bpb_min"])


if __name__ == "__main__":
    unittest.main()
