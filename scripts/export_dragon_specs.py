#!/usr/bin/env python3
"""Export canonical Dragon preset specs, VRAM budgets, Chinchilla projections, and NS5 check.

Single source of truth: imports PRESETS, DragonConfig, Dragon, estimate_vram_gb,
and newton_schulz5 directly from scripts/dragon_train.py so the guide and browser
lab never drift from the trainer.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.dragon_train import (  # noqa: E402
    PRESETS,
    Dragon,
    DragonConfig,
    estimate_vram_gb,
    newton_schulz5,
)

EFFECTIVE_TFLOPS_8GB_GPU = 15.0  # Conservative sustained BF16 TFLOPS (~30-50% MFU on 8 GB consumer GPU)
CHINCHILLA_TOKENS_PER_PARAM = 20


def _build_meta_model(preset_name: str) -> Dragon:
    cfg = DragonConfig(**PRESETS[preset_name]["model"])
    with torch.device("meta"):
        return Dragon(cfg)


def _chinchilla_projection(n_params: int) -> dict[str, float | int | str]:
    tokens = CHINCHILLA_TOKENS_PER_PARAM * n_params
    flops_per_token = 6 * n_params
    assumed_tok_per_s = (EFFECTIVE_TFLOPS_8GB_GPU * 1e12) / flops_per_token
    hours = tokens / (assumed_tok_per_s * 3600.0)
    return {
        "status": "projected",
        "tokens_per_param": CHINCHILLA_TOKENS_PER_PARAM,
        "chinchilla_tokens": tokens,
        "chinchilla_tokens_b": round(tokens / 1e9, 4),
        "assumed_effective_tflops_bf16": EFFECTIVE_TFLOPS_8GB_GPU,
        "flops_per_token": flops_per_token,
        "assumed_tok_per_s": round(assumed_tok_per_s, 1),
        "projected_hours": round(hours, 2),
        "projected_days": round(hours / 24.0, 2),
        "note": (
            f"Analytical projection assuming 6*N FLOPs/tok, {CHINCHILLA_TOKENS_PER_PARAM} tok/param, "
            f"and {EFFECTIVE_TFLOPS_8GB_GPU:.1f} sustained BF16 TFLOPS on an 8 GB consumer GPU."
        ),
    }


def verify_newton_schulz5() -> dict[str, object]:
    """Verify quintic Newton-Schulz orthogonalization on diag(1.0, 0.05)."""
    g = torch.diag(torch.tensor([1.0, 0.05], dtype=torch.float32))
    out = newton_schulz5(g, steps=5)
    s_in = [round(float(v), 4) for v in torch.linalg.svdvals(g).tolist()]
    s_out_raw = [float(v) for v in torch.linalg.svdvals(out).tolist()]
    s_out = [round(v, 4) for v in s_out_raw]
    cond_in = s_in[0] / s_in[-1]
    cond_out = s_out_raw[0] / s_out_raw[-1]
    return {
        "matrix": "diag(1.0, 0.05)",
        "steps": 5,
        "coefficients": {"a": 3.4445, "b": -4.775, "c": 2.0315},
        "input_singular_values": s_in,
        "output_singular_values": s_out,
        "input_condition_number": round(cond_in, 4),
        "output_condition_number": round(cond_out, 4),
        "condition_compression_ratio": round(cond_in / cond_out, 4),
    }


def build_specs() -> dict[str, object]:
    models = {name: _build_meta_model(name) for name in PRESETS}

    presets_out: dict[str, object] = {}
    for name, spec in PRESETS.items():
        model = models[name]
        pc = model.param_counts()
        tr = dict(spec["train"])
        bs, ga, sl = tr["batch_size"], tr["grad_accum"], tr["seq_len"]
        tr["tokens_per_step"] = bs * ga * sl
        presets_out[name] = {
            "name": name,
            "model_config": asdict(model.cfg),
            "train_config": tr,
            "param_counts": {**pc, "total_m": round(pc["total"] / 1e6, 2)},
            "vram_default_muon": {
                "bf16": estimate_vram_gb(model, bs, sl, "muon", precision="bf16"),
                "fp32": estimate_vram_gb(model, bs, sl, "muon", precision="fp32"),
            },
            "vram_default_adamw": {
                "bf16": estimate_vram_gb(model, bs, sl, "adamw", precision="bf16"),
                "fp32": estimate_vram_gb(model, bs, sl, "adamw", precision="fp32"),
            },
            "chinchilla_projected": _chinchilla_projection(pc["total"]),
        }

    scenario_defs = [
        ("dragon_8gb_canonical_muon", "dragon-8gb", 4, 1024, "muon", True, 256),
        ("dragon_8gb_canonical_adamw", "dragon-8gb", 4, 1024, "adamw", True, 256),
        ("dragon_8gb_no_chunk_ce", "dragon-8gb", 4, 1024, "muon", True, 0),
        ("dragon_8gb_no_ckpt", "dragon-8gb", 4, 1024, "muon", False, 256),
        ("dragon_8gb_naive_no_ckpt_no_chunk", "dragon-8gb", 4, 1024, "muon", False, 0),
        ("dragon_8gb_b8_chunked", "dragon-8gb", 8, 1024, "muon", True, 256),
        ("dragon_8gb_b8_no_chunk", "dragon-8gb", 8, 1024, "muon", True, 0),
        ("hatchling_42m_default", "hatchling-42m", 8, 1024, "muon", True, 256),
        ("hatchling_42m_adamw", "hatchling-42m", 8, 1024, "adamw", True, 256),
        ("elder_124m_default_oom", "elder-124m", 8, 1024, "muon", False, 0),
        ("elder_124m_rescued", "elder-124m", 4, 1024, "muon", True, 256),
        ("trap_250m_default_oom", "trap-250m", 8, 1024, "muon", False, 0),
        ("trap_250m_b2_ckpt_chunked", "trap-250m", 2, 1024, "muon", True, 256),
    ]

    vram_scenarios: dict[str, object] = {}
    for key, preset_name, bs, sl, opt, ckpt, chunk in scenario_defs:
        model = models[preset_name]
        vram_scenarios[key] = {
            "preset": preset_name,
            "batch_size": bs,
            "seq_len": sl,
            "optimizer": opt,
            "grad_checkpoint": ckpt,
            "ce_chunk_size": chunk,
            "bf16": estimate_vram_gb(
                model, bs, sl, opt, precision="bf16", grad_checkpoint=ckpt, ce_chunk_size=chunk
            ),
            "fp32": estimate_vram_gb(
                model, bs, sl, opt, precision="fp32", grad_checkpoint=ckpt, ce_chunk_size=chunk
            ),
        }

    return {
        "schema_version": "1.0",
        "source": "scripts/dragon_train.py",
        "vram_formula": {
            "ceiling_gb": 8.0,
            "runtime_overhead_gb": 0.8,
            "notes": (
                "Deterministic analytical VRAM estimator from scripts/dragon_train.py:estimate_vram_gb "
                "(weights + grads + fp32_master + optimizer_states + activations + logits_ce + 0.80 GB runtime overhead)."
            ),
        },
        "presets": presets_out,
        "vram_scenarios": vram_scenarios,
        "newton_schulz5_check": verify_newton_schulz5(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export canonical Dragon specs JSON.")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "dragon_specs.json")
    args = ap.parse_args(argv)
    specs = build_specs()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(specs, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
