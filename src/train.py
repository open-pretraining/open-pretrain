#!/usr/bin/env python3
"""
Minimal, modern 2026 LLM pretraining runner with live 'Pretraining by the Numbers' telemetry.

Features:
  - Modern architecture (RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, Flash SDPA, optional MTP)
  - Muon + AdamW hybrid optimizer (arXiv:2502.16982) or pure AdamW
  - WSD (Warmup-Stable-Decay) or Cosine schedule (arXiv:2404.06395, 2405.18392)
  - Live telemetry: loss, tokens/s, achieved TFLOPs/s, MFU%, static/peak VRAM, $/1B tokens
  - Works on CUDA (BF16 + torch.compile), Apple Silicon MPS, or CPU (--synthetic smoke test)

Examples:
  # Instant smoke test (synthetic tokens, tiny model, works on any laptop):
  python3 src/train.py --synthetic --steps 10 --tiny-debug

  # Train a 124M Nano model on pre-tokenized uint16 .bin shards:
  python3 src/train.py --config configs/nano_124m.json --data data/fineweb_edu_train.bin
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.model import ModelConfig, OpenLLM
from src.muon import build_optimizer
from src.schedule import lr_multiplier


GPU_PEAK_TFLOPS_BF16 = {
    "H100": 989.0,
    "H200": 989.0,
    "B200": 2250.0,
    "A100": 312.0,
    "4090": 330.0,
    "5090": 419.0,
}


def detect_device_and_peak_tflops() -> tuple[torch.device, float, str]:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        peak = 312.0
        for key, val in GPU_PEAK_TFLOPS_BF16.items():
            if key in name.upper():
                peak = val
                break
        return torch.device("cuda"), peak, name
    if torch.backends.mps.is_available():
        return torch.device("mps"), 25.0, "Apple Silicon MPS"
    return torch.device("cpu"), 1.0, "CPU"


class TokenShardLoader:
    """Memory-mapped uint16/uint32 token shard loader (or synthetic stream for smoke tests)."""

    def __init__(
        self,
        data_path: Path | None,
        vocab_size: int,
        batch_size: int,
        seq_len: int,
        dtype: str = "uint16",
    ) -> None:
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.memmap = None
        if data_path is not None:
            np_dtype = np.uint16 if dtype == "uint16" else np.uint32
            self.memmap = np.memmap(data_path, dtype=np_dtype, mode="r")
            if len(self.memmap) <= seq_len + 1:
                raise ValueError(f"Dataset {data_path} is shorter than seq_len + 1")

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memmap is None:
            x = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len), dtype=torch.long)
            y = torch.roll(x, shifts=-1, dims=1)
            return x.to(device), y.to(device)

        max_start = len(self.memmap) - self.seq_len - 1
        starts = np.random.randint(0, max_start, size=self.batch_size)
        x_np = np.stack([self.memmap[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([self.memmap[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)


def format_params(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    return f"{n:,}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Modern 2026 LLM pretraining runner.")
    parser.add_argument("--config", type=Path, help="Path to JSON model/training config.")
    parser.add_argument("--data", type=Path, help="Path to uint16 tokenized .bin file.")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic random tokens.")
    parser.add_argument("--tiny-debug", action="store_true", help="Override to tiny 4M debug model.")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--gpu-hour-usd", type=float, default=2.50, help="Cost per GPU-hr for live $/1B tok telemetry.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (CUDA recommended).")
    parser.add_argument("--save-dir", type=Path, default=None, help="Directory to save final checkpoint.")
    args = parser.parse_args()

    raw_cfg: dict = {}
    if args.config:
        raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    model_kwargs = dict(raw_cfg.get("model", {}))
    train_cfg = dict(raw_cfg.get("training", {}))

    if args.tiny_debug:
        model_kwargs = dict(
            vocab_size=4096,
            n_layer=4,
            n_head=4,
            n_kv_head=2,
            d_model=256,
            d_ff=704,
            max_seq_len=256,
            qk_norm=True,
            tie_embeddings=True,
            mtp_depth=1,
        )
        train_cfg.setdefault("batch_size", 4)
        train_cfg.setdefault("grad_accum", 1)
        train_cfg.setdefault("seq_len", 128)
        train_cfg.setdefault("steps", 10)
        train_cfg.setdefault("warmup_steps", 2)

    cfg = ModelConfig(**model_kwargs)
    batch_size = args.batch_size or train_cfg.get("batch_size", 8)
    grad_accum = args.grad_accum or train_cfg.get("grad_accum", 4)
    seq_len = args.seq_len or train_cfg.get("seq_len", min(512, cfg.max_seq_len))
    steps = args.steps or train_cfg.get("steps", 200)
    warmup_steps = train_cfg.get("warmup_steps", max(2, steps // 20))
    adam_lr = train_cfg.get("adam_lr", 3e-4)
    muon_lr = train_cfg.get("muon_lr", 0.02)
    weight_decay = train_cfg.get("weight_decay", 0.1)

    if not args.synthetic and args.data is None:
        print("No --data provided; defaulting to --synthetic stream for smoke test.")

    device, peak_tflops, dev_name = detect_device_and_peak_tflops()
    torch.manual_seed(42)

    model = OpenLLM(cfg).to(device)
    breakdown = model.parameter_breakdown()
    flops_per_tok = model.flops_per_token(seq_len)
    bytes_per_param = 12 if args.optimizer == "muon" else 16
    est_static_gb = (breakdown["total"] * bytes_per_param) / (1024**3)
    tokens_per_step = batch_size * grad_accum * seq_len

    print("=" * 72)
    print(f"Open-Pretrain | Device: {dev_name} (ref peak: {peak_tflops:.0f} TFLOPs/s)")
    print(f"Params: {format_params(breakdown['total'])} total "
          f"(emb {format_params(breakdown['embeddings'])}, "
          f"attn {format_params(breakdown['attention'])}, "
          f"mlp {format_params(breakdown['mlp'])})")
    print(f"Arch:   L={cfg.n_layer}, d={cfg.d_model}, d_ff={cfg.d_ff}, "
          f"H={cfg.n_head}/{cfg.n_kv_head} GQA, QK-Norm={cfg.qk_norm}, MTP={cfg.mtp_depth}")
    print(f"Opt:    {args.optimizer.upper()} | Schedule: {args.schedule.upper()} | "
          f"Tokens/step: {tokens_per_step:,} | Total tokens: {tokens_per_step * steps:,}")
    print(f"Math:   {flops_per_tok / 1e9:.3f} GFLOPs/token | "
          f"Est static state VRAM: {est_static_gb:.2f} GB ({bytes_per_param} B/param)")
    print("=" * 72)

    if args.compile and device.type == "cuda":
        model = torch.compile(model)

    opt = build_optimizer(
        model,
        kind=args.optimizer,
        adam_lr=adam_lr,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
    )
    loader = TokenShardLoader(
        None if args.synthetic else args.data,
        vocab_size=cfg.vocab_size,
        batch_size=batch_size,
        seq_len=seq_len,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float32

    t0 = time.perf_counter()
    for step in range(steps):
        step_start = time.perf_counter()
        mult = lr_multiplier(step, steps, schedule=args.schedule, warmup_steps=warmup_steps)
        opt.set_lr_multiplier(mult)
        opt.zero_grad()

        loss_accum = 0.0
        for _ in range(grad_accum):
            x, y = loader.next_batch(device)
            if device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            scaled = loss / grad_accum
            scaled.backward()
            loss_accum += loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

        dt = max(1e-6, time.perf_counter() - step_start)
        tok_s = tokens_per_step / dt
        achieved_tflops = (flops_per_tok * tok_s) / 1e12
        mfu = 100.0 * achieved_tflops / max(1e-6, peak_tflops)
        usd_per_1b_tok = (1e9 / max(1.0, tok_s)) / 3600.0 * args.gpu_hour_usd

        if step == 0 or (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
            mem_str = ""
            if device.type == "cuda":
                mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
                mem_str = f" | peak_vram {mem_gb:.2f}GB"
            print(
                f"step {step + 1:4d}/{steps} | loss {loss_accum:.4f} | lr_x {mult:.3f} | "
                f"{tok_s:8.0f} tok/s | {achieved_tflops:5.2f} TF/s (MFU {mfu:4.1f}%) | "
                f"${usd_per_1b_tok:.2f}/1B tok{mem_str}"
            )

    elapsed = time.perf_counter() - t0
    print(f"Finished {steps} steps ({steps * tokens_per_step:,} tokens) in {elapsed:.2f}s.")

    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = args.save_dir / "checkpoint.pt"
        torch.save({"model_cfg": cfg.__dict__, "model": model.state_dict()}, ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
