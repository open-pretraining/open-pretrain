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
  python3 -m src.train --synthetic --steps 10 --tiny-debug

  # Train a 124M Nano model on pre-tokenized uint16 .bin shards:
  python3 -m src.train --config configs/nano_124m.json --data data/fineweb_edu_train.bin
"""

from __future__ import annotations

import argparse
import json
import tempfile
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


def token_dtype(vocab_size: int, dtype: str = "auto") -> str:
    if dtype == "auto":
        dtype = "uint16" if vocab_size <= 2**16 else "uint32"
    if dtype not in ("uint16", "uint32") or not 0 < vocab_size <= np.iinfo(dtype).max + 1:
        raise ValueError(f"{dtype} cannot represent a vocabulary of size {vocab_size}")
    return dtype


class TokenShardLoader:
    """Sample contiguous next-token windows from a flat shard or a synthetic stream."""

    def __init__(
        self,
        data_path: Path | None,
        vocab_size: int,
        batch_size: int,
        seq_len: int,
        dtype: str = "auto",
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.memmap = None
        dtype = token_dtype(vocab_size, dtype)
        if data_path is not None:
            self.memmap = np.memmap(data_path, dtype=dtype, mode="r")
            if len(self.memmap) < seq_len + 1:
                raise ValueError(f"Dataset {data_path} is shorter than seq_len + 1")

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memmap is None:
            tokens = self.rng.integers(
                self.vocab_size, size=(self.batch_size, self.seq_len + 1), dtype=np.int64
            )
        else:
            starts = self.rng.integers(len(self.memmap) - self.seq_len, size=self.batch_size)
            tokens = np.stack([self.memmap[s : s + self.seq_len + 1] for s in starts])
            if tokens.max() >= self.vocab_size:
                raise ValueError("Token ID exceeds vocabulary. Check the tokenizer and --data-dtype.")
        batch = torch.as_tensor(tokens.astype(np.int64, copy=False), device=device)
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()


@torch.no_grad()
def validation_loss(model, loader, device, batches, use_bf16):
    """Measure next-token cross-entropy on the same held-out windows every time."""
    was_training = model.training
    model.eval()
    state = loader.rng.bit_generator.state
    total = 0.0
    try:
        for _ in range(batches):
            x, y = loader.next_batch(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(x)
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
            total += loss.item()
            del logits
    finally:
        loader.rng.bit_generator.state = state
        model.train(was_training)
    return total / batches


def save_checkpoint(path, model, opt, loader, step, settings, steps):
    # Replace the previous checkpoint only after a successful write.
    state = {
        "model_cfg": vars(model.cfg),
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": step,
        "steps": steps,
        "settings": settings,
        "rng": loader.rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(state, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved step {step} to {path}")


def format_params(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    return f"{n:,}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Modern 2026 LLM pretraining runner.")
    parser.add_argument("--config", type=Path, help="Path to JSON model/training config.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Flat binary token shard.")
    source.add_argument("--synthetic", action="store_true", help="Use random tokens for testing.")
    parser.add_argument(
        "--data-dtype",
        choices=["auto", "uint16", "uint32"],
        default="auto",
        help="Storage for both shards. Auto selects by vocabulary size.",
    )
    parser.add_argument("--val-data", type=Path, help="Separate held-out token shard.")
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tiny-debug", action="store_true", help="Override to tiny 4M debug model.")
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps.")
    parser.add_argument(
        "--stop-at",
        type=int,
        default=None,
        help="Stop and checkpoint after this completed step while keeping --steps as the LR schedule horizon.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument(
        "--gpu-hour-usd", type=float, default=2.50, help="Cost per GPU-hr for live $/1B tok telemetry."
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (CUDA recommended).")
    parser.add_argument(
        "--save-dir", type=Path, default=None, help="Checkpoint directory (automatic for real data)."
    )
    parser.add_argument("--save-every", type=int, default=500, help="Checkpoint interval in steps.")
    parser.add_argument("--resume", type=Path, help="Resume from checkpoint.pt with the same settings.")
    parser.add_argument(
        "--allow-data-change",
        action="store_true",
        help="Allow switching --data when using --resume (e.g., Stage-2 WSD cooldown shards).",
    )
    args = parser.parse_args(argv)
    for name in ("steps", "stop_at", "batch_size", "grad_accum", "seq_len", "save_every", "eval_every", "eval_batches"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.val_data and args.data and args.val_data.samefile(args.data):
        parser.error("Use a separate held-out shard for --val-data")

    raw_cfg: dict = {}
    if args.config:
        raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    model_kwargs = dict(raw_cfg.get("model", {}))
    train_cfg = dict(raw_cfg.get("training", {}))

    if args.tiny_debug:
        model_kwargs = {
            "vocab_size": 4096,
            "n_layer": 4,
            "n_head": 4,
            "n_kv_head": 2,
            "d_model": 256,
            "d_ff": 704,
            "max_seq_len": 256,
            "qk_norm": True,
            "tie_embeddings": True,
            "mtp_depth": 1,
        }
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

    if not 0 < seq_len <= cfg.max_seq_len or min(steps, batch_size, grad_accum) < 1:
        parser.error("Invalid training dimensions or sequence length")
    if args.stop_at is not None and args.stop_at > steps:
        parser.error("--stop-at cannot exceed --steps")
    end_step = args.stop_at or steps
    try:
        dtype = token_dtype(cfg.vocab_size, args.data_dtype)
    except ValueError as exc:
        parser.error(str(exc))
    loader = TokenShardLoader(args.data, cfg.vocab_size, batch_size, seq_len, dtype, args.seed)
    val_loader = None
    if args.val_data:
        val_loader = TokenShardLoader(
            args.val_data, cfg.vocab_size, batch_size, seq_len, dtype, args.seed + 1
        )

    device, peak_tflops, dev_name = detect_device_and_peak_tflops()
    torch.manual_seed(args.seed)
    model = OpenLLM(cfg).to(device)
    opt = build_optimizer(
        model, kind=args.optimizer, adam_lr=adam_lr, muon_lr=muon_lr, weight_decay=weight_decay
    )
    breakdown = model.parameter_breakdown()
    flops_per_tok = model.flops_per_token(seq_len)
    # FP32 weights and gradients, plus one Muon or two AdamW buffers.
    static_bytes = sum(
        p.numel() * (16 if isinstance(optimizer, torch.optim.AdamW) else 12)
        for optimizer in opt.optimizers
        for group in optimizer.param_groups
        for p in group["params"]
    )
    settings = {
        "optimizer": args.optimizer,
        "schedule": args.schedule,
        "seed": args.seed,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "seq_len": seq_len,
        "warmup_steps": warmup_steps,
        "adam_lr": adam_lr,
        "muon_lr": muon_lr,
        "weight_decay": weight_decay,
        "dtype": dtype,
        "data": str(args.data.resolve()) if args.data else None,
    }
    start_step = 0
    save_dir = args.save_dir
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        ckpt_settings = checkpoint.get("settings")
        if args.allow_data_change and isinstance(ckpt_settings, dict):
            same_settings = {k: v for k, v in ckpt_settings.items() if k != "data"} == {
                k: v for k, v in settings.items() if k != "data"
            }
        else:
            same_settings = ckpt_settings == settings
        if not same_settings or checkpoint.get("model_cfg") != vars(cfg):
            parser.error(
                "Incompatible checkpoint. Repeat the original config, data and training options "
                "(or pass --allow-data-change to switch --data on resume)."
            )
        start_step = checkpoint["step"]
        if end_step <= start_step:
            parser.error(f"Target stop step ({end_step}) must exceed the {start_step} completed steps")
        if checkpoint["steps"] != steps:
            print("Total steps changed. Remaining learning rates use the new schedule horizon.")
        if args.allow_data_change and isinstance(ckpt_settings, dict) and ckpt_settings.get("data") != settings["data"]:
            print(f"Dataset changed on resume (--allow-data-change); continuing from step {start_step}.")
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        loader.rng.bit_generator.state = checkpoint["rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        del checkpoint
        save_dir = save_dir or args.resume.parent
        print(f"Resuming from step {start_step}")
    if save_dir is None and args.data:
        Path("checkpoints").mkdir(exist_ok=True)
        save_dir = Path(tempfile.mkdtemp(prefix=f"{args.optimizer}-", dir="checkpoints"))
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"Checkpoint path: {save_dir / 'checkpoint.pt'}")
    tokens_per_step = batch_size * grad_accum * seq_len

    print("=" * 72)
    print(f"Open-Pretrain | Device: {dev_name} (ref peak: {peak_tflops:.0f} TFLOPs/s)")
    print(
        f"Params: {format_params(breakdown['total'])} total "
        f"(emb {format_params(breakdown['embeddings'])}, "
        f"attn {format_params(breakdown['attention'])}, "
        f"mlp {format_params(breakdown['mlp'])})"
    )
    print(
        f"Arch:   L={cfg.n_layer}, d={cfg.d_model}, d_ff={cfg.d_ff}, "
        f"H={cfg.n_head}/{cfg.n_kv_head} GQA, QK-Norm={cfg.qk_norm}, MTP={cfg.mtp_depth}"
    )
    print(
        f"Opt:    {args.optimizer.upper()} | Schedule: {args.schedule.upper()} | "
        f"Tokens/step: {tokens_per_step:,} | Total tokens: {tokens_per_step * steps:,}"
    )
    print(
        f"Math:   {flops_per_tok / 1e9:.3f} GFLOPs/token | "
        f"Est static state: {static_bytes / 1e9:.2f} GB | Token dtype: {dtype}"
    )
    print("=" * 72)

    train_model = torch.compile(model) if args.compile and device.type == "cuda" else model
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    t0 = time.perf_counter()
    for step in range(start_step, end_step):
        step_start = time.perf_counter()
        mult = lr_multiplier(step, steps, schedule=args.schedule, warmup_steps=warmup_steps)
        opt.set_lr_multiplier(mult)
        opt.zero_grad()

        loss_accum = 0.0
        for _ in range(grad_accum):
            x, y = loader.next_batch(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, loss = train_model(x, y)
            del logits
            scaled = loss / grad_accum
            scaled.backward()
            loss_accum += loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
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

        if step == start_step or (step + 1) % max(1, steps // 10) == 0 or step == end_step - 1:
            mem_str = ""
            if device.type == "cuda":
                mem_gb = torch.cuda.max_memory_allocated() / 1e9
                mem_str = f" | peak_vram {mem_gb:.2f}GB"
            print(
                f"step {step + 1:4d}/{steps} | loss {loss_accum:.4f} | lr_x {mult:.3f} | "
                f"{tok_s:8.0f} tok/s | {achieved_tflops:5.2f} TF/s (MFU {mfu:4.1f}%) | "
                f"${usd_per_1b_tok:.2f}/1B tok{mem_str}"
            )

        completed = step + 1
        if save_dir and (completed % args.save_every == 0 or completed == end_step):
            save_checkpoint(save_dir / "checkpoint.pt", model, opt, loader, completed, settings, steps)
        if val_loader and (completed % args.eval_every == 0 or completed == end_step):
            val_ce = validation_loss(model, val_loader, device, args.eval_batches, use_bf16)
            print(f"step {completed} | val_ce {val_ce:.6f}")

    elapsed = time.perf_counter() - t0
    ran = end_step - start_step
    print(f"Finished {ran} steps ({ran * tokens_per_step:,} tokens) in {elapsed:.2f}s.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
