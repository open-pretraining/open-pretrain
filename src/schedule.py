"""
Learning rate schedules for modern LLM pretraining:
  - WSD (Warmup-Stable-Decay, MiniCPM arXiv:2404.06395 & arXiv:2405.18392):
      Allows unlimited training on the stable plateau and clean annealing on
      high-quality mid-training data whenever you want to produce a final checkpoint.
  - Cosine: Classic warmup + cosine decay to min_lr_ratio.
"""

from __future__ import annotations

import math


def lr_multiplier(
    step: int,
    total_steps: int,
    schedule: str = "wsd",
    warmup_steps: int = 100,
    decay_fraction: float = 0.10,
    min_lr_ratio: float = 0.05,
) -> float:
    """Return a multiplier in [min_lr_ratio, 1.0] for the current step."""
    if step < warmup_steps:
        return max(1e-6, (step + 1) / max(1, warmup_steps))

    if schedule == "cosine":
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    if schedule == "wsd":
        decay_steps = max(1, int(total_steps * decay_fraction))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return 1.0
        # 1 - sqrt decay (Hägele et al., arXiv:2405.18392) or linear to min_lr_ratio
        progress = min(1.0, (step - decay_start) / max(1, decay_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - math.sqrt(progress))

    raise ValueError(f"Unknown schedule: {schedule!r} (expected 'wsd' or 'cosine')")
