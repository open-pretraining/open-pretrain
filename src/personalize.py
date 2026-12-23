#!/usr/bin/env python3
"""
PersonalLLM (arXiv:2409.20296) Practical Single-User Personalization Toolkit.

Implements the paper's key empirical lessons in pure Python + NumPy (zero GPU required):
  1. Preference Logger: Store your real pairwise (prompt, chosen, rejected) choices.
  2. Winning-Only ICL Prompt Builder:
       PersonalLLM Section 4.1 proved Winning-Only in-context demonstrations outperform
       Winning+Losing pairs on instruction-tuned models. Retrieves the top-k most similar
       past prompts and injects only your preferred outputs.
  3. Reverse PersonalLLM Reward-Ensemble Fitter:
       PersonalLLM models a user as R_i(x, y) = sum_b w_b * RM_b(x, y) on the simplex.
       Given B base reward model scores on your pairwise choices, this fits your personal
       weight vector w via logistic loss + Euclidean projection onto the probability simplex,
       letting you rank candidate outputs (Best-of-N) or filter synthetic data to your taste.
  4. DPO / KTO / SimPO Exporter:
       Converts your preference log into clean JSONL ready for QLoRA/DoRA/DPO/KTO training.

Usage:
  python3 src/personalize.py --demo
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class PreferenceRecord:
    prompt: str
    chosen: str
    rejected: str
    tags: list[str] | None = None
    # Optional base reward model score vectors (length B) for chosen & rejected
    rm_scores_chosen: list[float] | None = None
    rm_scores_rejected: list[float] | None = None


def tokenize_bow(text: str) -> Counter[str]:
    return Counter(re.findall(r"[a-z0-9_]+", text.lower()))


def cosine_bow(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / max(1e-9, na * nb)


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def fit_personal_reward_weights(
    rm_chosen: np.ndarray,
    rm_rejected: np.ndarray,
    steps: int = 1500,
    lr: float = 0.1,
    l2_reg: float = 1e-3,
) -> np.ndarray:
    """
    Invert PersonalLLM Eq. (1):
      R_user(x, y) = sum_b w_b * RM_b(x, y),  w in Delta^{B-1}
    Minimize Bradley-Terry pairwise negative log-likelihood:
      L(w) = mean( log(1 + exp(-w^T (r_chosen - r_rejected))) ) + l2_reg * ||w||^2
    """
    diffs = rm_chosen - rm_rejected  # (N, B)
    n_models = diffs.shape[1]
    w = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    for _ in range(steps):
        margins = diffs @ w  # (N,)
        # Stable sigmoid(-margins) = 1 / (1 + exp(margins))
        probs_wrong = 1.0 / (1.0 + np.exp(np.clip(margins, -30.0, 30.0)))
        grad = -(probs_wrong[:, None] * diffs).mean(axis=0) + 2.0 * l2_reg * w
        w = project_to_simplex(w - lr * grad)
    return w


def build_winning_only_icl_prompt(
    query: str, history: list[PreferenceRecord], k: int = 3
) -> str:
    """
    PersonalLLM (arXiv:2409.20296, Appendix C.2) Winning-Only ICL prompt builder.
    Retrieves the top-k most similar past prompts and includes ONLY liked responses.
    """
    q_bow = tokenize_bow(query)
    scored = sorted(
        history,
        key=lambda rec: cosine_bow(q_bow, tokenize_bow(rec.prompt)),
        reverse=True,
    )[:k]

    parts = ["Below are examples of past conversations with responses this user liked.\n"]
    for rec in scored:
        parts.append(f"User: {rec.prompt}\nLiked Response: {rec.chosen}\n")
    parts.append(
        "Use the examples above to match the user's preferred style, depth, and voice.\n"
        f"User: {query}\nResponse:"
    )
    return "\n".join(parts)


def export_dpo_jsonl(history: list[PreferenceRecord], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in history:
            row = {"prompt": rec.prompt, "chosen": rec.chosen, "rejected": rec.rejected}
            f.write(json.dumps(row) + "\n")
    return len(history)


def export_kto_jsonl(history: list[PreferenceRecord], out_path: Path) -> int:
    """KTO (arXiv:2402.01306) uses unpaired thumbs-up / thumbs-down records."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in history:
            f.write(json.dumps({"prompt": rec.prompt, "completion": rec.chosen, "label": True}) + "\n")
            f.write(json.dumps({"prompt": rec.prompt, "completion": rec.rejected, "label": False}) + "\n")
            count += 2
    return count


def run_demo() -> None:
    print("=== PersonalLLM (arXiv:2409.20296) Reverse-Fitting & Winning-Only ICL Demo ===\n")
    rng = np.random.default_rng(7)
    n_pairs, n_rms = 80, 10
    true_w = np.array([0.45, 0.0, 0.30, 0.0, 0.0, 0.15, 0.0, 0.10, 0.0, 0.0])

    # Simulate 80 prompts where 2 candidate responses are scored by 10 open reward models
    scores_a = rng.normal(0.0, 1.0, size=(n_pairs, n_rms))
    scores_b = rng.normal(0.0, 1.0, size=(n_pairs, n_rms))
    user_pref_a = (scores_a @ true_w) > (scores_b @ true_w)
    rm_chosen = np.where(user_pref_a[:, None], scores_a, scores_b)
    rm_rejected = np.where(user_pref_a[:, None], scores_b, scores_a)

    learned_w = fit_personal_reward_weights(rm_chosen, rm_rejected)
    train_acc = np.mean((rm_chosen @ learned_w) > (rm_rejected @ learned_w))

    # Held-out test accuracy on 200 unseen pairs
    test_a = rng.normal(0.0, 1.0, size=(200, n_rms))
    test_b = rng.normal(0.0, 1.0, size=(200, n_rms))
    test_acc = np.mean(((test_a @ true_w) > (test_b @ true_w)) == ((test_a @ learned_w) > (test_b @ learned_w)))

    print("True personal RM weights:   ", np.round(true_w, 3).tolist())
    print("Learned personal RM weights:", np.round(learned_w, 3).tolist())
    print(f"Pairwise agreement: train={train_acc * 100:.1f}% | held-out test={test_acc * 100:.1f}%\n")

    sample_history = [
        PreferenceRecord(
            prompt="Explain why AdamW needs 16 bytes per parameter during BF16 training.",
            chosen="2B BF16 weights + 2B BF16 grads + 4B FP32 master copy + 8B AdamW moments (m, v) = 16 bytes/param before activations. Muon drops v on 2D weights -> ~12 bytes/param.",
            rejected="Great question! Memory in deep learning is a fascinating and multifaceted topic. Let's explore how GPUs work from first principles...",
        ),
        PreferenceRecord(
            prompt="Should I pretrain a 7B model from scratch or fine-tune Qwen3-8B for my personal assistant?",
            chosen="Fine-tune Qwen3-8B with QLoRA + KTO/DPO (~$10). Pretraining 7B to match modern 15T-token baselines costs $300k+; only pretrain from scratch at 124M-1B for education.",
            rejected="Both approaches have pros and cons depending on your unique organizational synergies and goals...",
        ),
    ]
    icl_prompt = build_winning_only_icl_prompt(
        "How much VRAM do I need to train an 8B model with Muon vs AdamW?",
        sample_history,
        k=2,
    )
    print("--- Generated Winning-Only ICL Prompt ---")
    print(icl_prompt)


def main() -> int:
    parser = argparse.ArgumentParser(description="PersonalLLM single-user toolkit.")
    parser.add_argument("--demo", action="store_true", help="Run reward-fitting & ICL demo.")
    parser.add_argument("--prefs", type=Path, help="Path to preferences.jsonl.")
    parser.add_argument("--export-dpo", type=Path, help="Export DPO JSONL.")
    parser.add_argument("--export-kto", type=Path, help="Export KTO JSONL.")
    args = parser.parse_args()

    if args.demo or not args.prefs:
        run_demo()
        return 0

    history = [
        PreferenceRecord(**json.loads(line))
        for line in args.prefs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.export_dpo:
        n = export_dpo_jsonl(history, args.export_dpo)
        print(f"Exported {n} DPO pairs to {args.export_dpo}")
    if args.export_kto:
        n = export_kto_jsonl(history, args.export_kto)
        print(f"Exported {n} KTO records to {args.export_kto}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
