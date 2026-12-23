#!/usr/bin/env python3
r"""
              __====-_  _-====__
        _--^^^#####//      \\#####^^^--_
     _-^##########// (    ) \\##########^-_
    -############//  |\^^/|  \\############-
   /############//   (@::@)   \\############\
  /#############((     \\//     ))############\
 -###############\\    (oo)    //##############-
-#################\\  / "" \  //################-
                      (    )    Dragon · 8 GB VRAM

Dragon: Standalone modern LLM pretraining in clean, hackable PyTorch.

Self-contained end-to-end pretraining with only PyTorch + NumPy:
  - Pure-Python byte-level BPE tokenizer trained on the train split (uint16 shards)
  - Modern decoder Transformer: RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, Flash SDPA
  - Tied embeddings, activation checkpointing, and checkpointed chunked cross-entropy
  - Hybrid Muon (quintic Newton-Schulz) + AdamW optimizer, or pure AdamW
  - Warmup-Stable-Decay (WSD) schedule with 1 - sqrt(t) cooldown
  - Exact 8 GB VRAM analytical estimator (--dry-run) + live held-out BPB telemetry

Examples:
  python dragon_train.py --corpus abstracts.txt --preset hatchling --steps 200
  python dragon_train.py --corpus abstracts.txt --preset dragon-8gb --dry-run
  python dragon_train.py --corpus abstracts.txt --preset dragon-8gb --steps 2 --seq-len 256
"""

from __future__ import annotations

import argparse, hashlib, heapq, json, math, platform, re, resource, subprocess, sys, time, tracemalloc
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_ckpt

# ---------------------------------------------------------------------------
# 1. Pure-Python Byte-Level BPE Tokenizer & uint16 Shard Builder
# ---------------------------------------------------------------------------

WORD_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
EOT_ID = 256


def _merge_pair(ids: list[int], a: int, b: int, new_id: int) -> list[int]:
    out, i, n = [], 0, len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPETokenizer:
    """Byte-level BPE tokenizer (0..255 raw bytes, 256=<|eot|>, 257+ merges)."""

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = merges or []
        self.rank = {pair: 257 + i for i, pair in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.vocab[EOT_ID] = b"\n\n"
        for i, (a, b) in enumerate(self.merges):
            self.vocab[257 + i] = self.vocab[a] + self.vocab[b]

    def byte_lengths(self, padded_vocab: int) -> np.ndarray:
        lens = np.ones(padded_vocab, dtype=np.int32)
        for tid, raw in self.vocab.items():
            lens[tid] = len(raw)
        return lens

    @classmethod
    def train(cls, text: str, target_vocab: int) -> ByteBPETokenizer:
        assert 257 <= target_vocab <= 65_536, "vocab_size must fit in uint16 (<=65536)"
        wc = Counter(tuple(w.encode("utf-8")) for w in WORD_RE.findall(text))
        words, freqs = [list(w) for w in wc], list(wc.values())
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += freqs[wi]
                pair_words[p].add(wi)
        heap = [(-c, p) for p, c in pair_counts.items() if c >= 2]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        while len(merges) < target_vocab - 257 and heap:
            neg_c, best = heapq.heappop(heap)
            if pair_counts.get(best, 0) < 2 or -neg_c != pair_counts[best]:
                continue
            new_id = 257 + len(merges)
            merges.append(best)
            a_b, b_b = best
            touched: set[tuple[int, int]] = set()
            for wi in list(pair_words.pop(best, ())):
                w, f = words[wi], freqs[wi]
                nw = _merge_pair(w, a_b, b_b, new_id)
                if len(nw) == len(w):
                    continue
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    touched.add(p)
                words[wi] = nw
                for p in zip(nw, nw[1:]):
                    pair_counts[p] += f
                    pair_words[p].add(wi)
                    touched.add(p)
            for p in touched:
                if pair_counts[p] >= 2:
                    heapq.heappush(heap, (-pair_counts[p], p))
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        out, cache = [], {}
        for chunk in WORD_RE.findall(text):
            if chunk not in cache:
                ids = list(chunk.encode("utf-8"))
                while len(ids) >= 2:
                    best = min(
                        ((self.rank.get((ids[i], ids[i + 1]), 10**9), i) for i in range(len(ids) - 1)),
                        key=lambda x: x[0],
                    )
                    if best[0] == 10**9:
                        break
                    ids = _merge_pair(ids, ids[best[1]], ids[best[1] + 1], best[0])
                cache[chunk] = ids
            out.extend(cache[chunk])
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab.get(i, b"") for i in ids).decode("utf-8", errors="replace")


def prepare_shards(
    corpus: Path,
    out_dir: Path,
    vocab_size: int,
    seed: int,
    val_frac: float = 0.10,
    max_docs: int | None = None,
    tokenizer: ByteBPETokenizer | None = None,
):
    """Split papers 90/10 BEFORE training BPE, then write uint16 train/val shards."""
    assert vocab_size <= 65_536, f"vocab_size={vocab_size} exceeds uint16 max (65536)"
    blocks = [b.strip() for b in corpus.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    if blocks and blocks[0].startswith("arXiv abstracts"):
        blocks = blocks[1:]
    order = np.random.default_rng(seed).permutation(len(blocks))
    n_val = max(1, int(round(len(blocks) * val_frac)))
    val_docs = [blocks[i] for i in order[:n_val]]
    train_docs = [blocks[i] for i in order[n_val:]]
    if max_docs is not None:
        if max_docs < 1:
            raise ValueError(f"max_docs must be >= 1, got {max_docs}")
        train_docs = train_docs[:max_docs]

    t0 = time.perf_counter()
    if tokenizer is None:
        tok = ByteBPETokenizer.train("\n\n".join(train_docs), target_vocab=vocab_size)
        bpe_sec = time.perf_counter() - t0
    else:
        tok = tokenizer
        bpe_sec = 0.0

    def encode_docs(docs: list[str]) -> tuple[np.ndarray, int]:
        ids, n_bytes = [], 0
        for d in docs:
            ids.extend(tok.encode(d))
            ids.append(EOT_ID)
            n_bytes += len(d.encode("utf-8")) + 2
        arr = np.asarray(ids, dtype=np.uint16)
        assert len(arr) > 0 and int(arr.max()) < vocab_size
        return arr, n_bytes

    train_ids, tr_bytes = encode_docs(train_docs)
    val_ids, va_bytes = encode_docs(val_docs)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids.tofile(out_dir / "train.bin")
    val_ids.tofile(out_dir / "val.bin")
    (out_dir / "tokenizer.json").write_text(json.dumps({"merges": tok.merges}), encoding="utf-8")
    stats = {
        "n_docs_total": len(blocks), "n_docs_train": len(train_docs), "n_docs_val": len(val_docs),
        "max_docs": max_docs, "reused_tokenizer": tokenizer is not None,
        "trained_vocab": len(tok.vocab), "padded_vocab": vocab_size,
        "train_tokens": int(len(train_ids)), "val_tokens": int(len(val_ids)),
        "train_bytes_per_token": round(tr_bytes / len(train_ids), 4),
        "val_bytes_per_token": round(va_bytes / len(val_ids), 4),
        "bpe_train_sec": round(bpe_sec, 3),
    }
    return tok, train_ids, val_ids, stats


# ---------------------------------------------------------------------------
# 2. Modern Decoder Transformer (RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, Flash SDPA)
# ---------------------------------------------------------------------------

@dataclass
class DragonConfig:
    vocab_size: int = 2048
    n_layer: int = 6
    n_q: int = 8
    n_kv: int = 2
    d_model: int = 256
    d_ff: int = 704
    max_seq_len: int = 256
    rope_theta: float = 500_000.0
    norm_eps: float = 1e-6
    grad_checkpoint: bool = False
    ce_chunk_size: int = 0  # >0 enables checkpointed chunked cross-entropy

    def __post_init__(self) -> None:
        assert self.d_model % self.n_q == 0 and self.n_q % self.n_kv == 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_q


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()).type_as(x) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.size(2)
    c, s = cos[:t].view(1, 1, t, -1), sin[:t].view(1, 1, t, -1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2).type_as(x)


class GQA(nn.Module):
    def __init__(self, c: DragonConfig) -> None:
        super().__init__()
        self.n_q, self.n_kv, self.hd, self.n_rep = c.n_q, c.n_kv, c.head_dim, c.n_q // c.n_kv
        self.wq = nn.Linear(c.d_model, c.n_q * self.hd, bias=False)
        self.wk = nn.Linear(c.d_model, c.n_kv * self.hd, bias=False)
        self.wv = nn.Linear(c.d_model, c.n_kv * self.hd, bias=False)
        self.wo = nn.Linear(c.n_q * self.hd, c.d_model, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.hd, c.norm_eps), RMSNorm(self.hd, c.norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = apply_rope(self.q_norm(self.wq(x).view(b, t, self.n_q, self.hd).transpose(1, 2)), cos, sin)
        k = apply_rope(self.k_norm(self.wk(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)), cos, sin)
        v = self.wv(x).view(b, t, self.n_kv, self.hd).transpose(1, 2)
        if self.n_rep > 1:
            k, v = k.repeat_interleave(self.n_rep, dim=1), v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(b, t, -1))


class DragonBlock(nn.Module):
    def __init__(self, c: DragonConfig) -> None:
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(c.d_model, c.norm_eps), GQA(c)
        self.mlp_norm = RMSNorm(c.d_model, c.norm_eps)
        self.w_gate = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.w_up = nn.Linear(c.d_model, c.d_ff, bias=False)
        self.w_down = nn.Linear(c.d_ff, c.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        h = self.mlp_norm(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))


class Dragon(nn.Module):
    def __init__(self, cfg: DragonConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([DragonBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Tied input/output embeddings

        freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
        angles = torch.outer(torch.arange(cfg.max_seq_len, dtype=torch.float32), freqs)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, 0.0, resid_std)
            nn.init.normal_(blk.w_down.weight, 0.0, resid_std)

    def _chunked_ce(self, h: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Checkpointed chunked cross-entropy so [B, S, V] logits never spike VRAM."""
        hf, tf = h.reshape(-1, h.size(-1)), targets.reshape(-1)
        n_tok, chunk = tf.numel(), self.cfg.ce_chunk_size
        chunk_fn = lambda hc, tc, w: F.cross_entropy(F.linear(hc, w).float(), tc, reduction="sum")
        total = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, n_tok, chunk):
            hc, tc = hf[i : i + chunk], tf[i : i + chunk]
            total = total + (
                grad_ckpt(chunk_fn, hc, tc, self.lm_head.weight, use_reentrant=False)
                if self.training and h.requires_grad
                else chunk_fn(hc, tc, self.lm_head.weight)
            )
        return total / n_tok

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = grad_ckpt(blk, x, self.rope_cos, self.rope_sin, use_reentrant=False) if self.cfg.grad_checkpoint and self.training else blk(x, self.rope_cos, self.rope_sin)
        h = self.final_norm(x)
        if targets is None:
            return self.lm_head(h), None
        if self.cfg.ce_chunk_size > 0:
            return None, self._chunked_ce(h, targets)
        logits = self.lm_head(h)
        return logits, F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new: int = 80,
        temp: float = 0.8,
        top_k: int = 40,
        seed: int | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        gen = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.cfg.max_seq_len :])
            logits = logits[:, -1, :].float()
            if not torch.isfinite(logits).all():
                break
            logits = logits / max(temp, 1e-5)
            vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < vals[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1).cpu()
            if not torch.isfinite(probs).all() or float(probs.sum()) <= 0.0:
                break
            next_tok = torch.multinomial(probs, 1, generator=gen).to(idx.device)
            idx = torch.cat([idx, next_tok], dim=1)
        self.train(was_training)
        return idx

    def param_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        muon_2d = sum(p.numel() for n, p in self.named_parameters() if p.ndim == 2 and "tok_emb" not in n)
        return {"total": total, "embeddings": self.tok_emb.weight.numel(), "muon_2d": muon_2d, "adam_1d_and_emb": total - muon_2d}


# ---------------------------------------------------------------------------
# 3. Hybrid Muon (Newton-Schulz 5) + AdamW Optimizer & WSD Schedule
# ---------------------------------------------------------------------------

@torch.no_grad()
def newton_schulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if g.device.type == "cuda" else g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        x = a * x + (b * aa + c * (aa @ aa)) @ x
    return (x.T if transposed else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.1) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            lr, beta, wd = g["lr"], g["momentum"], g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p.grad))
                buf.mul_(beta).add_(p.grad)
                ortho = newton_schulz5(p.grad.add(buf, alpha=beta))
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-lr * 0.2 * math.sqrt(max(p.size(0), p.size(1))))


class HybridOptimizer:
    def __init__(self, opts: list[torch.optim.Optimizer]) -> None:
        self.opts = opts
    def zero_grad(self) -> None:
        for o in self.opts: o.zero_grad(set_to_none=True)
    def step(self) -> None:
        for o in self.opts: o.step()
    def set_lr_mult(self, mult: float) -> None:
        for o in self.opts:
            for g in o.param_groups: g["lr"] = g["base_lr"] * mult
    def set_base_lrs(self, muon_lr: float | None = None, adam_lr: float | None = None) -> None:
        for o in self.opts:
            for g in o.param_groups:
                if isinstance(o, Muon) and muon_lr is not None:
                    g["base_lr"] = muon_lr
                elif not isinstance(o, Muon) and adam_lr is not None:
                    g["base_lr"] = adam_lr
    def state_dict(self) -> list[dict]:
        return [o.state_dict() for o in self.opts]
    def load_state_dict(self, states: list[dict]) -> None:
        if len(states) != len(self.opts):
            raise ValueError(f"Optimizer state count mismatch: {len(states)} vs {len(self.opts)}")
        for o, s in zip(self.opts, states):
            o.load_state_dict(s)


def build_optimizer(model: Dragon, kind: str, adam_lr: float, muon_lr: float, wd: float) -> HybridOptimizer:
    muon_p, adam_wd, adam_nowd, seen = [], [], [], set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if kind == "muon" and p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name:
            muon_p.append(p)
        elif p.ndim >= 2:
            adam_wd.append(p)
        else:
            adam_nowd.append(p)
    opts: list[torch.optim.Optimizer] = []
    if muon_p:
        m = Muon(muon_p, lr=muon_lr, weight_decay=wd)
        m.param_groups[0]["base_lr"] = muon_lr
        opts.append(m)
    groups = [g for g in [
        {"params": adam_wd, "lr": adam_lr, "base_lr": adam_lr, "weight_decay": wd} if adam_wd else None,
        {"params": adam_nowd, "lr": adam_lr, "base_lr": adam_lr, "weight_decay": 0.0} if adam_nowd else None,
    ] if g]
    if groups:
        opts.append(torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8))
    return HybridOptimizer(opts)


def wsd_lr_mult(step: int, total: int, warmup: int, decay_frac: float = 0.20, min_ratio: float = 0.05) -> float:
    """Warmup-Stable-Decay learning-rate schedule with 1 - sqrt(t) cooldown."""
    if step < warmup:
        return max(1e-6, (step + 1) / max(1, warmup))
    decay_start = max(warmup, total - max(1, int(total * decay_frac)))
    if step < decay_start:
        return 1.0
    progress = min(1.0, (step + 1 - decay_start) / max(1, total - decay_start))
    return min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(progress))


# ---------------------------------------------------------------------------
# 4. Exact 8 GB VRAM Analytical Estimator, Presets, Eval & CLI
# ---------------------------------------------------------------------------

def estimate_vram_gb(
    model: Dragon,
    batch_size: int,
    seq_len: int,
    opt_kind: str,
    precision: str = "fp32",
    grad_checkpoint: bool | None = None,
    ce_chunk_size: int | None = None,
) -> dict[str, float | str | bool | int]:
    """Analytical VRAM budget vs 8.00 GB GPU ceiling for the active precision ('fp32' or 'bf16')."""
    if precision not in ("fp32", "bf16"):
        raise ValueError(f"Unsupported precision: {precision!r}")
    c, pc, gb = model.cfg, model.param_counts(), 1e9
    use_ckpt = c.grad_checkpoint if grad_checkpoint is None else grad_checkpoint
    chunk_sz = c.ce_chunk_size if ce_chunk_size is None else ce_chunk_size
    n_tot, n_muon, n_adam = pc["total"], pc["muon_2d"], pc["adam_1d_and_emb"]
    if precision == "bf16":
        weights, grads, master, act_bytes = 2 * n_tot / gb, 2 * n_tot / gb, 4 * n_tot / gb, 2
    else:
        weights, grads, master, act_bytes = 4 * n_tot / gb, 4 * n_tot / gb, 0.0, 4
    opt = (4 * n_muon + 8 * n_adam) / gb if opt_kind == "muon" else (8 * n_tot) / gb
    layer_act = batch_size * seq_len * (10 * c.d_model + 3 * c.d_ff) * act_bytes / gb
    act = (c.n_layer * batch_size * seq_len * c.d_model * act_bytes) / gb + layer_act if use_ckpt else c.n_layer * layer_act
    logits = 2 * (chunk_sz if chunk_sz > 0 else batch_size * seq_len) * c.vocab_size * 4 / gb
    overhead = 0.80  # CUDA/MPS kernels + caching allocator fragmentation
    total = weights + grads + master + opt + act + logits + overhead
    return {
        "precision": precision,
        "grad_checkpoint": use_ckpt,
        "ce_chunk_size": chunk_sz,
        "weights_gb": round(weights, 4), "grads_gb": round(grads, 4),
        "fp32_master_gb": round(master, 4), "optimizer_states_gb": round(opt, 4),
        "activations_gb": round(act, 4), "logits_ce_gb": round(logits, 4),
        "runtime_overhead_gb": overhead, "total_est_gb": round(total, 4),
        "ceiling_gb": 8.0, "headroom_gb": round(8.0 - total, 4),
    }


def _sample_mps_mb() -> tuple[float, float]:
    """Sample current and driver MPS allocated memory in MB (PyTorch MPS lacks a hardware watermark)."""
    cur = torch.mps.current_allocated_memory() / 1e6 if hasattr(torch.mps, "current_allocated_memory") else 0.0
    drv = torch.mps.driver_allocated_memory() / 1e6 if hasattr(torch.mps, "driver_allocated_memory") else 0.0
    return cur, drv


def measure_peak_memory(device: torch.device) -> dict[str, float]:
    out = {"rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 2)}
    if tracemalloc.is_tracing():
        out["tracemalloc_peak_mb"] = round(tracemalloc.get_traced_memory()[1] / 1e6, 2)
    if device.type == "cuda":
        out["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 2)
    elif device.type == "mps":
        if hasattr(torch.mps, "current_allocated_memory"):
            out["mps_current_mb"] = round(torch.mps.current_allocated_memory() / 1e6, 2)
        if hasattr(torch.mps, "driver_allocated_memory"):
            out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / 1e6, 2)
    return out


PRESETS: dict[str, dict] = {
    "hatchling": {
        "model": dict(vocab_size=2048, n_layer=6, n_q=8, n_kv=2, d_model=256, d_ff=704, max_seq_len=256, grad_checkpoint=False, ce_chunk_size=0),
        "train": dict(batch_size=8, grad_accum=2, seq_len=256, steps=200, warmup=15, muon_lr=0.02, adam_lr=1e-3, wd=0.1),
    },
    "hatchling-42m": {
        "model": dict(vocab_size=16384, n_layer=10, n_q=8, n_kv=2, d_model=512, d_ff=1792, max_seq_len=1024, grad_checkpoint=True, ce_chunk_size=256),
        "train": dict(batch_size=8, grad_accum=8, seq_len=1024, steps=1000, warmup=50, muon_lr=0.02, adam_lr=8e-4, wd=0.1),
    },
    "dragon-8gb": {
        "model": dict(vocab_size=16384, n_layer=12, n_q=10, n_kv=2, d_model=640, d_ff=2752, max_seq_len=1024, grad_checkpoint=True, ce_chunk_size=256),
        "train": dict(batch_size=4, grad_accum=16, seq_len=1024, steps=1000, warmup=50, muon_lr=0.02, adam_lr=6e-4, wd=0.1),
    },
    "elder-124m": {
        "model": dict(vocab_size=50304, n_layer=12, n_q=12, n_kv=4, d_model=768, d_ff=2400, max_seq_len=1024, grad_checkpoint=False, ce_chunk_size=0),
        "train": dict(batch_size=8, grad_accum=8, seq_len=1024, steps=1000, warmup=50, muon_lr=0.02, adam_lr=6e-4, wd=0.1),
    },
    "trap-250m": {
        "model": dict(vocab_size=50304, n_layer=18, n_q=16, n_kv=4, d_model=1024, d_ff=2816, max_seq_len=1024, grad_checkpoint=False, ce_chunk_size=0),
        "train": dict(batch_size=8, grad_accum=8, seq_len=1024, steps=1000, warmup=50, muon_lr=0.02, adam_lr=6e-4, wd=0.1),
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _round_finite(val: float | None, ndigits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _sanitize_arg(arg: str) -> str:
    """Keep local user/machine paths out of committed manifests."""
    repo_root = str(Path(__file__).resolve().parents[1])
    home = str(Path.home())
    if arg.startswith(repo_root + "/"):
        return arg[len(repo_root) + 1 :]
    if arg == repo_root:
        return "."
    if arg.startswith(home + "/"):
        return "~/" + arg[len(home) + 1 :]
    return arg


def _generate_sample(model: Dragon, tok: ByteBPETokenizer, prompt: str, device: torch.device, seed: int, max_new: int = 80) -> str:
    prompt_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out_ids = model.generate(prompt_ids, max_new=max_new, temp=0.8, top_k=40, seed=seed)[0].tolist()
    if len(out_ids) == prompt_ids.size(1):
        return prompt + " [generation aborted: non-finite logits]"
    return tok.decode(out_ids)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


@torch.no_grad()
def evaluate_val(model: Dragon, val_arr: np.ndarray, byte_lens: np.ndarray, seq_len: int, device: torch.device):
    was_training = model.training
    model.eval()
    win_len = min(seq_len, max(1, len(val_arr) - 1))
    n_win, nats, toks, nbytes = max(1, (len(val_arr) - 1) // win_len), 0.0, 0, 0
    for i in range(n_win):
        win = val_arr[i * win_len : i * win_len + win_len + 1].astype(np.int64, copy=False)
        _, loss = model(torch.as_tensor(win[:-1][None, :], device=device), torch.as_tensor(win[1:][None, :], device=device))
        val = loss.item()
        if not math.isfinite(val):
            model.train(was_training)
            return float("nan"), float("nan")
        nats += val * (len(win) - 1)
        toks += len(win) - 1
        nbytes += int(byte_lens[win[1:]].sum())
    model.train(was_training)
    return nats / toks, nats / (nbytes * math.log(2.0))


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="Dragon: standalone modern LLM pretraining.")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="hatchling")
    ap.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--stop-at", type=int, default=None, help="Halt after step N while preserving total --steps WSD horizon.")
    ap.add_argument("--resume", type=Path, default=None, help="Resume model, optimizer, RNG, step, and tokenizer from checkpoint.pt.")
    ap.add_argument("--allow-corpus-change", action="store_true", help="Allow --resume on a different corpus (Stage 2 cooldown) using saved tokenizer.")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--adam-lr", type=float, default=None)
    ap.add_argument("--max-docs", type=int, default=None, help="Limit training docs (keeping held-out val split) for memorization/overfit runs.")
    ap.add_argument("--save-every", type=int, default=None, help="Save checkpoint.pt every N steps (final checkpoint.pt is always saved unless --dry-run).")
    ap.add_argument("--eval-every", type=int, default=None, help="Evaluate held-out val_bpb and log sample generation every N steps.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=Path("dragon_out"))
    ap.add_argument("--prompt", type=str, default="We introduce ")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="Enable CUDA BF16 autocast (default loop runs FP32).")
    ap.add_argument("--metrics-out", type=Path, default=None)
    ap.add_argument("--manifest-out", type=Path, default=None, help="Write reproducible JSON run manifest.")
    args = ap.parse_args(raw_argv)

    tracemalloc.start()
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    preset_name = ckpt["preset"] if ckpt is not None and args.preset == "hatchling" and "--preset" not in raw_argv else args.preset
    cfg = DragonConfig(**ckpt["cfg"]) if ckpt is not None else DragonConfig(**PRESETS[preset_name]["model"])
    tr = dict(PRESETS[preset_name]["train"])

    steps = args.steps if args.steps is not None else tr["steps"]
    stop_at = args.stop_at if args.stop_at is not None else steps
    if stop_at < 1 or stop_at > steps:
        raise SystemExit(f"--stop-at ({stop_at}) must be between 1 and --steps ({steps})")
    bs = args.batch_size or tr["batch_size"]
    ga = args.grad_accum or tr["grad_accum"]
    sl = args.seq_len or tr["seq_len"]
    muon_lr = args.muon_lr if args.muon_lr is not None else tr["muon_lr"]
    adam_lr = args.adam_lr if args.adam_lr is not None else tr["adam_lr"]
    warmup = min(tr["warmup"], max(1, steps // 10))
    eval_every = args.eval_every if args.eval_every is not None else max(1, steps // 4)
    assert sl <= cfg.max_seq_len

    device = select_device()
    use_bf16 = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    active_precision = "bf16" if use_bf16 else "fp32"
    corpus_sha256 = _sha256_file(args.corpus)

    if ckpt is not None:
        if stop_at < int(ckpt["step"]):
            raise SystemExit(f"--stop-at ({stop_at}) cannot be less than checkpoint step ({ckpt['step']})")
        if ckpt.get("optimizer_kind") and ckpt["optimizer_kind"] != args.optimizer:
            raise SystemExit(f"Checkpoint optimizer ({ckpt['optimizer_kind']}) != --optimizer ({args.optimizer})")
        same_corpus = ckpt.get("corpus_sha256") == corpus_sha256
        if not same_corpus and not args.allow_corpus_change:
            raise SystemExit(
                "Corpus changed since checkpoint; pass --allow-corpus-change to resume Stage 2 on a new corpus."
            )
        if not same_corpus:
            print(f"Resuming Stage 2 on new corpus ({args.corpus.name}) via --allow-corpus-change using saved tokenizer.")

    torch.manual_seed(args.seed)
    model = Dragon(cfg).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    pc = model.param_counts()
    vram = estimate_vram_gb(model, bs, sl, args.optimizer, precision=active_precision)
    vram_bf16 = vram if active_precision == "bf16" else estimate_vram_gb(model, bs, sl, args.optimizer, precision="bf16")

    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "active_precision": active_precision,
    }
    train_config = {
        "optimizer": args.optimizer,
        "batch_size": bs,
        "grad_accum": ga,
        "seq_len": sl,
        "tokens_per_step": bs * ga * sl,
        "steps": steps,
        "stop_at": stop_at,
        "warmup": warmup,
        "muon_lr": muon_lr,
        "adam_lr": adam_lr,
        "wd": tr["wd"],
        "max_docs": args.max_docs,
        "eval_every": eval_every,
        "save_every": args.save_every,
        "dry_run": args.dry_run,
        "resumed_from": _sanitize_arg(str(args.resume)) if args.resume else None,
        "allow_corpus_change": args.allow_corpus_change,
    }
    sanitized_cmd = ["scripts/dragon_train.py", *(_sanitize_arg(a) for a in raw_argv)]
    git_commit = _git_commit()
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print("=" * 74)
    print(f"DRAGON PRETRAIN | preset={preset_name} | opt={args.optimizer.upper()} | device={device} | precision={active_precision.upper()}")
    print(f"Params: {pc['total']:,} ({pc['total']/1e6:.2f}M) | Muon 2D: {pc['muon_2d']:,} | AdamW: {pc['adam_1d_and_emb']:,}")
    print(f"Arch:   L={cfg.n_layer} d={cfg.d_model} d_ff={cfg.d_ff} GQA={cfg.n_q}/{cfg.n_kv} V={cfg.vocab_size} S={sl} ckpt={cfg.grad_checkpoint} chunkCE={cfg.ce_chunk_size}")
    print(f"8GB VRAM Budget ({active_precision.upper()} active loop, B={bs}x{ga}={bs*ga*sl:,} tok/step):")
    print(f"  weights={vram['weights_gb']:.2f}G grads={vram['grads_gb']:.2f}G master={vram['fp32_master_gb']:.2f}G opt={vram['optimizer_states_gb']:.2f}G act={vram['activations_gb']:.2f}G logits={vram['logits_ce_gb']:.2f}G overhead={vram['runtime_overhead_gb']:.2f}G => TOTAL={vram['total_est_gb']:.2f}G/8.00G ({vram['headroom_gb']:+.2f}G)")
    if active_precision != "bf16":
        print(f"  (Ref BF16+FP32 master on CUDA --bf16: act={vram_bf16['activations_gb']:.2f}G => TOTAL={vram_bf16['total_est_gb']:.2f}G/8.00G ({vram_bf16['headroom_gb']:+.2f}G))")
    print("=" * 74)
    if args.dry_run:
        mem = measure_peak_memory(device)
        if args.metrics_out:
            args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
            args.metrics_out.write_text(json.dumps({"preset": preset_name, "optimizer": args.optimizer, "precision": active_precision, "params": pc, "vram_budget": vram, "vram_budget_bf16_ref": vram_bf16}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.manifest_out:
            manifest = {
                "schema_version": "1.0",
                "command": sanitized_cmd,
                "git_commit": git_commit,
                "timestamp_utc": ts_utc,
                "environment": env_info,
                "seed": args.seed,
                "preset": preset_name,
                "model_config": asdict(cfg),
                "train_config": train_config,
                "param_counts": pc,
                "corpus_sha256": corpus_sha256,
                "tokenizer_sha256": None,
                "shard_stats": None,
                "vram_estimate_active": vram,
                "vram_estimate_bf16": vram_bf16,
                "peak_memory": mem,
                "history": [],
                "samples": [],
                "final_metrics": {
                    "dry_run": True,
                    "fits_8gb_active": vram["headroom_gb"] >= 0,
                    "fits_8gb_bf16": vram_bf16["headroom_gb"] >= 0,
                },
            }
            args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
            args.manifest_out.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0

    saved_tok = ByteBPETokenizer([tuple(p) for p in ckpt["tokenizer_merges"]]) if ckpt is not None else None
    tok, train_ids, val_ids, shard_stats = prepare_shards(
        args.corpus, args.out_dir, cfg.vocab_size, args.seed, max_docs=args.max_docs, tokenizer=saved_tok
    )
    tokenizer_sha256 = _sha256_file(args.out_dir / "tokenizer.json")
    byte_lens = tok.byte_lengths(cfg.vocab_size)
    print(f"Shards: train={shard_stats['train_tokens']:,} tok ({shard_stats['train_bytes_per_token']:.2f} B/tok) | val={shard_stats['val_tokens']:,} tok ({shard_stats['val_bytes_per_token']:.2f} B/tok) | BPE={shard_stats['trained_vocab']}/{cfg.vocab_size} ({shard_stats['bpe_train_sec']:.2f}s)")

    if len(train_ids) <= sl:
        raise SystemExit(f"train_tokens ({len(train_ids)}) must exceed seq_len ({sl}); reduce --seq-len or increase --max-docs.")

    opt = build_optimizer(model, args.optimizer, adam_lr, muon_lr, tr["wd"])
    rng = np.random.default_rng(args.seed)
    start_step = 0
    history: list[dict] = []
    samples: list[dict] = []
    train_losses: list[float] = []

    if ckpt is not None:
        opt.load_state_dict(ckpt["optimizer"])
        opt.set_base_lrs(
            muon_lr=args.muon_lr if args.muon_lr is not None else None,
            adam_lr=args.adam_lr if args.adam_lr is not None else None,
        )
        start_step = int(ckpt["step"])
        rng.bit_generator.state = ckpt["rng_np"]
        torch.random.set_rng_state(ckpt["rng_torch"].cpu())
        history = list(ckpt.get("history", []))
        samples = list(ckpt.get("samples", []))
        train_losses = list(ckpt.get("train_losses", []))
        print(f"Resumed from step {start_step}/{steps} (target stop_at={stop_at})")

    t0 = time.perf_counter()
    if start_step == 0:
        val_ce0, val_bpb0 = evaluate_val(model, val_ids, byte_lens, sl, device)
        print(f"step    0/{steps} | val_ce {val_ce0:.4f} | val_bpb {val_bpb0:.4f}")
        history.append({
            "step": 0,
            "train_loss": None,
            "val_loss": _round_finite(val_ce0, 4),
            "val_bpb": _round_finite(val_bpb0, 4),
            "lr_mult": 0.0,
            "elapsed_s": 0.0,
        })
        samples.append({
            "step": 0,
            "prompt": args.prompt,
            "text": _generate_sample(model, tok, args.prompt, device, seed=args.seed),
        })
    else:
        val_ce0 = history[0]["val_loss"] if history else float("nan")
        val_bpb0 = history[0]["val_bpb"] if history else float("nan")

    peak_mps_mb, peak_mps_driver_mb = 0.0, 0.0
    nonfinite_steps = 0
    ckpt_path = args.out_dir / "checkpoint.pt"

    def _record_mps_peak() -> None:
        nonlocal peak_mps_mb, peak_mps_driver_mb
        if device.type == "mps":
            cur_mb, drv_mb = _sample_mps_mb()
            peak_mps_mb = max(peak_mps_mb, cur_mb)
            peak_mps_driver_mb = max(peak_mps_driver_mb, drv_mb)

    def _build_ckpt_payload(step_done: int) -> dict:
        return {
            "schema_version": "1.0",
            "preset": preset_name,
            "optimizer_kind": args.optimizer,
            "cfg": asdict(cfg),
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step_done,
            "total_steps": steps,
            "seed": args.seed,
            "corpus_path": str(args.corpus.resolve()),
            "corpus_sha256": corpus_sha256,
            "tokenizer_merges": tok.merges,
            "tokenizer_sha256": tokenizer_sha256,
            "rng_np": rng.bit_generator.state,
            "rng_torch": torch.random.get_rng_state(),
            "history": history,
            "samples": samples,
            "train_losses": train_losses,
        }

    for step in range(start_step, stop_at):
        mult = wsd_lr_mult(step, steps, warmup)
        opt.set_lr_mult(mult)
        opt.zero_grad()
        loss_val = 0.0
        for _ in range(ga):
            starts = rng.integers(0, len(train_ids) - sl, size=bs)
            buf = torch.as_tensor(np.stack([train_ids[s : s + sl + 1] for s in starts]).astype(np.int64, copy=False), device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, loss = model(buf[:, :-1].contiguous(), buf[:, 1:].contiguous())
            _record_mps_peak()
            (loss / ga).backward()
            _record_mps_peak()
            loss_val += loss.item() / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "mps":
            torch.mps.synchronize()
            _record_mps_peak()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        if not math.isfinite(loss_val):
            nonfinite_steps += 1
        train_losses.append(loss_val)

        step_num = step + 1
        is_eval = (step_num == 1 and start_step == 0) or (step_num % eval_every == 0) or (step_num == stop_at)
        if is_eval:
            vce, vbpb = evaluate_val(model, val_ids, byte_lens, sl, device)
            el_s = time.perf_counter() - t0
            history.append({
                "step": step_num,
                "train_loss": _round_finite(loss_val, 4),
                "val_loss": _round_finite(vce, 4),
                "val_bpb": _round_finite(vbpb, 4),
                "lr_mult": round(mult, 4),
                "elapsed_s": round(el_s, 3),
            })
            steps_this_run = step_num - start_step
            tok_s = steps_this_run * bs * ga * sl / max(1e-6, el_s)
            print(f"step {step_num:4d}/{steps} | train_ce {loss_val:.4f} | val_ce {vce:.4f} | val_bpb {vbpb:.4f} | lr_x {mult:.3f} | {tok_s:,.0f} tok/s")
            if (step_num % eval_every == 0) or (step_num == stop_at):
                samples.append({
                    "step": step_num,
                    "prompt": args.prompt,
                    "text": _generate_sample(model, tok, args.prompt, device, seed=args.seed + step_num),
                })

        if args.save_every and (step_num % args.save_every == 0) and step_num < stop_at:
            save_checkpoint(ckpt_path, _build_ckpt_payload(step_num))

    elapsed = time.perf_counter() - t0
    save_checkpoint(ckpt_path, _build_ckpt_payload(stop_at))

    final_sample = samples[-1]["text"] if samples else _generate_sample(model, tok, args.prompt, device, seed=args.seed + stop_at)
    mem = measure_peak_memory(device)
    if device.type == "mps":
        mem["mps_peak_mb"] = round(peak_mps_mb, 2)
        mem["mps_driver_peak_mb"] = round(peak_mps_driver_mb, 2)
        mem["mps_peak_note"] = "max sampled across forward, backward, and optimizer step (MPS has no hardware watermark)"
    print("-" * 74)
    print(f"Done in {elapsed:.2f}s | ckpt: {ckpt_path.name} ({ckpt_path.stat().st_size/1e6:.1f} MB) | mem: {mem}")
    print(f"Sample ({args.prompt!r}):\n{final_sample}")
    print("-" * 74)

    finite_tr = [x for x in train_losses if math.isfinite(x)]
    finite_vce = [h["val_loss"] for h in history if h["val_loss"] is not None]
    finite_vbpb = [h["val_bpb"] for h in history if h["val_bpb"] is not None]
    steps_run = max(0, stop_at - start_step)
    final_metrics = {
        "steps_completed": stop_at,
        "steps_this_run": steps_run,
        "total_tokens": stop_at * bs * ga * sl,
        "elapsed_s": round(elapsed, 3),
        "avg_tokens_per_sec": round((steps_run * bs * ga * sl) / max(1e-6, elapsed), 1) if steps_run > 0 else 0.0,
        "train_loss_start": _round_finite(train_losses[0], 4) if train_losses else None,
        "train_loss_end": _round_finite(train_losses[-1], 4) if train_losses else None,
        "train_loss_min": _round_finite(min(finite_tr), 4) if finite_tr else None,
        "val_loss_start": history[0]["val_loss"] if history else None,
        "val_loss_end": history[-1]["val_loss"] if history else None,
        "val_loss_min": min(finite_vce) if finite_vce else None,
        "val_bpb_start": history[0]["val_bpb"] if history else None,
        "val_bpb_end": history[-1]["val_bpb"] if history else None,
        "val_bpb_min": min(finite_vbpb) if finite_vbpb else None,
        "nonfinite_steps": nonfinite_steps,
        "checkpoint_mb": round(ckpt_path.stat().st_size / 1e6, 2),
    }

    if args.manifest_out:
        manifest = {
            "schema_version": "1.0",
            "command": sanitized_cmd,
            "git_commit": git_commit,
            "timestamp_utc": ts_utc,
            "environment": env_info,
            "seed": args.seed,
            "preset": preset_name,
            "model_config": asdict(cfg),
            "train_config": train_config,
            "param_counts": pc,
            "corpus_sha256": corpus_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "shard_stats": shard_stats,
            "vram_estimate_active": vram,
            "vram_estimate_bf16": vram_bf16,
            "peak_memory": mem,
            "history": history,
            "samples": samples,
            "final_metrics": final_metrics,
        }
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.metrics_out:
        val_history = [{"step": h["step"], "val_ce": h["val_loss"], "val_bpb": h["val_bpb"]} for h in history]
        report = {
            "preset": preset_name, "optimizer": args.optimizer, "device": str(device), "precision": active_precision, "steps": stop_at,
            "seq_len": sl, "batch_size": bs, "grad_accum": ga, "tokens_per_step": bs * ga * sl,
            "elapsed_sec": round(elapsed, 2), "params": pc, "vram_budget": vram, "vram_budget_bf16_ref": vram_bf16, "shards": shard_stats,
            "train_ce_start": final_metrics["train_loss_start"], "train_ce_end": final_metrics["train_loss_end"],
            "val_ce_start": _round_finite(val_ce0, 4), "val_ce_end": final_metrics["val_loss_end"],
            "val_bpb_start": _round_finite(val_bpb0, 4), "val_bpb_end": final_metrics["val_bpb_end"],
            "val_history": val_history, "memory": mem, "checkpoint_mb": final_metrics["checkpoint_mb"],
            "sample": final_sample,
        }
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
