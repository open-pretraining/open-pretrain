"""
Modern 2026-spec Causal Language Model in clean, hackable PyTorch.

Architecture defaults synthesize the consensus from Llama 3, OLMo 2/3, Qwen3,
Gemma 3, and DeepSeek-V3:
  - Pre-Norm with RMSNorm (arXiv:1910.07467)
  - Rotary Position Embeddings / RoPE (arXiv:2104.09864)
  - Grouped-Query Attention / GQA (arXiv:2305.13245)
  - QK-Norm for attention logit stability (arXiv:2302.05442, OLMo 2/3, Qwen3)
  - SwiGLU gated feed-forward blocks (arXiv:2002.05202)
  - FlashAttention via PyTorch scaled_dot_product_attention
  - Optional Multi-Token Prediction / MTP head (arXiv:2404.19737, DeepSeek-V3)
  - Exact parameter breakdown and estimated training FLOPs per token
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int = 50_304          # Padded multiple of 64 for tensor-core efficiency
    n_layer: int = 12
    n_head: int = 12                  # Query heads
    n_kv_head: int = 4                # GQA key/value heads (n_head % n_kv_head == 0)
    d_model: int = 768
    d_ff: int = 2048                  # SwiGLU hidden width (~8/3 * d_model, rounded to 64)
    max_seq_len: int = 2048
    rope_theta: float = 500_000.0     # Llama 3 / Qwen3 style high base frequency
    norm_eps: float = 1e-6
    qk_norm: bool = True              # Stabilizes attention logits at scale
    tie_embeddings: bool = True       # Tie token embedding & LM head (saves params at <2B)
    mtp_depth: int = 0                # 0 = standard next-token; >=1 adds MTP prediction heads
    mtp_loss_weight: float = 0.2
    z_loss_weight: float = 1e-4       # Router/logit z-loss (PaLM / OLMo 2 stability trick)

    def __post_init__(self) -> None:
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 500_000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.size(2)
    cos_t = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin_t = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos_t - x2 * sin_t
    out2 = x1 * sin_t + x2 * cos_t
    return torch.stack((out1, out2), dim=-1).flatten(-2).type_as(x)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_head // cfg.n_kv_head

        self.wq = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else nn.Identity()

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.wo(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class OpenLLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # Optional lightweight Multi-Token Prediction projection heads (t+2, t+3, ...)
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.d_model, bias=False) for _ in range(cfg.mtp_depth)]
        )

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}")

        x = self.tok_emb(idx)
        cos, sin = self.rope_cos, self.rope_sin
        for block in self.blocks:
            x = block(x, cos, sin)
        h = self.final_norm(x)
        logits = self.lm_head(h)

        if targets is None:
            return logits, None

        ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        loss = ce_loss

        # Auxiliary logit z-loss prevents softmax logit drift at scale
        if self.cfg.z_loss_weight > 0.0:
            log_z = torch.logsumexp(logits.float(), dim=-1)
            loss = loss + self.cfg.z_loss_weight * (log_z.pow(2).mean())

        # Optional Multi-Token Prediction (predicting targets shifted by +k)
        if self.cfg.mtp_depth > 0 and T > self.cfg.mtp_depth:
            mtp_total = torch.zeros((), device=logits.device, dtype=loss.dtype)
            for k, proj in enumerate(self.mtp_projs, start=1):
                if T <= k:
                    break
                h_k = proj(h[:, :-k, :])
                logits_k = self.lm_head(h_k)
                targets_k = targets[:, k:]
                mtp_total = mtp_total + F.cross_entropy(
                    logits_k.reshape(-1, logits_k.size(-1)), targets_k.reshape(-1)
                )
            loss = loss + self.cfg.mtp_loss_weight * (mtp_total / len(self.mtp_projs))

        return logits, loss

    def parameter_breakdown(self) -> dict[str, int]:
        """Exact parameter count split by architectural component."""
        emb = self.tok_emb.weight.numel()
        lm_head = 0 if self.cfg.tie_embeddings else self.lm_head.weight.numel()
        attn = sum(p.numel() for b in self.blocks for p in b.attn.parameters())
        mlp = sum(p.numel() for b in self.blocks for p in b.mlp.parameters())
        norms = sum(
            p.numel()
            for m in [*(b.attn_norm for b in self.blocks), *(b.mlp_norm for b in self.blocks), self.final_norm]
            for p in m.parameters()
        )
        mtp = sum(p.numel() for p in self.mtp_projs.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total,
            "non_embedding": total - emb,
            "embeddings": emb + lm_head,
            "attention": attn,
            "mlp": mlp,
            "norms": norms,
            "mtp": mtp,
        }

    def flops_per_token(self, seq_len: int) -> int:
        """Estimate training matmuls, counting each output projection even when tied."""
        stats = self.parameter_breakdown()
        # The input lookup is cheap. The output projection runs once per prediction.
        head = self.lm_head.weight.numel()
        linear = stats["mlp"] + stats["attention"] + head
        if self.cfg.qk_norm:
            linear -= 2 * self.cfg.head_dim * self.cfg.n_layer
        auxiliary = 0
        if self.cfg.mtp_depth < seq_len:
            for k, proj in enumerate(self.mtp_projs, 1):
                auxiliary += (seq_len - k) * (proj.weight.numel() + head)
        attention = 12 * self.cfg.n_layer * self.cfg.d_model * seq_len
        return 6 * linear + 6 * auxiliary // seq_len + attention
