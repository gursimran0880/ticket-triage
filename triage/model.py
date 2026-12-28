"""GPT-2 written from scratch in PyTorch, plus a classification head.

The architecture follows the GPT-2 paper; the learning path was chapters 2-6 of
Sebastian Raschka's "LLMs-from-scratch". The code here is our own.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 50257
    context_length: int = 1024
    width: int = 768
    heads: int = 12
    layers: int = 12
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """Multi-head attention in which a token only sees itself and earlier tokens."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError("width must be divisible by heads")
        self.heads = cfg.heads
        self.head_width = cfg.width // cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.out = nn.Linear(cfg.width, cfg.width)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.out_drop = nn.Dropout(cfg.dropout)
        future = torch.ones(cfg.context_length, cfg.context_length, dtype=torch.bool).triu(1)
        self.register_buffer("future", future, persistent=False)

    def forward(self, x):
        batch, steps, width = x.shape
        # (batch, steps, 3*width) -> three tensors of (batch, heads, steps, head_width)
        q, k, v = (
            part.reshape(batch, steps, self.heads, self.head_width).transpose(1, 2)
            for part in self.qkv(x).split(width, dim=-1)
        )
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_width)
        scores = scores.masked_fill(self.future[:steps, :steps], float("-inf"))
        weights = self.attn_drop(scores.softmax(dim=-1))
        mixed = (weights @ v).transpose(1, 2).reshape(batch, steps, width)
        return self.out_drop(self.out(mixed))


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.expand = nn.Linear(cfg.width, 4 * cfg.width)
        # GPT-2 was trained with the tanh approximation, not exact GELU.
        self.act = nn.GELU(approximate="tanh")
        self.shrink = nn.Linear(4 * cfg.width, cfg.width)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.shrink(self.act(self.expand(x))))


class Block(nn.Module):
    """Pre-norm transformer block: normalise, transform, add back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.ff = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class GPT(nn.Module):
    """The transformer body, with next-token logits through the tied embedding."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tokens = nn.Embedding(cfg.vocab_size, cfg.width)
        self.positions = nn.Embedding(cfg.context_length, cfg.width)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)

    def hidden(self, ids):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.drop(self.tokens(ids) + self.positions(positions))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, ids):
        return self.hidden(ids) @ self.tokens.weight.T


class TicketClassifier(nn.Module):
    """Classify from the last real token, the only one that has read the whole message.

    Batches are padded on the right. Attention is causal, so the last real token
    never sees the padding and no padding mask is needed.
    """

    def __init__(self, gpt: GPT, classes: int):
        super().__init__()
        self.gpt = gpt
        self.head = nn.Linear(gpt.cfg.width, classes)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids, last):
        hidden = self.gpt.hidden(ids)
        return self.head(hidden[torch.arange(ids.shape[0], device=ids.device), last])


def load_gpt2_weights(gpt: GPT, tensors: dict) -> GPT:
    """Copy OpenAI's published GPT-2 tensors into our module names.

    The original stores linear weights as (in, out); nn.Linear wants (out, in).
    A shorter context_length than 1024 keeps the first positions only.
    """
    mapped = {
        "tokens.weight": tensors["wte.weight"],
        "positions.weight": tensors["wpe.weight"][: gpt.cfg.context_length],
        "norm.weight": tensors["ln_f.weight"],
        "norm.bias": tensors["ln_f.bias"],
    }
    linears = {
        "attn.qkv": "attn.c_attn",
        "attn.out": "attn.c_proj",
        "ff.expand": "mlp.c_fc",
        "ff.shrink": "mlp.c_proj",
    }
    for i in range(gpt.cfg.layers):
        for ours, theirs in (("norm1", "ln_1"), ("norm2", "ln_2")):
            for kind in ("weight", "bias"):
                mapped[f"blocks.{i}.{ours}.{kind}"] = tensors[f"h.{i}.{theirs}.{kind}"]
        for ours, theirs in linears.items():
            mapped[f"blocks.{i}.{ours}.weight"] = tensors[f"h.{i}.{theirs}.weight"].T
            mapped[f"blocks.{i}.{ours}.bias"] = tensors[f"h.{i}.{theirs}.bias"]
    gpt.load_state_dict(mapped, strict=True)
    return gpt


def pretrained_gpt2(path, context_length=1024, dropout=0.1) -> GPT:
    from safetensors.torch import load_file

    gpt = GPT(GPTConfig(context_length=context_length, dropout=dropout))
    return load_gpt2_weights(gpt, load_file(path))
