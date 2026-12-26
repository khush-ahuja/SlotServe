"""Qwen2 in plain PyTorch, with a KV cache the scheduler can address slot by slot.

Weights load straight from a Hugging Face checkpoint folder. tests/test_model.py checks the logits
against transformers, so everything built on top can assume the maths is right.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        if d.get("model_type") != "qwen2":
            raise ValueError(f"only qwen2 checkpoints are supported, not {d.get('model_type')!r}")
        if d.get("use_sliding_window"):
            raise ValueError("sliding-window attention is not implemented")
        # transformers 5 moved rope_theta into rope_parameters
        rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError(f"RoPE scaling is not implemented: {rope}")
        fields = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if "rope_theta" in rope:
            fields["rope_theta"] = rope["rope_theta"]
        return cls(**fields)


class KVCache:
    """Keys and values for a fixed number of slots, allocated once.

    Each slot holds one request. The last position is free for scratch use, because the final token of a
    request is returned and never read back in. Rows with nothing to do in a batched step write there.
    """

    def __init__(self, cfg: Config, slots: int, max_len: int, device, dtype):
        shape = (cfg.num_hidden_layers, slots, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.slots, self.max_len = slots, max_len
        self.scratch = max_len - 1

    def update(self, layer: int, rows: slice | Tensor, pos: Tensor, k: Tensor, v: Tensor, upto: int):
        """Write k, v (rows, heads, tokens, dim) at `pos`, then return everything up to `upto`."""
        K, V = self.k[layer], self.v[layer]
        if isinstance(rows, slice):  # contiguous slots: a view, no copy
            Kr, Vr = K[rows], V[rows]
            r = torch.arange(Kr.shape[0], device=pos.device)[:, None]
            Kr[r, :, pos] = k.transpose(1, 2)
            Vr[r, :, pos] = v.transpose(1, 2)
            return Kr[:, :, :upto], Vr[:, :, :upto]
        K[rows[:, None], :, pos] = k.transpose(1, 2)
        V[rows[:, None], :, pos] = v.transpose(1, 2)
        return K[:, :, :upto].index_select(0, rows), V[:, :, :upto].index_select(0, rows)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.layer = layer
        self.heads, self.kv_heads, self.dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.heads * self.dim)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim)
        self.o_proj = nn.Linear(self.heads * self.dim, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, mask, cache: KVCache, rows, pos, upto):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.heads, self.dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv_heads, self.dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv_heads, self.dim).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        k, v = cache.update(self.layer, rows, pos, k, v, upto)
        # Grouped-query attention: several query heads share one key/value head. Rather than copy the
        # cached keys once per query head, line the query heads up as extra queries of the shared head.
        rep = self.heads // self.kv_heads
        q = q.reshape(B, self.kv_heads, rep * T, self.dim)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.repeat(1, 1, rep, 1))
        out = out.reshape(B, self.heads, T, self.dim).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, *args):
        x = x + self.self_attn(self.input_layernorm(x), *args)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @property
    def device(self):
        return self.embed_tokens.weight.device

    @property
    def dtype(self):
        return self.embed_tokens.weight.dtype

    def new_cache(self, slots: int, max_len: int) -> KVCache:
        return KVCache(self.cfg, slots, max_len, self.device, self.dtype)

    def forward(self, tokens: Tensor, pos: Tensor, cache: KVCache, rows: slice | Tensor, upto: int,
                last: Tensor | None = None) -> Tensor:
        """Run `tokens` (rows, T) sitting at absolute positions `pos` (rows, T) in the given slots.

        `upto` bounds how much of the cache is read. With `last` (rows,), only that column is turned
        into logits, which is all a prefill needs.
        """
        inv = 1.0 / self.cfg.rope_theta ** (
            torch.arange(0, self.cfg.head_dim, 2, device=pos.device).float() / self.cfg.head_dim)
        angles = (pos[..., None].float() * inv).repeat(1, 1, 2)[:, None]
        x = self.embed_tokens(tokens)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        # A token sees every cache position up to its own. That one rule covers causality, slots of
        # different lengths, padding, and leftovers from rejected guesses or earlier requests, because
        # all of those sit at higher positions and are overwritten before anything can look at them.
        mask = (torch.arange(upto, device=pos.device) <= pos[..., None])[:, None]
        for layer in self.layers:
            x = layer(x, cos, sin, mask, cache, rows, pos, upto)
        if last is not None:
            x = x[torch.arange(x.shape[0], device=x.device), last][:, None]
        return self.lm_head(self.norm(x))

    @classmethod
    def from_state_dict(cls, cfg: Config, state: dict[str, Tensor], device="cpu", dtype=torch.float32):
        state = {k.removeprefix("model."): v for k, v in state.items()}
        if cfg.tie_word_embeddings:
            state["lm_head.weight"] = state["embed_tokens.weight"]
        with torch.device("meta"):
            model = cls(cfg)
        model.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in state.items()}, assign=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model.eval().requires_grad_(False)

    @classmethod
    def from_folder(cls, path: str | Path, device="cpu", dtype=torch.float32) -> Qwen2:
        from safetensors.torch import load_file

        path = Path(path)
        cfg = Config.from_dict(json.loads((path / "config.json").read_text()))
        state: dict[str, Tensor] = {}
        for f in sorted(path.glob("*.safetensors")):
            state |= load_file(f)
        if not state:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        return cls.from_state_dict(cfg, state, device, dtype)
