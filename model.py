"""The transformer of Shai et al. (2024), Appendix A.6. By default: 4 layers, d_model 64, one attention head of
dimension 8, ReLU MLPs of width 256, pre-LayerNorm, causal attention, no dropout.
By default the queries and keys use rotary position embeddings (Su et al. 2021). The learned absolute embedding
comparison uses rope=False. The network reads a beginning-of-sequence (BOS) token, an extra row of the embedding, followed by the
tokens, so that its outputs predict every token of a sequence, including the first."""
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocab: int = 2
    context: int = 32
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 1
    d_head: int = 8
    d_mlp: int = 256
    rope: bool = True
    bias: bool = True
    layernorm: bool = True
    mlp: bool = True
    linear_attention: bool = False


def rotary(x: torch.Tensor, base: float = 10_000.0, *, positions=None) -> torch.Tensor:
    """Rotary position embedding of queries or keys (batch, heads, length, d_head): the two halves of each vector are
    rotated as pairs of coordinates by angles position * base^(-i / (d_head / 2)), i = 0, ..., d_head / 2 - 1."""
    half = x.shape[-1] // 2
    frequencies = base ** (-torch.arange(half, device=x.device, dtype=torch.promote_types(x.dtype, torch.float32)) / half)
    if positions is None:
        positions = torch.arange(x.shape[-2], device=x.device)
    angles = torch.as_tensor(positions, device=x.device)[..., None] * frequencies
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_heads, self.d_head, self.rope = cfg.n_heads, cfg.d_head, cfg.rope
        self.linear_attention = cfg.linear_attention
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.n_heads * cfg.d_head)
        self.out = nn.Linear(cfg.n_heads * cfg.d_head, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_mlp), nn.ReLU(), nn.Linear(cfg.d_mlp, cfg.d_model))

    def forward(self, x: torch.Tensor, *, positions=None, cache=None):
        """Full or cached execution, returning residuals, probe inputs and (K, V).

        Cache tensors have shape (batch, heads, positions, d_head). Keys already
        include RoPE. Cache length determines positions unless supplied explicitly;
        gradients through written keys and values are preserved.
        """
        normalized = self.ln1(x)
        batch, length, _ = x.shape
        past = 0 if cache is None else cache[0].shape[-2]
        if positions is None:
            positions = torch.arange(past, past+length, device=x.device)
        q, k, v = self.qkv(normalized).view(batch, length, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        if self.rope:
            q, k = rotary(q, positions=positions), rotary(k, positions=positions)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        mask = None
        if past or self.linear_attention:
            mask = torch.arange(past+length, device=x.device)[None] <= past+torch.arange(length, device=x.device)[:, None]
        if self.linear_attention:
            # Plain signed dot-product attention, scaled by the number of visible keys.
            count = torch.arange(past + 1, past + length + 1, dtype=q.dtype, device=x.device)
            weights = mask * (self.d_head * count).rsqrt()[:, None]
            attention = ((q @ k.transpose(-2, -1)) * weights) @ v
        else:
            attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        x = x+self.out(attention.transpose(1, 2).reshape(batch, length, -1))
        if self.mlp is not None:
            x = x+self.mlp(self.ln2(x))
        return x, normalized, (k, v)


class Transformer(nn.Module):
    def __init__(self, cfg: Config, init_std: float = 0.1):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab + 1, cfg.d_model)  # token cfg.vocab is BOS
        self.pos_embed = None if cfg.rope else nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.unembed = nn.Linear(cfg.d_model, cfg.vocab)
        for module in self.modules():  # every weight matrix ~ N(0, init_std^2); biases 0; LayerNorm 1 and 0
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=init_std)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

        # Ablate after initialization so that retained tensors match the full model at the same seed.
        if not cfg.bias:
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.LayerNorm)):
                    module.register_parameter("bias", None)
        if not cfg.layernorm:
            self.ln_final = nn.Identity()
            for block in self.blocks:
                block.ln1 = nn.Identity()
                block.ln2 = nn.Identity()
        if not cfg.mlp:
            for block in self.blocks:
                block.ln2 = None
                block.mlp = None

    def forward(self, tokens: torch.Tensor, features: bool | Literal["sources"] = False):
        """Logits (batch, length, vocab): position n predicts tokens[:, n] from tokens[:, :n]. The network reads BOS
        followed by tokens[:, :-1], so position n has seen n tokens and the last token is only a target. With
        features=True, also the probe features (batch, length, (n_layers + 1) d_model): the residual stream at every
        layer as the network reads it: the input to each attention block's QKV projection and the input to the
        unembedding. These are normalized residuals when LayerNorm is enabled and raw residuals otherwise.
        With features="sources", return logits and a dictionary that also exposes the final block output
        before the final LayerNorm and, when present, the result of that LayerNorm."""
        inputs = torch.cat([torch.full_like(tokens[:, :1], self.cfg.vocab), tokens[:, :-1]], 1)
        x = self.embed(inputs)
        if self.pos_embed is not None:
            x = x + self.pos_embed(torch.arange(tokens.shape[1], device=tokens.device))
        normalized = []
        for block in self.blocks:
            x, block_input, _ = block(x)
            normalized.append(block_input)
        final = self.ln_final(x)
        logits = self.unembed(final)
        if not features:
            return logits
        all_layers = torch.cat(normalized + [final], -1)
        if features == "sources":
            sources = {"all_layers": all_layers, "last_layer": x}
            if self.cfg.layernorm:
                sources["after_ln"] = final
            return logits, sources
        return logits, all_layers


def untrained(cfg: Config, init_std: float, seed: int, *, attention_init_std: float | None = None) -> Transformer:
    """Regenerate the initial network, optionally rescaling the attention projections."""
    torch.manual_seed(seed)
    model = Transformer(cfg, init_std)
    if attention_init_std is not None and attention_init_std != init_std:
        scale = attention_init_std / init_std
        with torch.no_grad():
            for block in model.blocks:
                block.qkv.weight.mul_(scale)
                block.out.weight.mul_(scale)
    return model
