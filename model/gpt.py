"""nanoGPT-style decoder. forward() returns hidden states; logits() is separate so the latent
heads and the NTP loss can share one trunk pass. UNTESTED until Gate 0 passes."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# name: (n_layer, d_model, n_head), see CLAUDE.md section 5
SIZES = {"S": (6, 512, 8), "M": (10, 640, 10), "L": (12, 768, 12)}


@dataclass
class GPTConfig:
    vocab_size: int = 50304  # GPT-2 vocabulary (50257) padded to a multiple of 64
    block_size: int = 1024
    n_layer: int = 6
    d_model: int = 512
    n_head: int = 8


def config_for(size, vocab_size=50304, block_size=1024):
    n_layer, d_model, n_head = SIZES[size]
    return GPTConfig(vocab_size, block_size, n_layer, d_model, n_head)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        assert c.d_model % c.n_head == 0
        self.n_head = c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = [a.view(B, T, self.n_head, d // self.n_head).transpose(1, 2) for a in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn = Attention(c)
        self.mlp = nn.Sequential(
            nn.Linear(c.d_model, 4 * c.d_model), nn.GELU(), nn.Linear(4 * c.d_model, c.d_model)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wpe = nn.Embedding(config.block_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.d_model)
        self.apply(self._init)
        for name, p in self.named_parameters():  # scaled init on residual projections
            if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / (2 * config.n_layer) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        """idx: (B, T) token ids -> hidden states (B, T, d) after the final LayerNorm."""
        T = idx.size(1)
        assert T <= self.config.block_size
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def logits(self, h):
        return F.linear(h, self.wte.weight)  # tied with the input embedding

    def ntp_loss(self, h, targets):
        return F.cross_entropy(self.logits(h).flatten(0, 1).float(), targets.flatten())
