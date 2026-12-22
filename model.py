# معماری GPT (یه Transformer که فقط به عقب نگاه می‌کنه) از صفر با PyTorch
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """هر توکن به توکن‌های قبل از خودش نگاه می‌کنه و اطلاعات جمع می‌کنه."""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        assert n_embd % n_head == 0, "N_EMBD باید به N_HEAD بخش‌پذیر باشه"
        self.n_head = n_head
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        # شکل هر کدوم: (batch, head, time, head_dim)
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        # is_causal=True یعنی مدل نمی‌تونه توکن‌های آینده رو ببینه
        x = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(x.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    """یک لایه‌ی Transformer: اول attention، بعد یه شبکه‌ی ساده."""

    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(n_embd, bias=False)
        self.attn = Attention(n_embd, n_head, dropout)
        self.norm2 = nn.LayerNorm(n_embd, bias=False)
        self.up = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.proj = nn.Linear(4 * n_embd, n_embd, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.proj(F.gelu(self.up(self.norm2(x)))))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(n_embd, n_head, dropout) for _ in range(n_layer))
        self.norm = nn.LayerNorm(n_embd, bias=False)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

        # وزن‌های تصادفی اولیه (هیچ وزن آماده‌ای استفاده نمی‌شه)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * n_layer) if name.endswith("proj.weight") else 0.02
                nn.init.normal_(p, mean=0.0, std=std)
        # ورودی و خروجی از یه جدول مشترک استفاده می‌کنن؛ پارامتر کمتر می‌شه
        self.head.weight = self.tok_emb.weight

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        positions = torch.arange(idx.size(1), device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if targets is None:
            return self.head(x[:, -1])  # موقع تولید متن فقط آخرین جایگاه لازمه
        return F.cross_entropy(self.head(x).flatten(0, 1), targets.flatten())
