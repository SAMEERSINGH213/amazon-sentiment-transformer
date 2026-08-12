"""
Model architecture: RMSNorm + Multi-Head Latent Attention (MLA) Transformer
classifier. This mirrors the architecture used in training exactly, so
checkpoints load cleanly for inference.
"""

import math
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm — no mean-centering, no bias (LLaMA/DeepSeek style)."""

    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class MultiHeadLatentAttention(nn.Module):
    """
    Multi-Head Latent Attention (DeepSeek-V2 style).
    K/V are compressed into a shared low-rank latent vector, then
    up-projected per-head. Q is also low-rank compressed for consistency.
    Reduces effective KV parameter/compute footprint vs standard MHA.
    """

    def __init__(self, d_model, num_heads, latent_dim=None, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.latent_dim = latent_dim if latent_dim is not None else d_model // 4

        self.q_down = nn.Linear(d_model, self.latent_dim, bias=False)
        self.q_up = nn.Linear(self.latent_dim, d_model, bias=False)

        self.kv_down = nn.Linear(d_model, self.latent_dim, bias=False)
        self.k_up = nn.Linear(self.latent_dim, d_model, bias=False)
        self.v_up = nn.Linear(self.latent_dim, d_model, bias=False)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, _ = x.shape

        q_latent = self.q_down(x)
        q = self.q_up(q_latent)
        q = q.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        kv_latent = self.kv_down(x)
        k = self.k_up(kv_latent)
        v = self.v_up(kv_latent)

        k = k.view(B, T, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, latent_dim=None, dropout=0.1):
        super().__init__()
        self.mla = MultiHeadLatentAttention(d_model, num_heads, latent_dim, dropout)
        self.norm1 = RMSNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.mla(self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff,
                 num_classes, max_len, latent_dim=None, dropout=0.1):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encode = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, latent_dim, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids, attention_mask=None):
        x = self.token_embed(input_ids)
        x = self.pos_encode(x)
        x = self.dropout(x)

        mask = None
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)

        for layer in self.layers:
            x = layer(x, mask)

        x = self.final_norm(x)
        pooled = x.mean(dim=1)
        return self.classifier(pooled)
