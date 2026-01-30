import math
from typing import Optional, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

def _build_sincos_abs_pos_cache(
        seq_len: int,
        dim: int,
        device,
        dtype,
        base: float = 10000.0,
) -> torch.Tensor:
    """
    Return pos_emb: [seq_len, dim] (sin-cos absolute positional encoding).
    dim must be even for standard sin/cos split; if odd, we pad one dim with zeros.
    """
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")

    half = dim // 2
    # inv_freq: [half]
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / max(half, 1)))
    # positions: [seq_len]
    t = torch.arange(seq_len, device=device, dtype=dtype)
    # freqs: [seq_len, half]
    freqs = torch.einsum("i,j->ij", t, inv_freq)

    # pe: [seq_len, 2*half]
    pe = torch.cat([freqs.sin(), freqs.cos()], dim=-1)

    if dim % 2 == 1:
        pe = F.pad(pe, (0, 1), value=0.0)  # [seq_len, dim]

    return pe

class AbsolutePositionalEncoding(nn.Module):
    """
    Absolute positional encoding module with two modes:
      - "sincos": deterministic sin/cos
      - "learned": learned embedding table
    """
    def __init__(
            self,
            dim: int,
            max_len: int = 4096,
            mode: Literal["sincos", "learned"] = "sincos",
            base: float = 10000.0,
            dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.mode = mode
        self.base = base
        self.drop = nn.Dropout(dropout)

        if mode == "learned":
            self.pos_emb = nn.Embedding(max_len, dim)
        elif mode == "sincos":
            self.register_buffer("_dummy", torch.empty(0), persistent=False)
        else:
            raise ValueError(f"Unknown mode={mode}. Use 'sincos' or 'learned'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, S, D]
        return: x + pos: [B, S, D]
        """
        if x.dim() != 3:
            raise ValueError(f"Expected x shape [B,S,D], got {tuple(x.shape)}")
        B, S, D = x.shape
        if D != self.dim:
            raise ValueError(f"Input last dim {D} != pos dim {self.dim}")
        if S > self.max_len:
            raise ValueError(f"seq_len {S} > max_len {self.max_len}")

        if self.mode == "learned":
            pos = torch.arange(S, device=x.device)
            pe = self.pos_emb(pos)  # [S, D]
        else:
            # for stability, build cache in float32 if x is fp16/bf16
            pe_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
            pe = _build_sincos_abs_pos_cache(
                seq_len=S, dim=D, device=x.device, dtype=pe_dtype, base=self.base
            ).to(x.dtype)  # [S, D]
        x = x + pe[None, :, :]  # broadcast batch
        return self.drop(x)

class SDPASelfAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            dropout: float = 0.0,
            bias: bool = False,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim must be divisible by num_heads, got dim={dim}, heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)

        self.dropout = dropout

    def forward(
            self,
            x: torch.Tensor,  # [B, S, D]
            attn_mask: Optional[torch.Tensor] = None,  # [S,S] or [B,1,S,S], bool or float
            is_causal: bool = False,
    ) -> torch.Tensor:
        B, S, D = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # [B, H, S, hd]
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            # attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )  # [B,H,S,hd]

        out = out.transpose(1, 2).contiguous().view(B, S, D)
        out = self.out_proj(out)
        return out

class AbsPETransformerEncoderBlock(nn.Module):
    def __init__(
            self,
            hidden_dim: int,
            num_heads: int,
            mlp_dim: int,
            dropout: float = 0.1,
            attn_dropout: float = 0.1,
            norm_layer=nn.LayerNorm,
            is_causal: bool = False,
    ):
        super().__init__()
        self.is_causal = is_causal

        self.ln1 = norm_layer(hidden_dim)
        self.attn = SDPASelfAttention(hidden_dim, num_heads, dropout=attn_dropout, bias=False)
        self.drop = nn.Dropout(dropout)

        self.ln2 = norm_layer(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(
            self,
            x: torch.Tensor,                       # [B,S,D]
            attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-Norm
        attn_out = self.attn(self.ln1(x), attn_mask=attn_mask, is_causal=self.is_causal)
        x = x + self.drop(attn_out)

        ffn_out = self.ffn(self.ln2(x))
        x = x + self.drop(ffn_out)
        return x

class AbsolutePETransformerEncoder(nn.Module):
    """
    A clean Transformer encoder that uses absolute positional encoding (sin/cos or learned)
    + SDPA self-attention blocks.

    Input:  x [B,S,D]
    Output: x [B,S,D]
    """
    def __init__(
            self,
            hidden_dim: int,
            depth: int,
            num_heads: int,
            mlp_dim: int,
            pos_mode: Literal["sincos", "learned"] = "sincos",
            max_len: int = 4096,
            pos_base: float = 10000.0,
            dropout: float = 0.1,
            attn_dropout: float = 0.1,
            norm_layer=nn.LayerNorm,
            is_causal: bool = False,
            final_norm: bool = True,
    ):
        super().__init__()
        self.pos = AbsolutePositionalEncoding(
            dim=hidden_dim,
            max_len=max_len,
            mode=pos_mode,
            base=pos_base,
            dropout=dropout,
        )

        self.blocks = nn.ModuleList([
            AbsPETransformerEncoderBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                attn_dropout=attn_dropout,
                norm_layer=norm_layer,
                is_causal=is_causal,
            )
            for _ in range(depth)
        ])

        self.norm = norm_layer(hidden_dim) if final_norm else nn.Identity()

    def forward(
            self,
            x: torch.Tensor,                       # [B,S,D]
            attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.pos(x)  # absolute PE applied here

        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)

        return self.norm(x)

class SDPACrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0, bias: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim must be divisible by num_heads, got dim={dim}, heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.out_proj = nn.Linear(dim, dim, bias=bias)

        self.dropout = dropout

    def forward(
            self,
            x_kv: torch.Tensor,                    # [B,S,D]
            x_q: torch.Tensor,                     # [B,S,D]
            attn_mask: Optional[torch.Tensor] = None,
            is_causal: bool = False,
    ) -> torch.Tensor:
        B, S, D = x_q.shape

        q = self.q_proj(x_q)
        k = self.k_proj(x_kv)
        v = self.v_proj(x_kv)

        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            # attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        out = out.transpose(1, 2).contiguous().view(B, S, D)
        out = self.out_proj(out)
        return out


class AbsPECrossEncoderBlock(nn.Module):
    """
    Matches your 'clue provides Q, x provides K/V' style,
    but uses absolute positional encoding (usually added before blocks).
    """
    def __init__(
            self,
            hidden_dim: int,
            num_heads: int,
            mlp_dim: int,
            dropout: float = 0.1,
            attn_dropout: float = 0.1,
            norm_layer=nn.LayerNorm,
            is_causal: bool = False,
    ):
        super().__init__()
        self.is_causal = is_causal

        self.ln_q = norm_layer(hidden_dim)
        self.ln_kv = norm_layer(hidden_dim)

        self.cross_attn = SDPACrossAttention(hidden_dim, num_heads, dropout=attn_dropout, bias=False)
        self.drop = nn.Dropout(dropout)

        self.ln_ffn = norm_layer(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(
            self,
            x: torch.Tensor,                       # [B,S,D]  (updated stream)
            clue: torch.Tensor,                    # [B,S,D]  (query stream)
            attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.ln_q(clue)
        kv = self.ln_kv(x)

        attn_out = self.cross_attn(x_kv=kv, x_q=q, attn_mask=attn_mask, is_causal=self.is_causal)
        x = x + self.drop(attn_out)

        ffn_out = self.ffn(self.ln_ffn(x))
        x = x + self.drop(ffn_out)
        return x