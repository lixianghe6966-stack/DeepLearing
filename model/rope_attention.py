# import torch
# import torch.nn.functional as F
# from torch import nn
# from torch import Tensor
#
# from einops.layers.torch import Rearrange, Reduce
#
#
# class RMSNorm(nn.Module):
#     def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine=True):
#         super().__init__()
#         self.eps = eps
#         self.elementwise_affine = elementwise_affine
#         if self.elementwise_affine:
#             self.weight = nn.Parameter(torch.ones(dim))
#         else:
#             self.register_parameter('weight', None)
#
#     def _norm(self, x):
#         return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
#
#     def forward(self, x):
#         output = self._norm(x.float()).type_as(x)
#         if self.weight is not None:
#             output = output * self.weight
#         return output
#
# def rotate_every_two(x):
#     x1 = x[:, :, :, ::2]
#     x2 = x[:, :, :, 1::2]
#     x = torch.stack((-x2, x1), dim=-1)
#     return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')\
#
# def theta_shift(x, sin, cos):
#     return (x * cos) + (rotate_every_two(x) * sin)
#
#
# class RetNetRelPos(nn.Module):
#     def __init__(self, embed_dim, num_heads):
#         super().__init__()
#         angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2))
#         angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
#         decay = torch.log(1 - 2 ** (-5 - torch.arange(num_heads, dtype=torch.float)))
#         self.register_buffer("angle", angle)
#         self.register_buffer("decay", decay)
#         self.num_heads = num_heads
#
#     def forward(self, slen):
#
#         index = torch.arange(slen).to(self.decay)
#         sin = torch.sin(index[:, None] * self.angle[None, :])
#         cos = torch.cos(index[:, None] * self.angle[None, :])
#
#         # 创建因果掩码
#         mask = torch.tril(torch.ones(slen, slen).to(self.decay))
#
#         # 应用衰减因子，确保维度匹配
#         decay_factor = self.decay.exp().view(self.num_heads, 1, 1)  # 形状为 (num_heads, 1, 1)
#         mask = mask.unsqueeze(0)  # 形状为 (1, slen, slen)
#         mask = mask * decay_factor  # 广播到 (num_heads, slen, slen)
#
#         mask = torch.nan_to_num(mask)
#         mask = mask / mask.sum(dim=-1, keepdim=True).sqrt()
#         retention_rel_pos = ((sin, cos), mask)
#         return retention_rel_pos
#
# class Retention(nn.Module):
#     def __init__(self, embed_dim, num_heads, max_len: int = 2048):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.num_heads = num_heads
#         self.head_dim = self.embed_dim // num_heads
#         self.key_dim = self.embed_dim // num_heads
#         self.scaling = self.key_dim ** -0.5
#
#         self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
#         self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
#         self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
#
#         self.l_proj = nn.Parameter(torch.ones(num_heads, max_len, max_len))
#
#         self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
#
#     def forward(self, x, rel_pos):
#         bsz, tgt_len, embed_dim = x.size()
#         (sin, cos), mask = rel_pos
#
#         q = self.q_proj(x)
#         k = self.k_proj(x)
#         v = self.v_proj(x)
#
#         k *= self.scaling
#         q = q.view(bsz, tgt_len, self.num_heads, self.key_dim).transpose(1, 2)
#         k = k.view(bsz, tgt_len, self.num_heads, self.key_dim).transpose(1, 2)
#
#         qr = theta_shift(q, sin, cos)
#         kr = theta_shift(k, sin, cos)
#
#         vr = v.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
#
#         qk_mat = qr @ kr.transpose(-1, -2)  # bsz * m * tgt_len * tgt_len
#         qk_mat = qk_mat * mask
#         # invariant after normalization
#         qk_mat = torch.softmax(qk_mat, -1)
#         l_mat = F.softplus(self.l_proj[:, :tgt_len, :tgt_len].unsqueeze(0), -1)
#         # add fusion
#         qk_mat = qk_mat + l_mat
#         # L1 Norm(row-wise)
#         denom = qk_mat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
#         qk_mat = qk_mat / denom
#
#         output = torch.matmul(qk_mat, vr)
#         output = output.transpose(1, 2)
#
#         output = output.reshape(bsz, tgt_len, self.head_dim * self.num_heads)
#
#         output = self.out_proj(output)
#
#         return output
#
#
# class FeedForwardNetwork(nn.Module):
#     def __init__(self, embed_dim, ffn_dim, activation_fn=F.gelu, dropout=0.5):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.activation_fn = activation_fn
#         self.drop = torch.nn.Dropout(dropout)
#         self.fc1 = nn.Linear(self.embed_dim, ffn_dim)
#         self.fc2 = nn.Linear(ffn_dim, self.embed_dim)
#
#     def forward(self, x: torch.Tensor):
#         x = self.fc1(x)
#         x = self.activation_fn(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         return x
#
#
# class RetBlock(nn.Module):
#     def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.retention_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
#         self.retention = Retention(embed_dim, num_heads)
#         self.final_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
#         self.ffn = FeedForwardNetwork(embed_dim, ffn_dim)
#
#     def forward(self, x: torch.Tensor, retention_rel_pos=None):
#         x = x + self.retention(self.retention_layer_norm(x), retention_rel_pos)
#         x = x + self.ffn(self.final_layer_norm(x))
#         return x
#
#
# class BasicLayer(nn.Module):
#     """ A basic Swin Transformer layer for one stage.
#
#     Args:
#         dim (int): Number of input channels.
#         input_resolution (tuple[int]): Input resolution.
#         depth (int): Number of blocks.
#         num_heads (int): Number of attention heads.
#         window_size (int): Local window size.
#         mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
#         qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
#         qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
#         drop (float, optional): Dropout rate. Default: 0.0
#         attn_drop (float, optional): Attention dropout rate. Default: 0.0
#         drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
#         norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
#         downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
#         fused_window_process (bool, optional): If True, use one kernel to fused window shift & window partition for acceleration, similar for the reversed part. Default: False
#     """
#
#     def __init__(self, embed_dim, depth, num_heads, ffn_dim):
#         super().__init__()
#         self.embed_dim = embed_dim
#         self.depth = depth
#         self.Relpos = RetNetRelPos(embed_dim, num_heads)
#
#         # build blocks
#         self.blocks = nn.ModuleList([RetBlock(embed_dim, num_heads, ffn_dim) for i in range(depth)])
#
#
#     def forward(self, x):
#         b, w, d = x.size()
#         rel_pos = self.Relpos(w)
#         for blk in self.blocks:
#             x = blk(x, retention_rel_pos=rel_pos)
#         return x
#
#
# # rope_attention.py 添加以下内容
# class CMEncoderBlock(nn.Module):
#     """Cross-Modal Encoder Block with RoPE Attention"""
#
#     def __init__(
#         self,
#         num_heads: int,
#         hidden_dim: int,
#         mlp_dim: int,
#         dropout: float,
#         attention_dropout: float,
#         norm_layer: callable = RMSNorm,
#     ):
#         super().__init__()
#         self.num_heads = num_heads
#         self.hidden_dim = hidden_dim
#
#         # Cross-modal attention components
#         self.ln_query = norm_layer(hidden_dim)
#         self.ln_key_value = norm_layer(hidden_dim)
#
#         # Cross-modal retention (attention) mechanism
#         self.cross_retention = Retention(
#             embed_dim=hidden_dim,
#             num_heads=num_heads,
#             max_len=2048  # Adjust based on your sequence length
#         )
#
#         self.dropout = nn.Dropout(dropout)
#
#         # MLP block
#         self.ln_mlp = norm_layer(hidden_dim)
#         self.mlp = FeedForwardNetwork(
#             embed_dim=hidden_dim,
#             ffn_dim=mlp_dim,
#             dropout=attention_dropout
#         )
#
#     def forward(self, input: torch.Tensor, clue: torch.Tensor):
#         """
#         Args:
#             input: main modality tensor [batch_size, seq_len, hidden_dim]
#             clue: cross-modal clue tensor [batch_size, seq_len, hidden_dim]
#         """
#         torch._assert(input.dim() == 3, f"Expected (batch_size, seq_len, hidden_dim) got {input.shape}")
#         torch._assert(clue.dim() == 3, f"Expected clue (batch_size, seq_len, hidden_dim) got {clue.shape}")
#
#         # Cross-modal attention: use clue as query, input as key/value
#         query_norm = self.ln_query(clue)  # [batch_size, seq_len, hidden_dim]
#         key_value_norm = self.ln_key_value(input)  # [batch_size, seq_len, hidden_dim]
#
#         # Generate relative position encoding
#         seq_len = input.size(1)
#         rel_pos = self._get_retention_rel_pos(seq_len)
#
#         # Cross-modal retention
#         attended = self.cross_retention(query_norm, rel_pos)
#         attended = self.dropout(attended)
#
#         # Residual connection with input
#         x = input + attended
#
#         # MLP with residual connection
#         mlp_out = self.mlp(self.ln_mlp(x))
#         output = x + mlp_out
#
#         return output
#
#     def _get_retention_rel_pos(self, seq_len):
#         """Generate relative position encoding for retention mechanism"""
#         # Create a simple relative position encoding
#         # In practice, you might want to use the RetNetRelPos class
#         angle = 1.0 / (10000 ** torch.linspace(0, 1, self.hidden_dim // self.num_heads // 2, device=next(self.parameters()).device))
#         angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
#
#         index = torch.arange(seq_len, device=next(self.parameters()).device)
#         sin = torch.sin(index[:, None] * angle[None, :])
#         cos = torch.cos(index[:, None] * angle[None, :])
#
#         # Create causal mask (optional, depending on your use case)
#         mask = torch.tril(torch.ones(seq_len, seq_len, device=next(self.parameters()).device))
#         mask = mask.unsqueeze(0)  # [1, seq_len, seq_len]
#
#         return (sin, cos), mask
#
#
# class CMTransformerEncoder(nn.Module):
#     """Cross-Modal Transformer Encoder with RoPE Attention"""
#
#     def __init__(
#         self,
#         seq_length: int,
#         num_layers: int,
#         num_heads: int,
#         hidden_dim: int,
#         mlp_dim: int,
#         dropout: float,
#         attention_dropout: float,
#         norm_layer: callable = RMSNorm,
#     ):
#         super().__init__()
#         self.seq_length = seq_length
#         self.hidden_dim = hidden_dim
#
#         # Dropout layers
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#
#         # Stack multiple cross-modal encoder blocks
#         self.layers = nn.ModuleList([
#             CMEncoderBlock(
#                 num_heads=num_heads,
#                 hidden_dim=hidden_dim,
#                 mlp_dim=mlp_dim,
#                 dropout=dropout,
#                 attention_dropout=attention_dropout,
#                 norm_layer=norm_layer,
#             )
#             for _ in range(num_layers)
#         ])
#
#         # Final normalization
#         self.ln = norm_layer(hidden_dim)
#
#         self.projection_head = nn.Sequential(
#             nn.Linear(self.hidden_dim, 64),
#             nn.BatchNorm1d(64),
#             nn.ReLU(inplace=True),
#             nn.Linear(64, 32),
#         )
#
#
#     def forward(self, input: torch.Tensor, clue: torch.Tensor):
#         """
#         Args:
#             input: main modality tensor [batch_size, seq_len, hidden_dim]
#             clue: cross-modal clue tensor [batch_size, seq_len, hidden_dim]
#         """
#         torch._assert(input.dim() == 3, f"Expected (batch_size, seq_len, hidden_dim) got {input.shape}")
#         torch._assert(clue.dim() == 3, f"Expected clue (batch_size, seq_len, hidden_dim) got {clue.shape}")
#
#         # Apply dropout
#         x = self.dropout1(input)
#         c = self.dropout2(clue)
#
#         # Pass through each cross-modal encoder layer
#         for layer in self.layers:
#             x = layer(x, c)
#
#         # Final layer normalization
#         output = self.ln(x)
#
#         h_c = self.projection_head(output.mean(dim=1))
#
#         return output, h_c

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    # x: [..., d]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)

def _build_rope_cache(seq_len: int, head_dim: int, device, dtype, base: float = 10000.0):
    """
    Return cos, sin: [seq_len, head_dim]
    head_dim must be even.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    half = head_dim // 2
    # inv_freq: [half]
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    # positions: [seq_len]
    t = torch.arange(seq_len, device=device, dtype=dtype)
    # freqs: [seq_len, half]
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    # interleave to [seq_len, head_dim]
    emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    return cos, sin

def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x: [B, H, S, D]
    cos/sin: [S, D] (broadcast to B,H)
    """
    cos = cos[None, None, :, :]  # [1,1,S,D]
    sin = sin[None, None, :, :]
    return (x * cos) + (_rotate_half(x) * sin)

class RoPESDPACrossAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            dropout: float = 0.0,
            rope_base: float = 10000.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim must be divisible by num_heads, got dim={dim}, heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE. head_dim={self.head_dim}.")

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.dropout = dropout
        self.rope_base = rope_base

    def forward(
            self,
            x_kv: torch.Tensor,     # input: [B,S,D]  -> provides K,V
            x_q: torch.Tensor,      # clue:  [B,S,D]  -> provides Q
            attn_mask: Optional[torch.Tensor] = None,  # [S,S] or [B,1,S,S] bool/float
            is_causal: bool = False,
    ) -> torch.Tensor:
        B, S, D = x_q.shape
        device = x_q.device
        # RoPE cache should match q dtype for stability (often float32 is safer)
        rope_dtype = torch.float32 if x_q.dtype in (torch.float16, torch.bfloat16) else x_q.dtype
        cos, sin = _build_rope_cache(S, self.head_dim, device=device, dtype=rope_dtype, base=self.rope_base)

        q = self.q_proj(x_q)    # [B,S,D]
        k = self.k_proj(x_kv)   # [B,S,D]
        v = self.v_proj(x_kv)   # [B,S,D]

        # [B,H,S,hd]
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE on Q and K only
        q_rope = _apply_rope(q.to(rope_dtype), cos, sin).to(q.dtype)
        k_rope = _apply_rope(k.to(rope_dtype), cos, sin).to(k.dtype)

        # SDPA: returns [B,H,S,hd]
        # attn_mask can be None. If you pass float mask: add to logits. If bool: True=keep, False=mask.
        out = F.scaled_dot_product_attention(
            q_rope, k_rope, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal
        )

        out = out.transpose(1, 2).contiguous().view(B, S, D)  # [B,S,D]
        out = self.out_proj(out)
        return out

class SDPACrossAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            dropout: float = 0.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim must be divisible by num_heads, got dim={dim}, heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.dropout = float(dropout)

    def forward(
            self,
            x_kv: torch.Tensor,     # [B,S,D] -> K,V
            x_q: torch.Tensor,      # [B,S,D] -> Q
            attn_mask: Optional[torch.Tensor] = None,
            is_causal: bool = False,
    ) -> torch.Tensor:
        B, S, D = x_q.shape
        if x_kv.shape[:2] != (B, S) or x_kv.shape[2] != D:
            raise ValueError(f"x_kv must have shape [B,S,D] matching x_q, got {x_kv.shape} vs {x_q.shape}")

        q = self.q_proj(x_q)    # [B,S,D]
        k = self.k_proj(x_kv)   # [B,S,D]
        v = self.v_proj(x_kv)   # [B,S,D]

        # [B,H,S,hd]
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )  # [B,H,S,hd]

        out = out.transpose(1, 2).contiguous().view(B, S, D)  # [B,S,D]
        out = self.out_proj(out)
        return out

class RoPECrossEncoderBlock(nn.Module):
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

        self.cross_attn = RoPESDPACrossAttention(
            dim=hidden_dim, num_heads=num_heads, dropout=attn_dropout
        )
        self.drop = nn.Dropout(dropout)

        self.ln_ffn = norm_layer(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor, clue: torch.Tensor):
        # x: [B,S,D], clue: [B,S,D]
        q = self.ln_q(clue)
        kv = self.ln_kv(x)

        attn_out = self.cross_attn(x_kv=kv, x_q=q, attn_mask=None, is_causal=self.is_causal)
        x = x + self.drop(attn_out)

        ffn_out = self.ffn(self.ln_ffn(x))
        x = x + self.drop(ffn_out)
        return x

class CrossEncoderBlock(nn.Module):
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

        self.cross_attn = SDPACrossAttention(
            dim=hidden_dim, num_heads=num_heads, dropout=attn_dropout
        )
        self.drop = nn.Dropout(dropout)

        self.ln_ffn = norm_layer(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor, clue: torch.Tensor):
        # x: [B,S,D], clue: [B,S,D]
        q = self.ln_q(clue)
        kv = self.ln_kv(x)

        attn_out = self.cross_attn(x_kv=kv, x_q=q, attn_mask=None, is_causal=self.is_causal)
        x = x + self.drop(attn_out)

        ffn_out = self.ffn(self.ln_ffn(x))
        x = x + self.drop(ffn_out)
        return x

class RoPECrossTransformerEncoder(nn.Module):
    def __init__(
            self,
            seq_length: int,
            num_layers: int,
            num_heads: int,
            hidden_dim: int,
            mlp_dim: int,
            dropout: float = 0.1,
            attention_dropout: float = 0.1,
            norm_layer=nn.LayerNorm,
            is_causal: bool = False,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.dropout_x = nn.Dropout(dropout)
        self.dropout_c = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            RoPECrossEncoderBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                attn_dropout=attention_dropout,
                norm_layer=norm_layer,
                is_causal=is_causal,
            ) for _ in range(num_layers)
        ])

        self.ln = norm_layer(hidden_dim)

        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
        )

    def forward(self, input: torch.Tensor, clue: torch.Tensor):
        x = self.dropout_x(input)
        c = self.dropout_c(clue)

        for layer in self.layers:
            x = layer(x, c)

        out = self.ln(x)
        h_c = self.projection_head(out.mean(dim=1))
        return out, h_c

class CrossTransformerEncoder(nn.Module):
    def __init__(
            self,
            seq_length: int,
            num_layers: int,
            num_heads: int,
            hidden_dim: int,
            mlp_dim: int,
            dropout: float = 0.1,
            attention_dropout: float = 0.1,
            norm_layer=nn.LayerNorm,
            is_causal: bool = False,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.dropout_x = nn.Dropout(dropout)
        self.dropout_c = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            CrossEncoderBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                attn_dropout=attention_dropout,
                norm_layer=norm_layer,
                is_causal=is_causal,
            ) for _ in range(num_layers)
        ])

        self.ln = norm_layer(hidden_dim)

    def forward(self, input: torch.Tensor, clue: torch.Tensor):
        x = self.dropout_x(input)
        c = self.dropout_c(clue)

        for layer in self.layers:
            x = layer(x, c)

        out = self.ln(x)
        return out