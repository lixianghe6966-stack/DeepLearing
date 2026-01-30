import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor

from einops.layers.torch import Rearrange, Reduce


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine=True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter('weight', None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output

def rotate_every_two(x):
    x1 = x[:, :, :, ::2]
    x2 = x[:, :, :, 1::2]
    x = torch.stack((-x2, x1), dim=-1)
    return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')\

def theta_shift(x, sin, cos):
    return (x * cos) + (rotate_every_two(x) * sin)


class RetNetRelPos(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        angle = 1.0 / (10000 ** torch.linspace(0, 1, embed_dim // num_heads // 2))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        decay = torch.log(1 - 2 ** (-5 - torch.arange(num_heads, dtype=torch.float)))
        self.register_buffer("angle", angle)
        self.register_buffer("decay", decay)
        self.num_heads = num_heads

    def forward(self, slen):

        index = torch.arange(slen).to(self.decay)
        sin = torch.sin(index[:, None] * self.angle[None, :])
        cos = torch.cos(index[:, None] * self.angle[None, :])

        # 创建因果掩码
        mask = torch.tril(torch.ones(slen, slen).to(self.decay))

        # 应用衰减因子，确保维度匹配
        decay_factor = self.decay.exp().view(self.num_heads, 1, 1)  # 形状为 (num_heads, 1, 1)
        mask = mask.unsqueeze(0)  # 形状为 (1, slen, slen)
        mask = mask * decay_factor  # 广播到 (num_heads, slen, slen)

        mask = torch.nan_to_num(mask)
        mask = mask / mask.sum(dim=-1, keepdim=True).sqrt()
        retention_rel_pos = ((sin, cos), mask)
        return retention_rel_pos

class Retention(nn.Module):
    def __init__(self, embed_dim, num_heads, max_len: int = 2048):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = self.embed_dim // num_heads
        self.key_dim = self.embed_dim // num_heads
        self.scaling = self.key_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.l_proj = nn.Parameter(torch.ones(num_heads, max_len, max_len))

        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, rel_pos):
        bsz, tgt_len, embed_dim = x.size()
        (sin, cos), mask = rel_pos

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        k *= self.scaling
        q = q.view(bsz, tgt_len, self.num_heads, self.key_dim).transpose(1, 2)
        k = k.view(bsz, tgt_len, self.num_heads, self.key_dim).transpose(1, 2)

        qr = theta_shift(q, sin, cos)
        kr = theta_shift(k, sin, cos)

        vr = v.view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)

        qk_mat = qr @ kr.transpose(-1, -2)  # bsz * m * tgt_len * tgt_len
        qk_mat = qk_mat * mask
        # invariant after normalization
        qk_mat = torch.softmax(qk_mat, -1)
        l_mat = F.softplus(self.l_proj[:, :tgt_len, :tgt_len].unsqueeze(0), -1)
        # add fusion
        qk_mat = qk_mat + l_mat
        # L1 Norm(row-wise)
        denom = qk_mat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        qk_mat = qk_mat / denom

        output = torch.matmul(qk_mat, vr)
        output = output.transpose(1, 2)

        output = output.reshape(bsz, tgt_len, self.head_dim * self.num_heads)

        output = self.out_proj(output)

        return output


class FeedForwardNetwork(nn.Module):
    def __init__(self, embed_dim, ffn_dim, activation_fn=F.gelu, dropout=0.5):
        super().__init__()
        self.embed_dim = embed_dim
        self.activation_fn = activation_fn
        self.drop = torch.nn.Dropout(dropout)
        self.fc1 = nn.Linear(self.embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, self.embed_dim)

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x = self.activation_fn(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class RetBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.retention_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.retention = Retention(embed_dim, num_heads)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.ffn = FeedForwardNetwork(embed_dim, ffn_dim)

    def forward(self, x: torch.Tensor, retention_rel_pos=None):
        x = x + self.retention(self.retention_layer_norm(x), retention_rel_pos)
        x = x + self.ffn(self.final_layer_norm(x))
        return x


class BasicLayer(nn.Module):
    """ A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        fused_window_process (bool, optional): If True, use one kernel to fused window shift & window partition for acceleration, similar for the reversed part. Default: False
    """

    def __init__(self, embed_dim, depth, num_heads, ffn_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.Relpos = RetNetRelPos(embed_dim, num_heads)

        # build blocks
        self.blocks = nn.ModuleList([RetBlock(embed_dim, num_heads, ffn_dim) for i in range(depth)])


    def forward(self, x):
        b, w, d = x.size()
        rel_pos = self.Relpos(w)
        for blk in self.blocks:
            x = blk(x, retention_rel_pos=rel_pos)
        return x


# rope_attention.py 添加以下内容
class CMEncoderBlock(nn.Module):
    """Cross-Modal Encoder Block with RoPE Attention"""
    
    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float,
        attention_dropout: float,
        norm_layer: callable = RMSNorm,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim

        # Cross-modal attention components
        self.ln_query = norm_layer(hidden_dim)
        self.ln_key_value = norm_layer(hidden_dim)
        
        # Cross-modal retention (attention) mechanism
        self.cross_retention = Retention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            max_len=2048  # Adjust based on your sequence length
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # MLP block
        self.ln_mlp = norm_layer(hidden_dim)
        self.mlp = FeedForwardNetwork(
            embed_dim=hidden_dim,
            ffn_dim=mlp_dim,
            dropout=attention_dropout
        )

    def forward(self, input: torch.Tensor, clue: torch.Tensor):
        """
        Args:
            input: main modality tensor [batch_size, seq_len, hidden_dim]
            clue: cross-modal clue tensor [batch_size, seq_len, hidden_dim]
        """
        torch._assert(input.dim() == 3, f"Expected (batch_size, seq_len, hidden_dim) got {input.shape}")
        torch._assert(clue.dim() == 3, f"Expected clue (batch_size, seq_len, hidden_dim) got {clue.shape}")
        
        # Cross-modal attention: use clue as query, input as key/value
        query_norm = self.ln_query(clue)  # [batch_size, seq_len, hidden_dim]
        key_value_norm = self.ln_key_value(input)  # [batch_size, seq_len, hidden_dim]
        
        # Generate relative position encoding
        seq_len = input.size(1)
        rel_pos = self._get_retention_rel_pos(seq_len)
        
        # Cross-modal retention
        attended = self.cross_retention(query_norm, rel_pos)
        attended = self.dropout(attended)
        
        # Residual connection with input
        x = input + attended
        
        # MLP with residual connection
        mlp_out = self.mlp(self.ln_mlp(x))
        output = x + mlp_out
        
        return output
    
    def _get_retention_rel_pos(self, seq_len):
        """Generate relative position encoding for retention mechanism"""
        # Create a simple relative position encoding
        # In practice, you might want to use the RetNetRelPos class
        angle = 1.0 / (10000 ** torch.linspace(0, 1, self.hidden_dim // self.num_heads // 2, device=next(self.parameters()).device))
        angle = angle.unsqueeze(-1).repeat(1, 2).flatten()
        
        index = torch.arange(seq_len, device=next(self.parameters()).device)
        sin = torch.sin(index[:, None] * angle[None, :])
        cos = torch.cos(index[:, None] * angle[None, :])
        
        # Create causal mask (optional, depending on your use case)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=next(self.parameters()).device))
        mask = mask.unsqueeze(0)  # [1, seq_len, seq_len]
        
        return (sin, cos), mask


class CMTransformerEncoder(nn.Module):
    """Cross-Modal Transformer Encoder with RoPE Attention"""
    
    def __init__(
        self,
        seq_length: int,
        num_layers: int,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        dropout: float,
        attention_dropout: float,
        norm_layer: callable = RMSNorm,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        
        # Dropout layers
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        # Stack multiple cross-modal encoder blocks
        self.layers = nn.ModuleList([
            CMEncoderBlock(
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                mlp_dim=mlp_dim,
                dropout=dropout,
                attention_dropout=attention_dropout,
                norm_layer=norm_layer,
            )
            for _ in range(num_layers)
        ])
        
        # Final normalization
        self.ln = norm_layer(hidden_dim)

        self.projection_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
        )


    def forward(self, input: torch.Tensor, clue: torch.Tensor):
        """
        Args:
            input: main modality tensor [batch_size, seq_len, hidden_dim]
            clue: cross-modal clue tensor [batch_size, seq_len, hidden_dim]
        """
        torch._assert(input.dim() == 3, f"Expected (batch_size, seq_len, hidden_dim) got {input.shape}")
        torch._assert(clue.dim() == 3, f"Expected clue (batch_size, seq_len, hidden_dim) got {clue.shape}")
        
        # Apply dropout
        x = self.dropout1(input)
        c = self.dropout2(clue)
        
        # Pass through each cross-modal encoder layer
        for layer in self.layers:
            x = layer(x, c)
        
        # Final layer normalization
        output = self.ln(x)

        h_c = self.projection_head(output.mean(dim=1))
        
        return output, h_c