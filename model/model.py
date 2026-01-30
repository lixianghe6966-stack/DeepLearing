import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
from copy import deepcopy
from collections import OrderedDict

# 从network.py中导入的模块
# from model.rope_attention import BasicLayer,CMTransformerEncoder
from model.rope_attention import RoPECrossTransformerEncoder, RoPESDPACrossAttention, CrossTransformerEncoder
from model.stft_encoder import CNNEncoder2D_SLEEP

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class SECompress(nn.Module):
    def __init__(self, in_ch=128, out_ch=32, reduction=16):
        super().__init__()
        self.se = SELayer(in_ch, reduction=reduction)  # 不改通道，只加权
        self.proj = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.se(x)     # [B,128,L]
        x = self.proj(x)   # [B,32,L]
        return x

class MRCNN(nn.Module):
    def __init__(self):
        super(MRCNN, self).__init__()
        drate = 0.5
        self.features1 = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=50, stride=6, bias=False, padding=24),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=8, stride=2, padding=4),
            nn.Dropout(drate),

            nn.Conv1d(64, 128, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.Conv1d(128, 128, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.MaxPool1d(kernel_size=4, stride=4, padding=2)
        )

        self.dropout = nn.Dropout(drate)
        self.AFR = SECompress(64, 32)

    def forward(self, x):
        # [batch_size, 128, 64]
        x = self.features1(x)  # [batch_size, d_model, seq_len]
        x = self.dropout(x)
        # [batch_size, 32, 128]
        x = self.AFR(x.transpose(1, 2))
        return x

class AttnSleep(nn.Module):
    def __init__(self, config=None):
        super(AttnSleep, self).__init__()
        self.padding_edf = {  # same padding in tensorflow
            'conv1': (22, 22),
            'max_pool1': (2, 2),
            'conv2': (3, 4),
            'max_pool2': (0, 1),
        }
        self.config = config if config is not None else {}

        # 参数配置
        self.d_model = 128
        self.expend = 2
        self.pad_size = 32
        self.num_classes = 5

        self.cnn_modal1 = MRCNN()
        # self.cnn_modal1 = CNNPatch()
        self.cnn_modal2 = CNNEncoder2D_SLEEP(n_dim=self.d_model)

        self.t_encoder = RoPECrossTransformerEncoder(
            seq_length=self.pad_size,
            num_layers=2,
            num_heads=4,
            hidden_dim=self.d_model,
            mlp_dim=int(self.expend * self.d_model),
            dropout=0.1,
            attention_dropout=0.1,
            norm_layer=nn.LayerNorm,
            is_causal=False,
        )

        self.stft_encoder = RoPECrossTransformerEncoder(
            seq_length=self.pad_size,
            num_layers=2,
            num_heads=4,
            hidden_dim=self.d_model,
            mlp_dim=int(self.expend * self.d_model),
            dropout=0.1,
            attention_dropout=0.1,
            norm_layer=nn.LayerNorm,
            is_causal=False,
        )

        self.multi_fus_encoder = CrossTransformerEncoder(
            seq_length=self.pad_size,
            num_layers=2,
            num_heads=8,
            hidden_dim=int(2 * self.d_model),
            mlp_dim=int(self.expend * 2 * self.d_model),
            dropout=0.1,
            attention_dropout=0.1,
            norm_layer=nn.LayerNorm,
            is_causal=True,
        )

        # 层归一化和dropout
        self.layer_norm = nn.LayerNorm(self.d_model * 2)
        self.fc = nn.Linear(self.d_model * 2, self.num_classes)

    def torch_stft(self, x: torch.Tensor) -> torch.Tensor:
        """ Compute the STFT of the input."""
        B, C, T = x.shape
        x2 = x.reshape(B * C, T)

        spec = torch.stft(
            x2,
            n_fft=256,
            hop_length=256 // 4,
            center=False,
            onesided=True,
            return_complex=True,
        )  # [B*C, F, TT] complex
        real = spec.real
        imag = spec.imag
        real = torch.log(real.abs() + 1e-8)
        imag = torch.log(imag.abs() + 1e-8)

        real = real.reshape(B, C, real.shape[-2], real.shape[-1]) # [B, C, F, TT]
        imag = imag.reshape(B, C, imag.shape[-2], imag.shape[-1]) # [B, C, F, TT]
        return torch.cat([real, imag], dim=1)

    def token_mask_noise(self, x: torch.Tensor, p=0.1, sigma=0.1, training=True):
        if (not training) or p <= 0:
            return x
        B, S, D = x.shape
        m = (torch.rand(B, S, device=x.device) < p).unsqueeze(-1)
        noise = torch.randn_like(x) * sigma
        return torch.where(m, noise, x)

    def forward(self, x, x_aug1, x_aug2):
        """ x: [batch_size, 2, sequence_length], Concat (eeg, eog) on dim 1 """
        # View 1: eeg + eog signal
        # View 2: eeg + eog stft
        x_t = self.cnn_modal1(x)  # [batch_size, TT, F]

        x_stft = self.torch_stft(x)  # [batch_size, C, F, TT]
        x_stft = self.cnn_modal2(x_stft)  # [batch_size, TT, F]

        x_t_cls, _ = self.t_encoder(x_t, x_t)
        x_stft_cls, _ = self.stft_encoder(x_stft, x_stft)
        # ----- token mask (30%) before contrast encoders -----
        x_t_mask = self.token_mask_noise(
            x_t, p=0.3, sigma=0.3, training=self.training
        )
        x_stft_mask = self.token_mask_noise(
            x_stft, p=0.3, sigma=0.3, training=self.training
        )
        _, h_t = self.t_encoder(x_t_mask, x_t_mask)
        _, h_stft = self.stft_encoder(x_stft_mask, x_stft_mask)

        o = torch.cat([x_t_cls, x_stft_cls], dim=2)  # [batch_size, seq_len, d_model*2]
        # o = self.layer_norm(o)
        o = self.multi_fus_encoder(o, o)

        # 分类头 (类似第一个模型的fc结构)
        # o = self.layer_norm(o)
        # mean pooling over seq_len
        g = o.mean(dim=1)   # [batch_size, 2*d_model]
        x = self.fc(g)

        return x, h_t, h_stft


######################################################################