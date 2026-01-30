import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
from copy import deepcopy
from collections import OrderedDict

# 从network.py中导入的模块
from model.rope_attention import BasicLayer,CMTransformerEncoder

########################################################################################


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


class SEBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,
                 *, reduction=16):
        super(SEBasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(planes, planes, 1)
        self.bn2 = nn.BatchNorm1d(planes)
        self.se = SELayer(planes, reduction)
        self.downsample = downsample
        self.stride = stride
        

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out
        
        
class MRCNN(nn.Module):
    def __init__(self, afr_reduced_cnn_size):
        super(MRCNN, self).__init__()
        drate = 0.5
        self.features1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=50, stride=6, bias=False, padding=24),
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

        self.features2 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=400, stride=50, bias=False, padding=200),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=4, stride=2, padding=2),
            nn.Dropout(drate),

            nn.Conv1d(64, 128, kernel_size=7, stride=1, bias=False, padding=3),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.Conv1d(128, 128, kernel_size=7, stride=1, bias=False, padding=3),
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )
        self.dropout = nn.Dropout(drate)
        self.inplanes = 128
        self.AFR = self._make_layer(SEBasicBlock, afr_reduced_cnn_size, 1)

    def _make_layer(self, block, planes, blocks, stride=1):  # makes residual SE block
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x1 = self.features1(x)  # [epoch * batch_size, 128, 64]
        # x2 = self.features2(x)  # [epoch * batch_size, 128, 16]
        # x_concat = torch.cat((x1, x2), dim=2)  # [epoch * batch_size, 128, 80]
        # x_concat = self.dropout(x_concat)
        x = self.dropout(x1)
        x = x.permute(0, 2, 1)  # [epoch * batch_size, 64, 128]
        # x_concat = self.AFR(x_concat)  # [epoch * batch_size, 30, 80]  80是sequence1 + sequence2, 30是筛选后的通道
        return x

##########################################################################################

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
        afr_reduced_cnn_size = 30
        self.d_model = 128
        self.expend = 2
        self.pad_size = 64  # 序列长度
        self.num_classes = 5
        
        # CNN特征提取器
        self.cnn_modal1 = MRCNN(afr_reduced_cnn_size)
        self.cnn_modal2 = MRCNN(afr_reduced_cnn_size)
        
        # 单模态编码器 (使用RoPE注意力)
        self.encoder_modal1 = BasicLayer(
            embed_dim=self.d_model, 
            depth=1, 
            num_heads=2, 
            ffn_dim=int(self.expend * self.d_model)
        )
        
        # 双向交叉模态编码器 (使用RoPE注意力)
        self.cross_encoder_1to2 = CMTransformerEncoder(
            seq_length=self.pad_size,
            num_layers=1,
            num_heads=2,
            hidden_dim=self.d_model,
            mlp_dim=int(self.expend * self.d_model),
            dropout=0.1,
            attention_dropout=0.1,
        )
        
        # 使用PointWiseAtt进行特征融合
        self.pointwise_att = PointWiseAtt(
            params=type('Params', (), {'dropout': 0.1})(),  # 创建模拟参数对象
            in_planes=self.d_model * 2,  # 因为要拼接两个特征
            out_planes=self.d_model
        )

        # 多模态融合编码器 (类似第一个模型的结构)
        self.multi_modal_encoder = BasicLayer(
            embed_dim=self.d_model,  # 拼接后的维度
            depth=1, 
            num_heads=2,  # 头数增加以适应更大的维度
            ffn_dim=int(self.expend * self.d_model)
        )
        
        # 层归一化和dropout
        self.layer_norm = nn.LayerNorm(self.d_model)
        self.drop = nn.Dropout(p=0.5)
        
        # 分类头 (类似第一个模型的结构)
        self.fc1 = nn.Sequential(
            nn.Linear(self.pad_size * self.d_model, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(256, self.num_classes)
        )

    def forward(self, x):
        # 输入拆分 - 假设输入形状为 [batch_size, 2, sequence_length]
        x_modal1 = x[:, 0, :].unsqueeze(1)  # 模态1 (如EEG)
        x_modal2 = x[:, 1, :].unsqueeze(1)  # 模态2 (如EOG)
        
        # CNN特征提取
        x_modal1 = self.cnn_modal1(x_modal1)  # [batch_size, seq_len, d_model]
        x_modal2 = self.cnn_modal2(x_modal2)  # [batch_size, seq_len, d_model]
        
        # 双向交叉模态交互
        x_modal1_enhanced = self.cross_encoder_1to2(x_modal1, x_modal2)
        x_modal2_enhanced = self.cross_encoder_1to2(x_modal2, x_modal1)

        # # 特征拼接融合 (类似第一个模型的concat策略)
        # x_concat = torch.cat([x_modal1_enhanced, x_modal2_enhanced], dim=2)  # [batch_size, seq_len, d_model*2]
        x_fused = self.pointwise_att(x_modal1_enhanced, x_modal2_enhanced)

        # x_fused = self.multi_modal_encoder(x_concat)
        x_fused = self.multi_modal_encoder(x_fused)

        # 分类头 (类似第一个模型的fc结构)
        x_fused = self.layer_norm(x_fused)
        x = x_fused.contiguous().view(x_fused.size(0), -1)  # 展平
        x = self.fc1(x)
        x = self.fc2(x)
        
        return x

######################################################################

class MRCNN_SHHS(nn.Module):
    def __init__(self, afr_reduced_cnn_size):
        super(MRCNN_SHHS, self).__init__()
        drate = 0.5
        self.GELU = nn.GELU()  # for older versions of PyTorch.  For new versions use nn.GELU() instead.
        self.features1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=50, stride=6, bias=False, padding=24),
            nn.BatchNorm1d(64),
            self.GELU,
            nn.MaxPool1d(kernel_size=8, stride=2, padding=4),
            nn.Dropout(drate),

            nn.Conv1d(64, 128, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(128),
            self.GELU,

            nn.Conv1d(128, 128, kernel_size=8, stride=1, bias=False, padding=4),
            nn.BatchNorm1d(128),
            self.GELU,

            nn.MaxPool1d(kernel_size=4, stride=4, padding=2)
        )

        self.features2 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=400, stride=50, bias=False, padding=200),
            nn.BatchNorm1d(64),
            self.GELU,
            nn.MaxPool1d(kernel_size=4, stride=2, padding=2),
            nn.Dropout(drate),

            nn.Conv1d(64, 128, kernel_size=6, stride=1, bias=False, padding=3),
            nn.BatchNorm1d(128),
            self.GELU,

            nn.Conv1d(128, 128, kernel_size=6, stride=1, bias=False, padding=3),
            nn.BatchNorm1d(128),
            self.GELU,

            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )
        self.dropout = nn.Dropout(drate)
        self.inplanes = 128
        self.AFR = self._make_layer(SEBasicBlock, afr_reduced_cnn_size, 1)

    def _make_layer(self, block, planes, blocks, stride=1):  # makes residual SE block
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x1 = self.features1(x)
        x2 = self.features2(x)
        x_concat = torch.cat((x1, x2), dim=2)
        x_concat = self.dropout(x_concat)
        x_concat = self.AFR(x_concat)
        return x_concat

class PointWiseAtt(nn.Module):
    def __init__(self, params, in_planes, out_planes):
        super(PointWiseAtt, self).__init__()
        # 两个独立的门控网络，对应图中的双向融合
        self.gate1_fc = nn.Linear(in_planes, out_planes)  # 用于Vision→Text的融合
        self.gate2_fc = nn.Linear(in_planes, out_planes)  # 用于Text→Vision的融合
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x1, x2):
        """
        双向门控融合，贴近原图逻辑
        x1: 模态1 (类似Vision)
        x2: 模态2 (类似Text)
        """
        x_concat = torch.cat((x1, x2), dim=-1)
        
        # 生成两个方向的门控权重
        gate1 = self.sigmoid(self.gate1_fc(x_concat))  # G: x1主导的融合权重
        gate2 = self.sigmoid(self.gate2_fc(x_concat))  # G: x2主导的融合权重
        
        # 双向融合（对应图中的双向信息流）
        # Vision Fused = G * Vision + (1-G) * Text Fused
        # Text Fused = G * Text + (1-G) * Vision Fused
        vision_fused = gate1 * x1 + (1 - gate1) * x2  # x1增强版
        text_fused = gate2 * x2 + (1 - gate2) * x1    # x2增强版
        
        # 最终融合：将两个方向的融合结果拼接或相加
        fused_output = vision_fused + text_fused  # 或者 torch.cat([vision_fused, text_fused], dim=-1)
        
        return fused_output