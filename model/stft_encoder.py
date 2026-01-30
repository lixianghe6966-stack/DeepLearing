import torch
import torch.nn as nn

class ResBlock(nn.Module):
    """
    A Simple ResNet Block with 2 convolutional layers and a skip connection

    Attributes:
    -----------
    in_channels: int
        number of input channels
    out_channels: int
        number of output channels
    stride: int, optional
        stride of the convolutional layers
    downsample: bool, optional
        whether to downsample the input
    pooling: bool, optional
        whether to pool the input

    Methods:
    --------
    forward(x)
        forward pass of the block

    """
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            stride: int = 1,
            downsample: bool = False,
            pooling: bool = False,
    ) -> None:
        super(ResBlock, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ELU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # self.maxpool = nn.MaxPool2d(2, stride=2)
        self.maxpool = nn.MaxPool2d(kernel_size=(2,1), stride=(2,1))
        self.downsample = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.downsampleOrNot = downsample
        self.pooling = pooling
        self.dropout = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ Forward pass of the block."""

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        residual = x
        if self.downsampleOrNot:
            residual = self.downsample(x)
        out += residual

        if self.pooling:
            out = self.maxpool(out)
        out = self.dropout(out)

        return out

class CNNEncoder2D_SLEEP(nn.Module):
    """ An encoder for the spectrogram model.

    Attributes:
    -----------
    n_dim: int
        Number of dimensions of the latent space

    Methods:
    --------
    torch_dtft(X_train)
        Compute the STFT of the input
    forward(x)
        Forward pass of the block

    References:
    -----------
        Yang, Chaoqi, et al. "Self-supervised EEG Representation Learning for Automatic Sleep Staging." arXiv preprint arXiv:2110.15278 (2021).

    """
    def __init__(self, n_dim: int = 128) -> None:
        super(CNNEncoder2D_SLEEP, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ELU(inplace=True),
        )
        self.conv2 = ResBlock(32, 64, (2, 1), True, False)
        self.conv3 = ResBlock(64, 128, (2, 1), True, True)
        # self.conv4 = ResBlock(32, 64, (2, 1), True, True)
        self.n_dim = n_dim

        # self.proj = nn.Conv2d(64, n_dim, kernel_size=1, bias=True)

        # Token 对齐
        self.pool = nn.AdaptiveAvgPool2d((4, 8))  # (4, 32)
        self.norm = nn.LayerNorm(n_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ Forward pass of the block."""
        # [B, 4, 129, 43] -> [B, 8, 129, 43]
        x = self.conv1(x)
        # [B, 8, 129, 43] -> [B, 32, 65, 43]
        x = self.conv2(x)
        # [B, 32, 65, 43] -> [B, 64, 16, 43]
        x = self.conv3(x)

        # x = self.proj(x)
        x = self.pool(x)

        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x