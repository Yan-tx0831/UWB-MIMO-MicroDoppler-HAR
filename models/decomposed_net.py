import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Standard block: Depthwise Separable Conv -> BatchNorm -> ReLU -> Pointwise Conv -> BN -> ReLU
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Sequential(
            # Depthwise Convolution (Spatial/Temporal extraction)
            nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # Pointwise Convolution (Channel projection/mixing)
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class SpatioTemporalDecomposedNet(nn.Module):
    """
    Lightweight Decomposed Network for Micro-Doppler Signatures.
    Decomposes convolutions into Frequency-domain and Time-domain blocks separately.
    """

    def __init__(self, num_classes: int, in_channels: int = 12, dropout: float = 0.5):
        super().__init__()

        # 1. Initial Fusion (Channel Mixing)
        # Allows interaction between the 12 input channels (Amplitude/Phase)
        self.initial_fusion = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # 2. Frequency-Spatial Feature Extraction
        # Uses asymmetric kernels [K_freq, 1] to process spectral features
        self.freq_blocks = nn.Sequential(
            ConvBlock(32, 64, kernel_size=(7, 1), padding=(3, 0)),
            nn.MaxPool2d(kernel_size=(2, 1)),  # Downsample only in frequency dimension
            ConvBlock(64, 128, kernel_size=(5, 1), padding=(2, 0)),
            nn.MaxPool2d(kernel_size=(2, 1))
        )

        # 3. Temporal Dynamics Extraction
        # Uses asymmetric kernels [1, K_time] to process temporal evolution
        self.time_blocks = nn.Sequential(
            ConvBlock(128, 256, kernel_size=(1, 5), padding=(0, 2)),
            nn.MaxPool2d(kernel_size=(1, 2)),  # Downsample only in time dimension
            ConvBlock(256, 512, kernel_size=(1, 5), padding=(0, 2)),
            nn.MaxPool2d(kernel_size=(1, 2))
        )

        # 4. Classification Head
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Kaiming Normal strategy."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Input shape: [B, 12, H, W]
        x = self.initial_fusion(x)

        # Extract features
        x = self.freq_blocks(x)
        x = self.time_blocks(x)

        # Classification
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        logits = self.fc(x)
        return logits
