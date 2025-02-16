import torch
from torch import nn

class MemoryEfficientResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, downsample=None, residual_scale=1.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm1d(out_ch)  # Must match conv1's output channels
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm1d(out_ch)  # Must match conv2's output
        self.downsample = downsample
        self.residual_scale = residual_scale
        self.relu = nn.LeakyReLU(0.3, inplace=True)

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        assert x.size(1) == self.norm1.num_features, \
            f"Norm1 expects {self.norm1.num_features} channels, got {x.size(1)}"
        x = self.norm1(x)  # Input shape: [B, C, L]
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        
        if self.downsample:
            identity = self.downsample(identity)  # Critical dimension check
            
        x = x * self.residual_scale + identity
        return self.relu(x)

