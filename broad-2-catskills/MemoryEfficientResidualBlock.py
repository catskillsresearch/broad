import torch
from torch import nn
from PyTorchMemoryEfficientAttention import PyTorchMemoryEfficientAttention

class MemoryEfficientResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, use_attention=False):
        super().__init__()
        # Convolutional layers
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Attention and activation
        self.downsample = downsample
        self.attention = PyTorchMemoryEfficientAttention(
            dim=out_channels,
            heads=4,
            dim_head=64
        ) if use_attention else None
        self.gelu = nn.GELU()

        # Initialize weights properly
        self._init_weights()

    def _init_weights(self):
        # Initialize conv layers with He initialization for ReLU
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        
        # Initialize attention weights if present
        if self.attention:
            nn.init.normal_(self.attention.to_qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.attention.to_out.weight, mean=0.0, std=0.02)

        # Initialize downsample layers
        if self.downsample:
            nn.init.kaiming_normal_(self.downsample[0].weight, nonlinearity='relu')

    def forward(self, x):
        identity = x
        x = self.gelu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        
        if self.downsample:
            identity = self.downsample(identity)
            
        x += identity
        x = self.gelu(x)
        
        if self.attention:
            x = x.permute(0, 2, 1)
            x = self.attention(x)
            x = x.permute(0, 2, 1)
            
        return x