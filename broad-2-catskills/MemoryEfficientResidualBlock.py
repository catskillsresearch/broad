import torch
from torch import nn
import torch.nn.functional as F

class MemoryEfficientResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, use_attention=False):
        super().__init__()
        # Convolutional layers with dimension-aware normalization
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm1 = nn.LayerNorm(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.norm2 = nn.LayerNorm(out_channels)
        
        # Lightweight attention system
        self.attention = nn.Sequential(
            nn.Linear(out_channels, out_channels//4),
            nn.GELU(),
            nn.Linear(out_channels//4, out_channels)
        ) if use_attention else None
        
        self.downsample = downsample
        self.stride = stride

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='linear')
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='linear')
        if self.attention:
            nn.init.normal_(self.attention[0].weight, mean=0.0, std=0.02)
            nn.init.normal_(self.attention[2].weight, mean=0.0, std=0.02)

    def forward(self, x):
        identity = x
        
        # Main path
        x = self.conv1(x)
        x = x.permute(0, 2, 1)  # [B,C,L] -> [B,L,C]
        x = self.norm1(x)
        x = x.permute(0, 2, 1)  # [B,L,C] -> [B,C,L]
        x = F.gelu(x)
        
        x = self.conv2(x)
        x = x.permute(0, 2, 1)
        x = self.norm2(x)
        x = x.permute(0, 2, 1)
        
        # Apply downsample if needed
        if self.downsample:
            identity = self.downsample(identity)  # Use full downsample sequence
        
        x += identity
        x = F.gelu(x)
        return x