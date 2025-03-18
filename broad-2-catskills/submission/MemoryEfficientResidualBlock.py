import torch
from torch import nn

class MemoryEfficientResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, downsample=None, residual_scale=1.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm1d(out_ch)
        self.downsample = downsample
        self.residual_scale = nn.Parameter(torch.tensor([residual_scale], dtype=torch.float32))  # Changed from scalar
        self.activation = nn.GELU()  # Replaced LeakyReLU

    def forward(self, x):
        identity = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.norm2(x)
        
        if self.downsample:
            identity = self.downsample(identity)
            
        return self.activation(x + identity) * torch.clamp(self.residual_scale, 0.1, 2.0)
