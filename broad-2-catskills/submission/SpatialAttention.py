import torch
from torch import nn
import torch.nn.functional as F

class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        
        # Adjust the learnable parameters so that gradients are better maintained.
        self.gamma = nn.Parameter(torch.full((1,), 1.0))  # set to 1.0 instead of 0.5
        self.channel_scale = nn.Parameter(torch.ones(in_channels))
        
        # Revised downsample block using ReLU instead of GELU
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.softmax = nn.Softmax(dim=-1)
        
        # Xavier initialization for attention convolutions
        nn.init.xavier_uniform_(self.query_conv.weight)
        nn.init.xavier_uniform_(self.key_conv.weight)
        nn.init.xavier_uniform_(self.value_conv.weight)
        if self.value_conv.bias is not None:
            nn.init.constant_(self.value_conv.bias, 0.1)

    def forward(self, x):
        identity = x
        x_pool = self.downsample(x)
        batch_size, C, H, W = x.size()
        
        # Projections
        proj_query = self.query_conv(x).view(batch_size, -1, H * W).permute(0, 2, 1)
        proj_key = self.key_conv(x_pool).view(batch_size, -1, (H // 2) * (W // 2))
        # Clamp to prevent extreme values
        proj_query = proj_query.clamp(-1e3, 1e3)
        proj_key = proj_key.clamp(-1e3, 1e3)
        # Corrected attention energy calculation
        energy = torch.bmm(proj_query, proj_key) / ((proj_key.size(-1) ** 0.5) + 1e-6)
        energy = torch.nan_to_num(energy, nan=0.0, posinf=1e4, neginf=-1e4)
        attention = self.softmax(energy)
        
        # Value projection and output
        proj_value = self.value_conv(x_pool).view(batch_size, -1, (H // 2) * (W // 2))
        out = torch.bmm(proj_value, attention.permute(0, 2, 1)).view(batch_size, C, H, W)
        return self.channel_scale.view(1, -1, 1, 1) * (self.gamma * out + identity)
