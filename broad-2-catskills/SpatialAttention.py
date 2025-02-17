import torch
from torch import nn
import torch.nn.functional as F

class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels//8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels//8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        
        # Learnable parameters with Xavier-based initialization
        self.gamma = nn.Parameter(torch.full((1,), 0.5))  
        self.channel_scale = nn.Parameter(torch.ones(in_channels))
        
        # Modified downsample with GELU and standard conv
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=1, 
                     groups=1, bias=False),  # Changed from depthwise
            nn.BatchNorm2d(in_channels),
            nn.GELU()  # Replaced LeakyReLU
        )
        
        self.softmax = nn.Softmax(dim=-1)
        
        # Xavier initialization for attention convolutions
        nn.init.xavier_uniform_(self.query_conv.weight)
        nn.init.xavier_uniform_(self.key_conv.weight)
        nn.init.xavier_uniform_(self.value_conv.weight)
        nn.init.constant_(self.value_conv.bias, 0.1)

    def forward(self, x):
        identity = x
        
        x_pool = self.downsample(x)
        batch_size, C, H, W = x.size()
        
        # Projections
        proj_query = self.query_conv(x).view(batch_size, -1, H*W).permute(0, 2, 1)
        proj_key = self.key_conv(x_pool).view(batch_size, -1, (H//2)*(W//2))
        
        # Attention energy calculation
        energy = torch.bmm(proj_query, proj_key) / (proj_key.size(-1)**0.5 + 1e-6)
        attention = self.softmax(energy)
        
        # Value projection and output
        proj_value = self.value_conv(x_pool).view(batch_size, -1, (H//2)*(W//2))
        out = torch.bmm(proj_value, attention.permute(0, 2, 1)).view(batch_size, C, H, W)
        
        return self.channel_scale.view(1, -1, 1, 1) * (self.gamma * out + identity)