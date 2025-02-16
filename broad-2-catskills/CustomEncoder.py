import torch
from torch import nn
from InvertedResidual import InvertedResidual
from SpatialAttention import SpatialAttention

class CustomEncoder(nn.Module):
    def __init__(self, latent_dim=256, channel_config=[128, 256]):
        super().__init__()
        if len(channel_config) < 2:
            raise ValueError("Channel config must contain at least 2 entries")
            
        # Build base layers using channel config
        layers = [
            nn.Conv2d(3, channel_config[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channel_config[0]),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)  # Correct activation
        ]
        
        # Add configurable residual blocks
        in_channels = channel_config[0]
        for out_channels in channel_config[1:]:
            layers += [
                self._make_layer(in_channels, out_channels, num_blocks=2, stride=2),
                SpatialAttention(out_channels)
            ]
            in_channels = out_channels
            
        # Final projection to latent dimension
        layers += [
            nn.Conv2d(channel_config[-1], latent_dim, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),  # Final activation
            nn.AdaptiveAvgPool2d(1)
        ]
        
        self.features = nn.Sequential(*layers)

    def _make_layer(self, inp, oup, num_blocks, stride):
        layers = [InvertedResidual(inp, oup, stride, expand_ratio=6)]
        for _ in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, 1, expand_ratio=6))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        return self.features(x).flatten(1)
