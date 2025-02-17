import torch
from torch import nn
from InvertedResidual import InvertedResidual
from SpatialAttention import SpatialAttention

class CustomEncoder(nn.Module):
    def __init__(self, latent_dim=256, channel_config=[128, 256]):
        super().__init__()
        if len(channel_config) < 2:
            raise ValueError("Channel config must contain at least 2 entries")
        layers = [
            nn.Conv2d(3, channel_config[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channel_config[0]),
            nn.LeakyReLU(negative_slope=0.01, inplace=True)
        ]
        in_channels = channel_config[0]
        for idx, out_channels in enumerate(channel_config[1:]):
            layers += [
                self._make_layer(in_channels, out_channels, num_blocks=2, stride=2),
                SpatialAttention(out_channels)
            ]
            in_channels = out_channels
        layers += [
            nn.Conv2d(channel_config[-1], latent_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.AdaptiveAvgPool2d(1)
        ]
        self.features = nn.Sequential(*layers)

    def _make_layer(self, inp, oup, num_blocks, stride):
        # Use our modified InvertedResidual with expand_ratio=4
        layers = [InvertedResidual(inp, oup, stride=stride, expand_ratio=4)]
        for _ in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, stride=1, expand_ratio=4))
        return nn.Sequential(*layers)

    def forward(self, x):
        # Flatten after AdaptiveAvgPool2d gives [B, latent_dim, 1, 1]
        return self.features(x).flatten(1)
