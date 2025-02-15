import torch
from torch import nn
from InvertedResidual import InvertedResidual
from SpatialAttention import SpatialAttention

class CustomEncoder(nn.Module):
    def __init__(self, output_dim=256):
        super().__init__()
        layers = [
            nn.Conv2d(3, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            self._make_layer(32, 16, 1, 1),
            self._make_layer(16, 24, 2, 2),
            self._make_layer(24, 32, 3, 2),
            self._make_layer(32, 64, 4, 2),
            self._make_layer(64, 96, 3, 1),
            self._make_layer(96, 128, 3, 2),
            self._make_layer(128, 256, 1, 1),  # Adjusted output dimension
            nn.Conv2d(256, output_dim, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(output_dim),
            nn.ReLU6(inplace=True),
            SpatialAttention(output_dim),
            nn.AdaptiveAvgPool2d(1)
        ]
        self.features = nn.Sequential(*layers)
        
    def _make_layer(self, inp, oup, num_blocks, stride):
        layers = [InvertedResidual(inp, oup, stride, 6)]
        for _ in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, 1, 6))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        return self.features(x).flatten(1)