import torch
from torch import nn
from InvertedResidual import InvertedResidual
from SpatialAttention import SpatialAttention

class CustomEncoder(nn.Module):
    def __init__(self, latent_dim=256, channel_config=[128, 256]):
        super().__init__()
        if len(channel_config) < 2:
            raise ValueError("Channel config must contain at least 2 entries")
            
        # Improved initialization with residual scaling
        layers = [
            nn.Conv2d(3, channel_config[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channel_config[0]),
            nn.LeakyReLU(negative_slope=0.3, inplace=True)  # Increased slope
        ]
        
        # Add scaled residual blocks
        in_channels = channel_config[0]
        for idx, out_channels in enumerate(channel_config[1:]):
            layers += [
                self._make_layer(in_channels, out_channels, 
                               num_blocks=2, stride=2,
                               residual_scale=1/(idx+1)),  # Scale residuals
                SpatialAttention(out_channels)  # Tighter attention
            ]
            in_channels = out_channels
            
        # Final projection with residual
        layers += [
            nn.Conv2d(channel_config[-1], latent_dim, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),  # Match slope
            nn.AdaptiveAvgPool2d(1)
        ]
        
        self.features = nn.Sequential(*layers)

    def _make_layer(self, inp, oup, num_blocks, stride, residual_scale=1.0):
        layers = [InvertedResidual(inp, oup, stride, 
                                 expand_ratio=4,  # Reduced expansion
                                 residual_scale=residual_scale)]
        for _ in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, 1, 
                                         expand_ratio=4,  # Consistent ratio
                                         residual_scale=residual_scale))
        return nn.Sequential(*layers)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(
                module.weight,
                mode='fan_in',
                nonlinearity='leaky_relu',
                a=0.3  # Matches new activation slope
            )
            module.weight.requires_grad = True  # Explicit enable
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.constant_(module.weight, 1)
            nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        return self.features(x).flatten(1)
