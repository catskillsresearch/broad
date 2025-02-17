import torch
from torch import nn

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, residual_scale=1.0):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]
        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup
        
        # Learnable residual scale with initialization
        self.residual_scale = nn.Parameter(torch.full((1,), residual_scale))
        
        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()  # Changed activation
            ])
            
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, 
                     groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
            nn.Dropout2d(0.1)
        ])
        
        # Add squeeze-and-excitation
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(oup, oup//4, 1),
            nn.GELU(),
            nn.Conv2d(oup//4, oup, 1),
            nn.Hardsigmoid(inplace=True)  # Changed activation
        )
        
        self.conv = nn.Sequential(*layers)
            
    def forward(self, x):
        identity = x if self.use_res_connect else None
        x = self.conv(x)
        x = x * self.se(x)  # Apply SE to ALL branches
        
        if identity is not None:
            return identity + self.residual_scale * x
        return x