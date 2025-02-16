import torch
from torch import nn

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, residual_scale=1.0):
        super().__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup
        self.residual_scale = nn.Parameter(torch.tensor(residual_scale))  # Learnable scale

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.LeakyReLU(negative_slope=0.3, inplace=True)  
            ])
            
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, 
                     groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),  
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
            nn.Dropout2d(0.1)  
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.residual_scale * self.conv(x)  
        return self.conv(x)

