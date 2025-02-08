import torch
import torch.nn as nn
import torch.nn.functional as F
from ResidualBlock1D import ResidualBlock1D

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.3):
        super().__init__()
        # Enhanced input projection with residual mapping
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.LayerNorm(512)
        )
        
        # Expanded convolutional backbone
        self.conv1 = nn.Conv1d(1, 256, kernel_size=9, stride=2, padding=4)  # Increased capacity
        self.bn1 = nn.BatchNorm1d(256)
        
        # Deep residual layers with channel attention
        self.layer1 = self._make_layer(256, 256, 4, use_attention=True)
        self.layer2 = self._make_layer(256, 512, 4, stride=2)
        self.layer3 = self._make_layer(512, 1024, 4, stride=2)
        self.layer4 = self._make_layer(1024, 2048, 4, stride=2)  # Wider final layer
        
        # Adaptive pooling with feature preservation
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Rank-aware projection with residual fusion
        self.rank_projection = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.Dropout(dropout_rate)
        )
        self.final = nn.Linear(512 + input_dim, output_dim)  # Residual from input
        
        # Regularization
        self.dropout = nn.Dropout(dropout_rate)
        self.skip_scale = nn.Parameter(torch.tensor(0.1))

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1, use_attention=False):
        layers = [ResidualBlock1D(in_channels, out_channels, stride, use_attention)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels, 
                                        stride=1, 
                                        use_attention=use_attention))
        return nn.Sequential(*layers)

    def forward(self, x):
        identity = x  # Preserve original input features
        x = self.input_proj(x)
        x = x.unsqueeze(1)
        
        x = F.gelu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.rank_projection(x)
        x = torch.cat([x, identity], dim=1)  # Feature fusion
        return self.final(x)
