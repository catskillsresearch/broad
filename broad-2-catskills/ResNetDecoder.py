import torch
from torch import nn
from MemoryEfficientResidualBlock import MemoryEfficientResidualBlock
from torch.utils.checkpoint import checkpoint

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim=256, output_dim=460, dropout_rate=0.3):
        super().__init__()
        # Memory-optimized input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 768),
            nn.GELU(),
            nn.Linear(768, 384),
            nn.LayerNorm(384)
        )
        
        # Corrected convolutional parameters
        self.conv1 = nn.Conv1d(1, 192, kernel_size=8, stride=2, padding=3)  # Adjusted kernel size
        self.bn1 = nn.BatchNorm1d(192)
        self.gelu = nn.GELU()
        
        # Dimensionally aligned layers
        self.layer1 = self._make_layer(192, 256, 3, use_attention=True)
        self.layer2 = self._make_layer(256, 384, 3, stride=2)
        self.layer3 = self._make_layer(384, 768, 3, stride=2)
        self.layer4 = self._make_layer(768, 1152, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Projection layers
        self.rank_projection = nn.Sequential(
            nn.Linear(1152, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(dropout_rate)
        )
        
        # Skip connections
        self.identity_proj = nn.Linear(input_dim, 192)
        self.final = nn.Linear(768 + 192, 384)
        self.projection = nn.Linear(384, output_dim)
        
        # Initialization
        self.skip_scale = nn.Parameter(torch.ones(1))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        nn.init.orthogonal_(self.projection.weight)
        nn.init.constant_(self.skip_scale, 0.5)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1, use_attention=False):
        layers = []
        downsample = None
        
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
            
        layers.append(
            MemoryEfficientResidualBlock(
                in_channels, out_channels,
                stride=stride,
                downsample=downsample,
                use_attention=use_attention
            )
        )
        
        for _ in range(1, num_blocks):
            layers.append(
                MemoryEfficientResidualBlock(out_channels, out_channels)
            )
            
        return nn.Sequential(*layers)

    def forward(self, x):
        identity = self.identity_proj(x)
        x = self.input_proj(x).unsqueeze(1)  # [batch, 1, 384]
        
        # Critical dimensional alignment
        x = self.conv1(x)  # Now [batch, 192, 192]
        x = self.gelu(self.bn1(x))
        
        # Sequential processing with memory management
        layers = [self.layer1, self.layer2, self.layer3, self.layer4]
        for i, layer in enumerate(layers):
            x = checkpoint(layer, x, use_reentrant=True, preserve_rng_state=False)
            if i % 2 == 0:
                torch.cuda.empty_cache()
                
        x = self.avgpool(x).squeeze(-1)
        x = self.rank_projection(x)
        x = torch.cat([x, identity], dim=1)
        x = self.final(x)
        return torch.sigmoid(self.skip_scale) * self.projection(x)