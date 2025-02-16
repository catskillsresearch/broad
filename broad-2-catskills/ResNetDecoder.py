import torch
from torch.utils.checkpoint import checkpoint
from torch import nn
from Permute import Permute
from Unsqueeze import Unsqueeze
from MemoryEfficientResidualBlock import MemoryEfficientResidualBlock

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim=384, output_dim=460, 
                 channel_config=[128, 256, 384, 640],
                 blocks_per_layer=[2, 3, 2],
                 rank_proj_dim=384,
                 final_hidden_dim=256,
                 dropout_rate=0.3,
                 use_checkpoint=True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.channel_config = channel_config
        
        # Add layer order mapping
        self.layer_order = {
            'layer1': 1,
            'layer2': 2, 
            'layer3': 3
        }
        
        # Input projection with dimension handling
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            Unsqueeze(1)  # Add channel dimension: [B,D] => [B,1,D]
        )
        
        # Conv1D layer with dimension-aware normalization
        self.conv1 = nn.Conv1d(1, channel_config[0], kernel_size=5, stride=2, padding=2)
        self.bn1 = nn.Sequential(
            Permute(0, 2, 1),  # [B,C,L] => [B,L,C]
            nn.LayerNorm(channel_config[0]),
            Permute(0, 2, 1)   # [B,L,C] => [B,C,L]
        )
        
        # Layer construction with dimension checks
        self.layer1 = self._make_layer(
            in_ch=channel_config[0],
            out_ch=channel_config[1],
            num_blocks=blocks_per_layer[0]
        )
        self.layer2 = self._make_layer(
            in_ch=channel_config[1],
            out_ch=channel_config[2],
            num_blocks=blocks_per_layer[1],
            stride=2
        )
        self.layer3 = self._make_layer(
            in_ch=channel_config[2],
            out_ch=channel_config[3],
            num_blocks=blocks_per_layer[2],
            stride=2
        )
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Projection system
        self.rank_projection = nn.Linear(channel_config[-1], rank_proj_dim)
        self.identity_proj = nn.Linear(input_dim, channel_config[0])
        self.final = nn.Sequential(
            nn.Linear(rank_proj_dim + channel_config[0], final_hidden_dim),
            nn.LayerNorm(final_hidden_dim),
            nn.GELU()
        )
        self.projection = nn.Linear(final_hidden_dim, output_dim)
        self.channel_config = channel_config  # Add this line
        # Parameter validation
        assert len(channel_config) == 4, "Need 4 channel config entries"
        assert len(blocks_per_layer) == 3, "Need 3 block counts"
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        nn.init.orthogonal_(self.projection.weight)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride=1):
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                Permute(0, 2, 1),  # [B,C,L] -> [B,L,C]
                nn.LayerNorm(out_ch),
                Permute(0, 2, 1)    # [B,L,C] -> [B,C,L]
            )
                
        layers = [MemoryEfficientResidualBlock(in_ch, out_ch, stride, downsample)]
        layers += [MemoryEfficientResidualBlock(out_ch, out_ch) for _ in range(1, num_blocks)]
        
        return nn.Sequential(*layers)

    def forward(self, x):
        identity = self.identity_proj(x)
        x = self.input_proj(x)
        
        # Dimension verification
        assert x.dim() == 3, f"Input must be 3D [B,C,L], got {x.shape}"
        
        x = self.conv1(x)
        x = self.bn1(x)
        
        # Process layers with checkpointing
        for layer in [self.layer1, self.layer2, self.layer3]:
            if self.use_checkpoint:
                x = checkpoint(layer, x, use_reentrant=False)
                # Get layer name from instance
                layer_name = [name for name, mod in self.named_children() if mod is layer][0]
                expected_channel = self.channel_config[self.layer_order[layer_name]]
                assert x.size(1) == expected_channel, \
                    f"Channel mismatch: {x.size(1)} vs {expected_channel}"
            else:
                x = layer(x)
            
        x = self.avgpool(x).squeeze(-1)
        x = self.rank_projection(x)
        x = torch.cat([x, identity], dim=1)
        x = self.final(x)
        return self.projection(x)
