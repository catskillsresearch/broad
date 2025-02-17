import torch
from torch.utils.checkpoint import checkpoint
from torch import nn
from Permute import Permute
from Unsqueeze import Unsqueeze
from MemoryEfficientResidualBlock import MemoryEfficientResidualBlock

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim=384, output_dim=460, 
                 channel_config=[128, 256, 384, 512],  # Adjusted channel config
                 blocks_per_layer=[2, 2, 2],
                 rank_proj_dim=256,
                 final_hidden_dim=128,
                 dropout_rate=0.2,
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
        
        # Enhanced input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.3),  
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),  
            Unsqueeze(1)  
        )
        
        # Conv1D with residual
        self.conv1 = nn.Conv1d(1, channel_config[0], kernel_size=5, stride=2, padding=2)
        self.bn1 = nn.Sequential(
            nn.BatchNorm1d(channel_config[0]),  # Directly apply to channel dimension
            nn.LeakyReLU(0.3, True)  
        )
        
        # Layers with progressive residual scaling
        self.layer1 = self._make_layer(channel_config[0], channel_config[1], 
                                      blocks_per_layer[0], residual_scale=0.5)
        self.layer2 = self._make_layer(channel_config[1], channel_config[2], 
                                      blocks_per_layer[1], stride=2, residual_scale=0.3)
        self.layer3 = self._make_layer(channel_config[2], channel_config[3], 
                                      blocks_per_layer[2], stride=2, residual_scale=0.1)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Enhanced projection system
        self.rank_projection = nn.Sequential(
            nn.Linear(channel_config[-1], rank_proj_dim),
            nn.BatchNorm1d(rank_proj_dim),  
            nn.LeakyReLU(0.3)
        )
        self.identity_proj = nn.Sequential(
            nn.Linear(input_dim, channel_config[0]),
            nn.BatchNorm1d(channel_config[0]),  
            nn.LeakyReLU(0.3)
        )
        
        self.final = nn.Sequential(
            nn.Linear(rank_proj_dim + channel_config[0], final_hidden_dim),
            nn.BatchNorm1d(final_hidden_dim),  
            nn.GELU()  
        )
        self.projection = nn.Linear(final_hidden_dim, output_dim)
        
        # Parameter validation
        assert len(channel_config) == 4, "Need 4 channel config entries"
        assert len(blocks_per_layer) == 3, "Need 3 block counts"
        
        self._init_weights()

        assert all([isinstance(layer, nn.Module) for layer in [self.layer1, self.layer2, self.layer3]]), \
            "All decoder layers must be nn.Module instances for proper checkpointing"

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(
                    m.weight, 
                    mode='fan_out', 
                    nonlinearity='leaky_relu',
                    a=0.3  # Match your activation slope
                )
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.orthogonal_(self.projection.weight)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride=1, residual_scale=1.0):
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm1d(out_ch),  # No Permute layers!
                nn.LeakyReLU(0.3, True)
            )
        
        layers = [MemoryEfficientResidualBlock(in_ch, out_ch, stride, 
                                              downsample, residual_scale)]
        layers += [MemoryEfficientResidualBlock(out_ch, out_ch, 
                                              residual_scale=residual_scale) 
                 for _ in range(1, num_blocks)]
        return nn.Sequential(*layers)
        
    def forward(self, x):
        identity = self.identity_proj(x)
        x = self.input_proj(x)
        
        # Dimension verification
        assert x.dim() == 3, f"Input must be 3D [B,C,L], got {x.shape}"
        
        x = self.conv1(x)
        x = self.bn1(x)
        
        # Process layers with checkpointing guard
        for layer in [self.layer1, self.layer2, self.layer3]:
            if self.training and self.use_checkpoint:  # Critical training-mode check
                x = checkpoint(layer, x, use_reentrant=False)
                # Maintain channel verification
                layer_name = [name for name, mod in self.named_children() 
                            if mod is layer][0]
                expected_channel = self.channel_config[self.layer_order[layer_name]]
                assert x.size(1) == expected_channel, \
                    f"Channel mismatch: {x.size(1)} vs {expected_channel}"
            else:
                x = layer(x)  # Normal forward pass when not training
            
        x = self.avgpool(x).squeeze(-1)
        x = self.rank_projection(x)
        x = torch.cat([x, identity], dim=1)
        x = self.final(x)
        return self.projection(x)

