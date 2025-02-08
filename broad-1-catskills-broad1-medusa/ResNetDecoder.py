import torch.nn as nn
import torch.nn.functional as F
from ResidualBlock1D import ResidualBlock1D

class ResNetDecoder(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.3):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, 512)
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 3, stride=2)
        self.layer3 = self._make_layer(128, 256, 3, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(512, 256)
        self.rank_projection = nn.Linear(256, 256, bias=False)  # Bottleneck
        self.fc2 = nn.Linear(256, output_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1):
        layers = []
        layers.append(ResidualBlock1D(in_channels, out_channels, stride))
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.input_proj(x)
        x = x.unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.rank_projection(x)  # Add rank-aware transform
        x = self.dropout(x)
        x = self.fc2(x)
        return x