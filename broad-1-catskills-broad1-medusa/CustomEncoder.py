import torch.nn as nn
from InvertedResidual import InvertedResidual

class CustomEncoder(nn.Module):
    def __init__(self, output_dim=320):
        super(CustomEncoder, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU6(inplace=True)
        
        self.inverted_residual_1 = self._make_layer(32, 16, 1, 1)
        self.inverted_residual_2 = self._make_layer(16, 24, 2, 2)
        self.inverted_residual_3 = self._make_layer(24, 32, 3, 2)
        self.inverted_residual_4 = self._make_layer(32, 64, 4, 2)
        self.inverted_residual_5 = self._make_layer(64, 96, 3, 1)
        self.inverted_residual_6 = self._make_layer(96, 160, 3, 2)
        self.inverted_residual_7 = self._make_layer(160, 320, 1, 1)
        
        self.conv_last = nn.Conv2d(320, output_dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_last = nn.BatchNorm2d(output_dim)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
    def _make_layer(self, inp, oup, num_blocks, stride):
        layers = []
        layers.append(InvertedResidual(inp, oup, stride, expand_ratio=6))
        for i in range(1, num_blocks):
            layers.append(InvertedResidual(oup, oup, 1, expand_ratio=6))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        
        x = self.inverted_residual_1(x)
        x = self.inverted_residual_2(x)
        x = self.inverted_residual_3(x)
        x = self.inverted_residual_4(x)
        x = self.inverted_residual_5(x)
        x = self.inverted_residual_6(x)
        x = self.inverted_residual_7(x)
        
        x = self.relu(self.bn_last(self.conv_last(x)))
        x = self.avgpool(x)
        return x.view(x.size(0), -1)
