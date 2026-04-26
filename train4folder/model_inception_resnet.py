import torch
import torch.nn as nn
import torch.nn.functional as F

class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_channels, bottleneck_channels=32, kernel_sizes=[9, 19, 39]):
        super(InceptionModule, self).__init__()
        
        # Bottleneck
        self.use_bottleneck = in_channels > 1
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            self.bn_bottleneck = nn.BatchNorm1d(bottleneck_channels)
            curr_in_channels = bottleneck_channels
        else:
            self.bottleneck = nn.Identity()
            self.bn_bottleneck = nn.Identity()
            curr_in_channels = in_channels
            
        # Parallel Convolutions
        self.convs = nn.ModuleList()
        for k in kernel_sizes:
            padding = k // 2
            self.convs.append(
                nn.Sequential(
                    nn.Conv1d(curr_in_channels, out_channels, kernel_size=k, padding=padding, bias=False),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU()
                )
            )
            
        # MaxPool Branch
        self.maxpool = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        if self.use_bottleneck:
            x_bottleneck = self.bn_bottleneck(self.bottleneck(x))
            x_bottleneck = F.relu(x_bottleneck)
        else:
            x_bottleneck = x
            
        outputs = []
        for conv in self.convs:
            outputs.append(conv(x_bottleneck))
            
        outputs.append(self.maxpool(x))
        return torch.cat(outputs, dim=1)

class InceptionResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale=0.1):
        super(InceptionResNetBlock, self).__init__()
        self.scale = scale
        # Inception Module expansion: 3 convs + 1 pool = 4 branches
        # We want final output channels to match in_channels for residual addition
        # So each branch should have out_channels // 4 filters
        
        branch_channels = out_channels // 4
        self.inception = InceptionModule(in_channels, branch_channels)
        
        # 1x1 Conv to match dimensions if needed, or strictly enforce In==Out
        # Inception output will be branch_channels * 4 = out_channels
        self.conv_1x1 = nn.Conv1d(out_channels, in_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(in_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.inception(x)
        out = self.conv_1x1(out)
        out = self.bn(out)
        
        # Residual Scaling (Important for very deep InceptionResNets)
        out = out * self.scale + residual
        out = self.relu(out)
        return out

class InceptionResNet(nn.Module):
    def __init__(self, input_channels=8, num_classes=5, num_filters=32, depth=6):
        super(InceptionResNet, self).__init__()
        
        # 1. High-Speed Stem (Stride 4)
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, num_filters, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        
        # 2. Deep InceptionResNet Blocks
        # InceptionResNet keeps dimensions constant mainly
        self.blocks = nn.ModuleList()
        current_channels = num_filters # 32
        
        # Expand channels initially to allow rich features
        self.entry_flow = nn.Sequential(
            nn.Conv1d(num_filters, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        current_channels = 128
        
        for _ in range(depth):
            self.blocks.append(InceptionResNetBlock(current_channels, current_channels, scale=0.1))
            
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(current_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.entry_flow(x)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x
