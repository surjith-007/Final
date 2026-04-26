import torch
import torch.nn as nn
import torch.nn.functional as F

class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_channels, bottleneck_channels=32, kernel_sizes=[9, 19, 39]):
        super(InceptionModule, self).__init__()
        
        # Bottleneck (1x1 Conv) to reduce dimensions before parallel convs
        # Only use bottleneck if input > 1
        self.use_bottleneck = in_channels > 1
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            curr_in_channels = bottleneck_channels
        else:
            self.bottleneck = nn.Identity()
            curr_in_channels = in_channels
            
        # Parallel Convolutions
        self.convs = nn.ModuleList()
        for k in kernel_sizes:
            # Padding = same
            padding = k // 2
            self.convs.append(
                nn.Conv1d(curr_in_channels, out_channels, kernel_size=k, padding=padding, bias=False)
            )
            
        # Parallel MaxPool branch (usually followed by 1x1 conv)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        
        self.bn = nn.BatchNorm1d(out_channels * 4) # 3 convs + 1 pool
        self.relu = nn.ReLU()

    def forward(self, x):
        input_tensor = x
        x_bottleneck = self.bottleneck(x)
        
        outputs = []
        # Convs
        for conv in self.convs:
            outputs.append(conv(x_bottleneck))
            
        # MaxPool Branch
        pool_out = self.maxpool(input_tensor)
        pool_out = self.pool_conv(pool_out)
        outputs.append(pool_out)
        
        # Concat
        x = torch.cat(outputs, dim=1)
        x = self.bn(x)
        x = self.relu(x)
        return x

class InceptionResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bottleneck_channels=32, kernel_sizes=[9, 19, 39]):
        super(InceptionResidualBlock, self).__init__()
        
        self.modules_list = nn.ModuleList()
        # 3 Inception Modules per Residual Block
        for i in range(3):
            # Input to first module is in_channels
            # Input to next modules is out_channels * 4
            curr_in = in_channels if i == 0 else out_channels * 4
            self.modules_list.append(
                InceptionModule(curr_in, out_channels, bottleneck_channels, kernel_sizes)
            )
            
        # Shortcut
        # Input: in_channels
        # Output: out_channels * 4 (Final dimension of last module)
        final_dim = out_channels * 4
        
        if in_channels != final_dim:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, final_dim, kernel_size=1, bias=False),
                nn.BatchNorm1d(final_dim)
            )
        else:
            self.shortcut = nn.Identity()
            
        self.relu = nn.ReLU()

    def forward(self, x):
        res = x
        for module in self.modules_list:
            x = module(x)
            
        # Add residual at end of block
        if isinstance(self.shortcut, nn.Identity):
            s = res
        else:
            s = self.shortcut(res)
            
        x = x + s
        x = self.relu(x)
        return x

class InceptionTime(nn.Module):
    def __init__(self, input_channels=8, num_classes=5, num_filters=32, depth=6):
        super(InceptionTime, self).__init__()
        
        # STEM: High-Speed Start
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, num_filters, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        # Stem output is num_filters (32)
        
        # Build Residual Blocks
        # Depth 6 = 2 Blocks of 3
        # Depth 9 = 3 Blocks of 3
        num_blocks = depth // 3
        self.blocks = nn.ModuleList()
        
        current_in = num_filters
        for _ in range(num_blocks):
            self.blocks.append(InceptionResidualBlock(current_in, num_filters))
            current_in = num_filters * 4 # Output of block is expanded 4x
            
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(current_in, num_classes)

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x
