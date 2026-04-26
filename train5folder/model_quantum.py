import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ComplexConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super(ComplexConv1d, self).__init__()
        self.conv_real = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False)
        self.conv_imag = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False)
        
    def forward(self, x_real, x_imag):
        # (a+bi)(c+di) = (ac-bd) + i(ad+bc)
        # Interference pattern
        out_real = self.conv_real(x_real) - self.conv_imag(x_imag)
        out_imag = self.conv_real(x_imag) + self.conv_imag(x_real)
        return out_real, out_imag

class QuantumEntanglementLayer(nn.Module):
    """
    Simulates Entanglement via dense channel mixing in the complex domain.
    Modeled as a Unitary Rotation (if weights constrained) but here learned.
    """
    def __init__(self, channels):
        super(QuantumEntanglementLayer, self).__init__()
        self.mix_real = nn.Conv1d(channels, channels, 1, bias=False) # 1x1 Conv is dense across channels
        self.mix_imag = nn.Conv1d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x_real, x_imag):
        # Dense mixing
        out_real = self.mix_real(x_real) - self.mix_imag(x_imag)
        out_imag = self.mix_real(x_imag) + self.mix_imag(x_real)
        
        # Normalize (Preserve Quantum State Norm largely)
        # Separate BN for real/imag is standard in CVNN
        out_real = self.bn(out_real)
        out_imag = self.bn(out_imag)
        
        # Non-linearity: ModReLU or CReLU. We use CReLU (ReLU on both parts)
        return F.relu(out_real), F.relu(out_imag)

class QuantumBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(QuantumBlock, self).__init__()
        padding = kernel_size // 2
        
        self.conv = ComplexConv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.entangle = QuantumEntanglementLayer(out_channels)
        
        # Residual connection
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = ComplexConv1d(in_channels, out_channels, 1, stride, 0)

    def forward(self, x_real, x_imag):
        identity_real, identity_imag = x_real, x_imag
        
        out_real, out_imag = self.conv(x_real, x_imag)
        out_real, out_imag = self.entangle(out_real, out_imag)
        
        if self.downsample is not None:
            identity_real, identity_imag = self.downsample(x_real, x_imag)
            
        return out_real + identity_real, out_imag + identity_imag

class QuantumInspiredNN(nn.Module):
    def __init__(self, input_channels=8, num_classes=5, num_filters=32):
        super(QuantumInspiredNN, self).__init__()
        
        # 1. Classical-to-Quantum Encoding (Superposition Creation)
        # We start with real ECG. We project to Complex space.
        # Fast Stem (Stride 2 + MaxPool) -> 4x reduction for SPEED
        self.stem_real = nn.Conv1d(input_channels, num_filters, 7, stride=2, padding=3)
        self.stem_imag = nn.Conv1d(input_channels, num_filters, 7, stride=2, padding=3)
        self.pool = nn.MaxPool1d(3, stride=2, padding=1)
        
        # 2. Quantum Interference Blocks
        self.q1 = QuantumBlock(num_filters, 64, stride=2)   # 2000->500->250 
        self.q2 = QuantumBlock(64, 128, stride=2)           # 250->125
        self.q3 = QuantumBlock(128, 128, stride=1)
        
        # 3. Measurement Layer (Collapse Wavefunction)
        # Measure magnitude: |z| = sqrt(a^2 + b^2)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # Prepare Superposition (Real signal maps to Real/Imag parts learns phase)
        x_real = self.stem_real(x)
        x_imag = self.stem_imag(x) # Initially, phase might be learned
        
        # Initial Pool
        x_real = self.pool(x_real)
        x_imag = self.pool(x_imag)
        
        # Quantum Processing
        x_real, x_imag = self.q1(x_real, x_imag)
        x_real, x_imag = self.q2(x_real, x_imag)
        x_real, x_imag = self.q3(x_real, x_imag)
        
        # Measurement (Global Average Pooling on Real/Imag then Magnitude)
        x_real = torch.mean(x_real, dim=2)
        x_imag = torch.mean(x_imag, dim=2)
        
        # Magnitude (Energy)
        energy = torch.sqrt(x_real**2 + x_imag**2 + 1e-8)
        
        out = self.fc(energy)
        return out
