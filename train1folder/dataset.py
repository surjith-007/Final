import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample
from sklearn.model_selection import train_test_split
from utils import standardize_signal

# Fixed sequence length for model input
SEQ_LENGTH = 2000 

class ECGDataset(Dataset):
    def __init__(self, file_list, labels, augment=False, cache=False):
        """
        Args:
            file_list (list): List of file paths.
            labels (list): List of corresponding labels.
            augment (bool): Whether to apply data augmentation.
            cache (bool): Unused, kept for API compatibility. System forced to disk mode.
        """
        self.file_list = file_list
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.file_list)

    def load_csv(self, path):
        try:
            # Optimize: Engine 'c' is default. 
            df = pd.read_csv(path)
            data = df.values.astype(np.float32) 
            return data.T 
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return np.zeros((8, SEQ_LENGTH), dtype=np.float32)

    def apply_augmentation(self, signal):
        channels, length = signal.shape
        
        # 1. Random Scaling
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.8, 1.2)
            signal = signal * scale

        # 2. Gaussian Noise
        if np.random.rand() < 0.3:
            noise = np.random.normal(0, 0.05, signal.shape).astype(np.float32)
            signal = signal + noise
        
        # 3. Time Shift (Non-wrapping roll with padding)
        if np.random.rand() < 0.5:
            shift = np.random.randint(-100, 100)
            if shift > 0:
                signal = np.pad(signal[:, :-shift], ((0,0), (shift, 0)), mode='edge')
            elif shift < 0:
                signal = np.pad(signal[:, -shift:], ((0,0), (0, -shift)), mode='edge')

        return signal

    def process_signal(self, signal):
        # Fix signal length to SEQ_LENGTH using Signal Resampling (Fourier Method)
        channels, length = signal.shape
        
        if length == SEQ_LENGTH:
            return signal
            
        new_signal = resample(signal, SEQ_LENGTH, axis=1)
        return new_signal.astype(np.float32)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        label = self.labels[idx]

        signal = self.load_csv(file_path) # [8, Time]
        
        # Standardize (Z-score)
        signal = standardize_signal(signal)

        # Augment
        if self.augment:
            signal = self.apply_augmentation(signal)

        # Fix Length
        signal = self.process_signal(signal)

        return torch.tensor(signal, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

def get_dataloaders(root_dir, batch_size=32, num_workers=0):
    """
    Loads ALL data and performs a random stratified split (80/10/10).
    Returns: train_loader, val_loader, test_loader, train_eval_loader
    """
    all_files = []
    all_labels = []
    classes = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']
    
    print("Scanning data for Stratified Split...")
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".csv"):
                parent = os.path.basename(root)
                if parent in classes:
                    label = classes.index(parent)
                    all_files.append(os.path.join(root, file))
                    all_labels.append(label)
    
    print(f"Found {len(all_files)} samples.")
    
    if len(all_files) < 10:
        print("Warning: Not enough data for split. Using simple split.")
        X_train, X_temp, y_train, y_temp = all_files, [], all_labels, []
        X_val, X_test, y_val, y_test = [], [], [], []
    else:
        # Stratified Split 80/10/10
        X_train, X_temp, y_train, y_temp = train_test_split(all_files, all_labels, test_size=0.2, stratify=all_labels, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    
    print(f"Split: Train={len(X_train)} Val={len(X_val)} Test={len(X_test)}")
    
    # SAFETY: cache=False, pin_memory=False to prevent Windows DLL crashes
    train_ds = ECGDataset(X_train, y_train, augment=True, cache=False)
    val_ds = ECGDataset(X_val, y_val, augment=False, cache=False)
    test_ds = ECGDataset(X_test, y_test, augment=False, cache=False)
    # clean train for metrics
    train_eval_ds = ECGDataset(X_train, y_train, augment=False, cache=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    
    return train_loader, val_loader, test_loader, train_eval_loader

# Backward compatibility (if imported elsewhere, though train.py uses plural now)
def get_dataloader(root_dir, split, batch_size=32, augment=False, num_workers=0):
    return get_dataloaders(root_dir, batch_size, num_workers)[0]
