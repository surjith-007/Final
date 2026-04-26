import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def seed_everything(seed=42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def standardize_signal(signal):
    """Standardize the signal (Z-score normalization) per lead."""
    # signal shape: [channels, length] or [length, channels]
    # We assume [channels, length] for PyTorch convention later, but let's handle 1D arrays too
    if isinstance(signal, np.ndarray):
        mean = np.mean(signal, axis=-1, keepdims=True)
        std = np.std(signal, axis=-1, keepdims=True) + 1e-8
        return (signal - mean) / std
    return signal

def calculate_metrics(y_true, y_pred, y_prob=None):
    """Calculates and returns a dictionary of metrics."""
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return acc, report

def plot_confusion_matrix(y_true, y_pred, classes, save_path="confusion_matrix.png"):
    """Plots and saves the confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

class RLHF_Loss(torch.nn.Module):
    """
    RLHF-Inspired Loss:
    - Penalizes over-confidence on wrong predictions.
    - Uses a focal-style weighting based on 'uncertainty' or difficulty.
    """
    def __init__(self, gamma=2.0, alpha=None):
        super(RLHF_Loss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha # Optional class weights

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()
