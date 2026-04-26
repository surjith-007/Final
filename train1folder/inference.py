import torch
import numpy as np
import pandas as pd
import argparse
import os
from scipy.signal import resample
from model import ResNet18 # Ensure model.py defines this
from utils import standardize_signal

# Config should match training
SEQ_LENGTH = 2000
CLASSES = ['Normal', 'MI', 'Cardiomyopathy', 'BBB', 'Dysrhythmia']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_and_preprocess(path):
    """
    Load CSV and preprocess to match training pipeline (Interpolation/Resample).
    """
    try:
        df = pd.read_csv(path)
        data = df.values.astype(np.float32).T # [Channels, Time]
        
        # Standardize (Z-score) per channel
        data = standardize_signal(data)
        
        # Fix Length using Resample (Fourier method, matching dataset.py)
        channels, length = data.shape
        if length != SEQ_LENGTH:
            data = resample(data, SEQ_LENGTH, axis=1)
            
        return data.astype(np.float32)
        
    except Exception as e:
        print(f"Error processing {path}: {e}")
        return None

def predict(model_path, file_path):
    # Load Model architecture
    model = ResNet18(num_classes=len(CLASSES))
    
    # Load Weights
    # Handle both 'state_dict' direct save or 'best_model.pth' container
    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        # Fix for compiled models prefix
        new_state_dict = {}
        for k, v in checkpoint.items():
            if k.startswith("_orig_mod."):
                new_state_dict[k[10:]] = v
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    model.to(DEVICE)
    model.eval()
    
    # Preprocess Input
    signal = load_and_preprocess(file_path)
    if signal is None:
        return
        
    # Prepare Batch [1, C, L]
    tensor_input = torch.from_numpy(signal).unsqueeze(0).to(DEVICE)
    
    # Inference
    with torch.no_grad():
        outputs = model(tensor_input)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)
        
    class_name = CLASSES[pred_idx.item()]
    conf_score = confidence.item() * 100
    
    print(f"\nPrediction for {os.path.basename(file_path)}:")
    print(f"  Class:      {class_name.upper()}")
    print(f"  Confidence: {conf_score:.2f}%")
    print("-" * 30)
    
    # Print all probs
    for i, cls in enumerate(CLASSES):
        print(f"  {cls}: {probs[0][i].item()*100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECG Inference Script")
    parser.add_argument("file_path", type=str, help="Path to the ECG CSV file")
    parser.add_argument("--model", type=str, default="best_model.pth", help="Path to trained model")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.file_path):
        print("Error: File not found.")
    elif not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found. Train usage: python train.py")
    else:
        predict(args.model, args.file_path)
