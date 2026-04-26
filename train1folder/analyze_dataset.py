import os
import glob
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

DATA_DIR = "../ecgdatasetcsv"
CLASSES = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']

def analyze():
    print(f"Analyzing dataset at: {DATA_DIR}")
    print("-" * 50)
    
    all_files = []
    all_labels = []
    
    # 1. Scan
    for root, dirs, files in os.walk(DATA_DIR):
        for file in files:
            if file.endswith(".csv"):
                parent = os.path.basename(root)
                if parent in CLASSES:
                    label = CLASSES.index(parent)
                    all_files.append(os.path.join(root, file))
                    all_labels.append(label)
    
    total = len(all_files)
    print(f"Total Samples Found: {total}")
    
    if total == 0:
        print("No data found!")
        return

    # 2. Class Distribution
    counts = Counter(all_labels)
    print("\nClass Distribution:")
    print(f"{'Class':<15} | {'Count':<8} | {'Frequency':<10}")
    print("-" * 40)
    for idx, name in enumerate(CLASSES):
        count = counts[idx]
        freq = (count / total) * 100
        print(f"{name:<15} | {count:<8} | {freq:.2f}%")
        
    # 3. Split Simulation (80/10/10)
    if total >= 10:
        X_train, X_temp, y_train, y_temp = train_test_split(all_labels, all_labels, test_size=0.2, stratify=all_labels, random_state=42)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
        
        print("\nStratified Split (80/10/10):")
        print(f"Train Set: {len(X_train)} samples")
        print(f"Valid Set: {len(X_val)} samples")
        print(f"Test Set:  {len(X_test)} samples")
    else:
        print("\nNot enough data for split simulation.")

if __name__ == "__main__":
    analyze()
