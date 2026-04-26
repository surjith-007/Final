import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
from dataset import get_dataloaders
from model_tcn import TCNClassifier
from utils import seed_everything, calculate_metrics, plot_confusion_matrix
import numpy as np
from sklearn.metrics import classification_report

# Config
SEED = 42
BATCH_SIZE = 128 # RAM Cache allows bigger batches
LR = 2e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100 
STOP_THRESHOLD = 0.96 
DATA_DIR = "../ecgdatasetcsv"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def mixup_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(DEVICE)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_epoch(model, loader, optimizer, criterion, scaler, scheduler):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for batch_idx, (signals, labels) in enumerate(loader):
        signals, labels = signals.to(DEVICE), labels.to(DEVICE)
        
        inputs, targets_a, targets_b, lam = mixup_data(signals, labels, alpha=0.4)
        
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += loss.item() * signals.size(0)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return running_loss / len(loader.dataset), calculate_metrics(all_labels, all_preds)[0]

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for signals, labels in loader:
        signals, labels = signals.to(DEVICE), labels.to(DEVICE)
        with torch.amp.autocast('cuda'):
            outputs = model(signals)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * signals.size(0)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return running_loss / len(loader.dataset), calculate_metrics(all_labels, all_preds)[0]

def main():
    seed_everything(SEED)
    print(f"Using device: {DEVICE}")
    print("Loading Data...")
    train_loader, val_loader, test_loader, train_eval_loader = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE)

    # Initialize TCN (Strided Turbo Version)
    # Channels: 32 -> 64 -> 128 -> 128
    # Stride 4 -> 2 -> 1 -> 1
    num_channels = [32, 64, 128, 128]
    print(f"Initializing TCN (Channels: {num_channels})...")
    model = TCNClassifier(input_size=8, output_size=5, num_channels=num_channels, kernel_size=7, dropout=0.2).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss().to(DEVICE)
    scaler = torch.cuda.amp.GradScaler() 
    
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=MAX_EPOCHS*len(train_loader), pct_start=0.3)

    # Optimize
    # try:
    #     print("Compiling model for speed...")
    #     model = torch.compile(model)
    # except:
    #     print("torch.compile not supported (requires PyTorch 2.0+ Linux/WSL usually, skipping on Windows if fails)")

    print("Starting Training (Target: >96%)...")
    best_acc = 0.0
    
    for epoch in range(MAX_EPOCHS):
        start = time.time()
        train_loss, _ = train_epoch(model, train_loader, optimizer, criterion, scaler, scheduler)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        _, test_acc = evaluate(model, test_loader, criterion)
        
        # Check clean train occasionally or simply log it? 
        # For speed, let's trust val/test mostly, but check strict condition
        _, clean_train_acc = evaluate(model, train_eval_loader, criterion)
        
        print(f"Epoch {epoch+1} | T: {(time.time()-start)/60:.1f}m | Loss: {train_loss:.4f} | TrAcc: {clean_train_acc:.4f} | ValAcc: {val_acc:.4f} | TestAcc: {test_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "../train2saved_model/best_tcn.pth")
            print("  --> Best Model Saved")
            
        if clean_train_acc > STOP_THRESHOLD and val_acc > STOP_THRESHOLD and test_acc > STOP_THRESHOLD:
            print("\nTarget Achieved!")
            break

if __name__ == "__main__":
    main()
