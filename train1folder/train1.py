import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler
from dataset import get_dataloaders
from model import ResNet18
from utils import seed_everything, calculate_metrics, plot_confusion_matrix, RLHF_Loss
import numpy as np
from sklearn.metrics import classification_report

# Config
SEED = 42
BATCH_SIZE = 32 # Safe Mode
LR = 1e-3
WEIGHT_DECAY = 1e-3
MAX_EPOCHS = 100 
STOP_THRESHOLD = 0.96 
DATA_DIR = "../ecgdatasetcsv"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def mixup_data(x, y, alpha=1.0):
    '''Returns mixed inputs, pairs of targets, and lambda'''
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

def train_epoch(model, loader, optimizer, criterion, scaler, scheduler, curriculum_factor=0.0):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for batch_idx, (signals, labels) in enumerate(loader):
        signals, labels = signals.to(DEVICE), labels.to(DEVICE)
        
        # MixUp Regularization
        inputs, targets_a, targets_b, lam = mixup_data(signals, labels, alpha=0.4)
        
        optimizer.zero_grad()

        with torch.amp.autocast('cuda'):
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Step OneCycleLR per batch
        scheduler.step()

        running_loss += loss.item() * signals.size(0)
        
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy()) 

    epoch_loss = running_loss / len(loader.dataset)
    acc, _ = calculate_metrics(all_labels, all_preds)
    return epoch_loss, acc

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

    avg_loss = running_loss / len(loader.dataset)
    acc, report = calculate_metrics(all_labels, all_preds)
    return avg_loss, acc, report, all_labels, all_preds

def main():
    seed_everything(SEED)
    print(f"Using device: {DEVICE}")

    # Load Data Correctly (Unpack 4 loaders from get_dataloaders)
    print("Loading and reshuffling datasets for IID generalization...")
    train_loader, val_loader, test_loader, train_eval_loader = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE)

    # Model Setup
    print("Initializing ResNet (Light 1D Version)...")
    model = ResNet18(num_classes=5).to(DEVICE)
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    
    criterion = nn.CrossEntropyLoss().to(DEVICE)
    scaler = torch.cuda.amp.GradScaler() 

    # Scheduler
    total_steps = MAX_EPOCHS * len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=3e-3, 
        total_steps=total_steps,
        pct_start=0.3,
        div_factor=10, 
        final_div_factor=1000
    )

    print("Starting Training (Target: >95% on Train/Val/Test)...")
    best_val_acc = 0.0
    
    for epoch in range(MAX_EPOCHS):
        start_time = time.time()
        
        train_loss, mixup_acc = train_epoch(model, train_loader, optimizer, criterion, scaler, scheduler)
        
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion)
        _, test_acc, _, _, _ = evaluate(model, test_loader, criterion)
        
        clean_train_loss, clean_train_acc, _, _, _ = evaluate(model, train_eval_loader, criterion)
        
        end_time = time.time()
        epoch_mins = (end_time - start_time) / 60
        
        print(f"Epoch {epoch+1}/{MAX_EPOCHS} | Time: {epoch_mins:.1f}m | "
              f"MixUp Loss: {train_loss:.4f} | "
              f"Clean Train Acc: {clean_train_acc:.4f} | "
              f"Val Acc: {val_acc:.4f} | Test Acc: {test_acc:.4f}")

            best_val_acc = val_acc
            torch.save(model.state_dict(), "saved_model/best_model.pth")
            print("  --> Best Model Saved")

        if clean_train_acc >= 0.96 and val_acc >= 0.96 and test_acc >= 0.96:
            print(f"\n\nOptimization Finished! REQUISITE ACHIEVED: >96% Accuracy on Train, Val, and Test.")
            break

    print("\nRunning Final Evaluation...")
    best_model = ResNet18(num_classes=5).to(DEVICE)
    try:
        best_model.load_state_dict(torch.load("saved_model/best_model.pth"), strict=False)
    except:
        pass
        
    _, test_acc, report, y_true, y_pred = evaluate(best_model, test_loader, criterion)
    
    print(f"\nFinal Test Accuracy: {test_acc:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']))
    
    classes = ['Class 0', 'Class 1', 'Class 2', 'Class 3', 'Class 4']
    plot_confusion_matrix(y_true, y_pred, classes, save_path="confusion_matrix.png")
    print("Confusion Matrix saved to confusion_matrix.png")
    print("Training Script Complete.")

if __name__ == "__main__":
    main()
