"""Train a neural network model on simulation data."""
import numpy as np
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class TicTacToeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 9),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        return self.net(x)

def train_model(data_path="data.csv", model_path="model.pt", epochs=500, batch_size=64):
    # Load data
    print("Loading data...")
    X, y = [], []
    with open(data_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            X.append([float(x) for x in row[:9]])
            y.append([float(x) for x in row[9:]])
    X, y = np.array(X), np.array(y)
    
    # Shuffle data
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    
    # Train/val split
    split = int(0.9 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Training samples: {len(X_train):,}, Validation samples: {len(X_val):,}")
    
    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    
    # Model with optimized training
    model = TicTacToeNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.KLDivLoss(reduction='batchmean')
    
    print(f"Training for {epochs} epochs...")
    best_val_loss = float('inf')
    patience, patience_counter = 50, 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred.log(), yb)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
            # Accuracy: check if predicted move is among optimal moves
            pred_moves = pred.argmax(dim=1)
            optimal_moves = (yb > 0)
            train_correct += optimal_moves[range(len(pred_moves)), pred_moves].sum().item()
            train_total += len(pred_moves)
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_loss += criterion(pred.log(), yb).item()
                
                pred_moves = pred.argmax(dim=1)
                optimal_moves = (yb > 0)
                val_correct += optimal_moves[range(len(pred_moves)), pred_moves].sum().item()
                val_total += len(pred_moves)
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
        
        if (epoch + 1) % 25 == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}: loss={train_loss:.4f}/{val_loss:.4f}, acc={train_acc:.1f}%/{val_acc:.1f}%, lr={lr:.6f}")
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Final evaluation
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    final_correct, final_total = 0, 0
    with torch.no_grad():
        for xb, yb in DataLoader(TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y)), batch_size=256):
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            pred_moves = pred.argmax(dim=1)
            optimal_moves = (yb > 0)
            final_correct += optimal_moves[range(len(pred_moves)), pred_moves].sum().item()
            final_total += len(pred_moves)
    
    print(f"\nFinal accuracy: {100*final_correct/final_total:.2f}% ({final_correct}/{final_total} optimal moves)")
    print(f"Model saved to {model_path}")
    return model

if __name__ == "__main__":
    train_model()

