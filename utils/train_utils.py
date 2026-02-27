"""
Training & Evaluation Utilities
Handles training loop, accuracy computation, and loss tracking.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple
import time


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    n_epochs: int = 30,
    lr: float = 0.01
) -> Tuple[list, list]:
    """
    Train a model and return loss and accuracy history.

    Returns:
        loss_history, accuracy_history
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    loss_history = []
    acc_history  = []

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        correct    = 0
        total      = 0
        t0         = time.time()

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(y_batch)
            correct    += (preds.argmax(dim=1) == y_batch).sum().item()
            total      += len(y_batch)

        avg_loss = epoch_loss / total
        accuracy = correct / total
        elapsed  = time.time() - t0

        loss_history.append(avg_loss)
        acc_history.append(accuracy)

        print(f"Epoch {epoch+1:>3}/{n_epochs} | Loss: {avg_loss:.4f} | "
              f"Acc: {accuracy*100:.1f}% | Time: {elapsed:.1f}s")

    return loss_history, acc_history


def evaluate_model(model: nn.Module, test_loader: DataLoader) -> float:
    """Evaluate model on test set and return accuracy."""
    model.eval()
    correct = 0
    total   = 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds    = model(X_batch)
            correct += (preds.argmax(dim=1) == y_batch).sum().item()
            total   += len(y_batch)

    accuracy = correct / total
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    return accuracy
