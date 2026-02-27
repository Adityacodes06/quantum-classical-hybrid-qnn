"""
Data Utilities
Loads and preprocesses datasets for QNN training.
Uses scikit-learn datasets for quick benchmarking.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(name: str = "iris", test_size: float = 0.2, binary: bool = False):
    """
    Load a dataset and return PyTorch DataLoaders.

    Args:
        name:      'iris' or 'breast_cancer'
        test_size: fraction for test split
        binary:    if True, reduce to 2-class problem (for iris: class 0 vs 1)

    Returns:
        train_loader, test_loader, input_dim, n_classes
    """
    if name == "iris":
        data = load_iris()
    elif name == "breast_cancer":
        data = load_breast_cancer()
    else:
        raise ValueError(f"Unknown dataset: {name}")

    X, y = data.data, data.target

    if binary:
        mask = y < 2
        X, y = X[mask], y[mask]
        n_classes = 2
    else:
        n_classes = len(np.unique(y))

    # Normalise features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Convert to tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test  = torch.tensor(X_test,  dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test  = torch.tensor(y_test,  dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test,  y_test),  batch_size=16, shuffle=False)

    input_dim = X_train.shape[1]
    print(f"Dataset: {name} | Samples: {len(X)} | Features: {input_dim} | Classes: {n_classes}")

    return train_loader, test_loader, input_dim, n_classes
