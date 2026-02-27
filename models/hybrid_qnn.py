"""
Hybrid Quantum-Classical Neural Network
Architecture:
  Classical encoder → Quantum circuit layer → Classical decoder

The classical encoder compresses input features to N_QUBITS dimensions.
The quantum circuit acts as a non-linear feature transformer.
The classical decoder maps quantum measurements to class probabilities.
"""

import torch
import torch.nn as nn
from models.quantum_circuit import QuantumLayer, N_QUBITS


class HybridQNN(nn.Module):
    """
    Hybrid QNN for binary or multi-class classification.

    Architecture:
        Input → Linear(input_dim, N_QUBITS) → ReLU
              → QuantumLayer (N_QUBITS → N_QUBITS)
              → Linear(N_QUBITS, n_classes) → Softmax
    """

    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()

        # Classical pre-processing encoder
        self.classical_encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, N_QUBITS),
            nn.Tanh()  # Tanh squashes inputs to [-1, 1] for stable angle encoding
        )

        # Quantum circuit layer
        self.quantum_layer = QuantumLayer()

        # Classical post-processing decoder
        self.classical_decoder = nn.Sequential(
            nn.Linear(N_QUBITS, n_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        x = self.classical_encoder(x)   # Classical compression
        x = self.quantum_layer(x)        # Quantum feature transformation
        x = self.classical_decoder(x)    # Classical classification head
        return x


class ClassicalBaselineNN(nn.Module):
    """
    Pure classical equivalent for benchmarking against the Hybrid QNN.
    Same parameter budget, no quantum layer.
    """

    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, N_QUBITS),
            nn.ReLU(),
            nn.Linear(N_QUBITS, N_QUBITS),
            nn.ReLU(),
            nn.Linear(N_QUBITS, n_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.net(x)
