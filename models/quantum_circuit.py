"""
Quantum Circuit Layer
Defines the parameterised quantum circuit used as a trainable layer in the QNN.
Uses PennyLane with the default.qubit simulator backend.
"""

import pennylane as qml
import torch
import torch.nn as nn
import numpy as np

N_QUBITS = 4
N_LAYERS = 2

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    """
    Parameterised quantum circuit with:
    - AngleEmbedding: encodes classical input features as rotation angles
    - StronglyEntanglingLayers: trainable layers with entanglement
    - Measurement: expectation values of Pauli-Z on each qubit
    """
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class QuantumLayer(nn.Module):
    """
    Wraps the quantum circuit as a PyTorch nn.Module.
    Weights are learnable parameters updated via standard backpropagation.
    """

    def __init__(self):
        super().__init__()
        weight_shapes = qml.StronglyEntanglingLayers.shape(
            n_layers=N_LAYERS, n_wires=N_QUBITS
        )
        self.weights = nn.Parameter(
            torch.tensor(
                np.random.uniform(-np.pi, np.pi, weight_shapes),
                dtype=torch.float32
            )
        )

    def forward(self, x):
        # Process each sample in the batch individually
        out = torch.stack([
            torch.stack(quantum_circuit(x[i], self.weights))
            for i in range(x.shape[0])
        ])
        return out
