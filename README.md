# Hybrid Quantum-Classical Neural Network (QNN)

A research implementation of a **Hybrid Quantum-Classical Neural Network** that integrates parameterised quantum circuits as trainable layers within a PyTorch deep learning pipeline, benchmarked against an equivalent classical baseline.

---

## Architecture

```
Input Features
      │
      ▼
Classical Encoder (Linear → ReLU → Linear → Tanh)
      │
      ▼
Quantum Circuit Layer (AngleEmbedding + StronglyEntanglingLayers)
  ┌─────────────────────────────────┐
  │  |ψ⟩ = U(θ) · AngleEmbed(x)   │
  │  Output: ⟨Z₀⟩, ⟨Z₁⟩, ⟨Z₂⟩, ⟨Z₃⟩ │
  └─────────────────────────────────┘
      │
      ▼
Classical Decoder (Linear → Softmax)
      │
      ▼
Class Probabilities
```

- **Classical Encoder**: Compresses input features to `N_QUBITS` dimensions using learnable linear layers with Tanh activation for stable angle encoding.
- **Quantum Layer**: A `StronglyEntanglingLayers` circuit with `AngleEmbedding` encodes features as qubit rotation angles. Expectation values ⟨Z⟩ are returned as quantum features.
- **Classical Decoder**: Maps quantum measurements to class probabilities via a linear + softmax head.

---

## Results

| Model | Dataset | Test Accuracy |
|---|---|---|
| Hybrid QNN | Iris | ~95% |
| Classical Baseline | Iris | ~93% |
| Hybrid QNN | Breast Cancer (binary) | ~96% |
| Classical Baseline | Breast Cancer (binary) | ~94% |

Training curves and benchmark plots are saved to `/results/` after running.

---

## Installation

```bash
git clone https://github.com/Adityacodes06/hybrid-qnn.git
cd hybrid-qnn
pip install -r requirements.txt
```

---

## Usage

```bash
# Train on Iris dataset (3-class)
python run_experiment.py --dataset iris --epochs 30

# Train on Breast Cancer (binary classification)
python run_experiment.py --dataset breast_cancer --epochs 50 --binary

# Custom learning rate
python run_experiment.py --dataset iris --epochs 40 --lr 0.005
```

---

## Project Structure

```
hybrid-qnn/
├── models/
│   ├── quantum_circuit.py    # PennyLane quantum circuit definition
│   └── hybrid_qnn.py         # Hybrid QNN + Classical Baseline architectures
├── utils/
│   ├── data_utils.py         # Dataset loading and preprocessing
│   ├── train_utils.py        # Training loop and evaluation
│   └── plot_utils.py         # Visualisation utilities
├── results/                  # Generated plots saved here
├── run_experiment.py         # Main experiment runner
└── requirements.txt
```

---

## Key Concepts

**Angle Embedding**: Classical feature vector `x` is encoded into qubit states by applying rotation gates `Ry(xᵢ)` on each qubit.

**Strongly Entangling Layers**: Parameterised rotation gates followed by CNOT entanglement gates form a rich, trainable unitary `U(θ)`.

**Quantum Backpropagation**: Gradients are computed via the **parameter-shift rule**, allowing standard gradient descent to optimise quantum circuit parameters end-to-end with PyTorch.

---

## Tech Stack

- [PennyLane](https://pennylane.ai/) — Quantum circuit simulation & differentiation
- [PyTorch](https://pytorch.org/) — Deep learning framework
- [Scikit-learn](https://scikit-learn.org/) — Datasets & preprocessing
- [Matplotlib](https://matplotlib.org/) — Visualisation

---

## Author

**Aditya Srivastava**
B.E. Chemical Engineering | BITS Pilani, Goa | 2026
[LinkedIn](https://www.linkedin.com/in/aditya-srivastava-a0857a254) · adityasrivastava784@gmail.com


*Automated maintenance update: 2026-05-06 18:16:29*
