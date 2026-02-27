"""
Main Experiment Runner
Trains and benchmarks Hybrid QNN vs Classical Baseline on a chosen dataset.

Usage:
    python run_experiment.py --dataset iris --epochs 30
    python run_experiment.py --dataset breast_cancer --epochs 50 --binary
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_utils  import load_dataset
from utils.train_utils import train_model, evaluate_model
from utils.plot_utils  import plot_training_curves, plot_benchmark_bar
from models.hybrid_qnn import HybridQNN, ClassicalBaselineNN

os.makedirs("results", exist_ok=True)


def main(args):
    print("=" * 60)
    print("   Hybrid Quantum-Classical Neural Network Experiment")
    print("=" * 60)

    # ── Load Data ──────────────────────────────────────────────
    train_loader, test_loader, input_dim, n_classes = load_dataset(
        name=args.dataset,
        binary=args.binary
    )

    # ── Initialise Models ──────────────────────────────────────
    print("\n[1/4] Initialising models...")
    qnn_model       = HybridQNN(input_dim, n_classes)
    classical_model = ClassicalBaselineNN(input_dim, n_classes)

    qnn_params       = sum(p.numel() for p in qnn_model.parameters())
    classical_params = sum(p.numel() for p in classical_model.parameters())
    print(f"  Hybrid QNN parameters:       {qnn_params}")
    print(f"  Classical Baseline params:   {classical_params}")

    # ── Train QNN ──────────────────────────────────────────────
    print(f"\n[2/4] Training Hybrid QNN for {args.epochs} epochs...")
    qnn_loss, qnn_acc = train_model(qnn_model, train_loader, n_epochs=args.epochs, lr=args.lr)

    # ── Train Classical Baseline ───────────────────────────────
    print(f"\n[3/4] Training Classical Baseline for {args.epochs} epochs...")
    cl_loss, cl_acc = train_model(classical_model, train_loader, n_epochs=args.epochs, lr=args.lr)

    # ── Evaluate ───────────────────────────────────────────────
    print("\n[4/4] Evaluating on test set...")
    print("  Hybrid QNN       → ", end="")
    qnn_test_acc = evaluate_model(qnn_model, test_loader)

    print("  Classical Model  → ", end="")
    cl_test_acc = evaluate_model(classical_model, test_loader)

    # ── Results Summary ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Dataset          : {args.dataset}")
    print(f"  Epochs           : {args.epochs}")
    print(f"  Hybrid QNN Acc   : {qnn_test_acc*100:.2f}%")
    print(f"  Classical Acc    : {cl_test_acc*100:.2f}%")
    delta = (qnn_test_acc - cl_test_acc) * 100
    winner = "Hybrid QNN" if delta >= 0 else "Classical Baseline"
    print(f"  Difference       : {abs(delta):.2f}% in favour of {winner}")
    print("=" * 60)

    # ── Save Plots ─────────────────────────────────────────────
    plot_training_curves(qnn_loss, qnn_acc, cl_loss, cl_acc)
    plot_benchmark_bar(qnn_test_acc, cl_test_acc)
    print("\nAll results saved to /results/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid QNN Experiment")
    parser.add_argument("--dataset", type=str,   default="iris",
                        choices=["iris", "breast_cancer"],
                        help="Dataset to use")
    parser.add_argument("--epochs",  type=int,   default=30,
                        help="Number of training epochs")
    parser.add_argument("--lr",      type=float, default=0.01,
                        help="Learning rate")
    parser.add_argument("--binary",  action="store_true",
                        help="Use binary classification only")
    args = parser.parse_args()
    main(args)
