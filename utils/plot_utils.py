"""
Visualisation Utilities
Plots training curves and benchmark comparisons between QNN and classical baseline.
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures


def plot_training_curves(
    qnn_loss, qnn_acc,
    classical_loss, classical_acc,
    save_path: str = "results/training_curves.png"
):
    """Plot and save loss + accuracy curves for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Hybrid QNN vs Classical Baseline", fontsize=14, fontweight="bold")

    epochs = range(1, len(qnn_loss) + 1)

    # Loss curves
    axes[0].plot(epochs, qnn_loss,       label="Hybrid QNN",        color="#6C63FF", linewidth=2)
    axes[0].plot(epochs, classical_loss, label="Classical Baseline", color="#FF6584", linewidth=2, linestyle="--")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[1].plot(epochs, [a * 100 for a in qnn_acc],       label="Hybrid QNN",        color="#6C63FF", linewidth=2)
    axes[1].plot(epochs, [a * 100 for a in classical_acc], label="Classical Baseline", color="#FF6584", linewidth=2, linestyle="--")
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {save_path}")
    plt.close()


def plot_benchmark_bar(
    qnn_test_acc: float,
    classical_test_acc: float,
    save_path: str = "results/benchmark_comparison.png"
):
    """Plot final test accuracy bar chart comparison."""
    fig, ax = plt.subplots(figsize=(6, 5))

    models = ["Hybrid QNN", "Classical Baseline"]
    accs   = [qnn_test_acc * 100, classical_test_acc * 100]
    colors = ["#6C63FF", "#FF6584"]

    bars = ax.bar(models, accs, color=colors, width=0.4, edgecolor="white", linewidth=1.5)

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{acc:.1f}%",
            ha="center", va="bottom", fontweight="bold", fontsize=12
        )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Test Accuracy: Hybrid QNN vs Classical Baseline", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Benchmark chart saved to {save_path}")
    plt.close()
