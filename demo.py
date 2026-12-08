"""Generate the three transformation figures for the Day 1 workbook."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from transform import matmul_loops, plot_transform, Matrix, Vector


def main():
    # Resolve relative to this script, not the terminal's working directory.
    figures_dir = Path(__file__).resolve().parent / "figures"
    figures_dir.mkdir(exist_ok=True)

    # 1. Identity (before) and the workbook matrix (after).
    identity = np.eye(2)
    A = np.array([[2, 1], [0, 1]])

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.5), sharex=True, sharey=True,
        layout="constrained"
    )
    plot_transform(identity, axes[0], "Before: identity")
    plot_transform(A, axes[1], "After: A = [[2, 1], [0, 1]]")
    fig.savefig(figures_dir / "example_A.png", dpi=150)
    plt.close(fig)

    # 2. Compare the two orders of composition.
    # Use lists with the pure-Python matmul_loops function.
    R = [[0.0, -1], [1, 0]]  # 90-degree counterclockwise rotation
    Sh = [[1.0, 1], [0, 1]]  # Horizontal shear with factor 1
    R_Sh = matmul_loops(R, Sh)
    Sh_R = matmul_loops(Sh, R)

    fig, axes = plt.subplots(
        2, 2, figsize=(8, 8), sharex=True, sharey=True,
        layout="constrained"
    )
    plot_transform(R, axes[0, 0], "R: rotation")
    plot_transform(Sh, axes[0, 1], "Sh: horizontal shear")
    plot_transform(R_Sh, axes[1, 0], "R · Sh: shear, then rotate")
    plot_transform(Sh_R, axes[1, 1], "Sh · R: rotate, then shear")
    fig.savefig(figures_dir / "composition.png", dpi=150)
    plt.close(fig)

    # 3. Show a rank-1 transformation.
    singular = [[1, 2], [2, 4]]
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    plot_transform(singular, ax, "Rank 1: the grid collapses onto y = 2x")
    fig.savefig(figures_dir / "singular.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()