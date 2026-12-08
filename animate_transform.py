from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from transform import plot_transform


def main():
    output = Path(__file__).resolve().parent / "figures" / "animation"
    output.mkdir(parents=True, exist_ok=True)

    A = np.array([[2, 1], [0, 1]], dtype=float)
    I = np.eye(2)
    extent = 2.0

    # Use the same axis limits in all five frames so the plot doesn't zoom.
    corners = extent * np.array([[-1, -1, 1, 1], [-1, 1, -1, 1]])
    limit = max(extent, float(np.max(np.abs(A @ corners)))) + 0.3

    for frame, t in enumerate(np.linspace(0, 1, 5), start=1):
        M = (1 - t) * I + t * A

        fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
        plot_transform(M, ax, title=f"Identity to A | t = {t:.2f}", extent=extent)

        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)

        fig.savefig(output / f"frame_{frame:02d}.png", dpi=150)
        plt.close(fig)

    print(f"Saved five frames to {output}")


if __name__ == "__main__":
    main()