from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D


# Replace this example with the exact D1.4 matrix from your workbook.
# This example maps (x, y, z) to (x, y, x + y), onto the plane z = x + y.
A = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
], dtype=float)


def main():
    if A.shape != (3, 3) or np.linalg.matrix_rank(A) != 2:
        raise ValueError("Use a 3 × 3 rank-2 matrix to flatten onto a plane.")

    rng = np.random.default_rng(42)

    # Each column is one point: [x, y, z].
    points = rng.uniform(-1, 1, size=(3, 700))
    moved = A @ points

    limit = 1.05 * max(np.max(np.abs(points)), np.max(np.abs(moved)))

    fig = plt.figure(figsize=(11, 5), layout="constrained")
    before: Axes3D = fig.add_subplot(1, 2, 1, projection="3d")
    after: Axes3D = fig.add_subplot(1, 2, 2, projection="3d")

    for ax, cloud, title in (
        (before, points, "Before: 3D point cloud"),
        (after, moved, "After: points lie in a plane"),
    ):
        # Keep each point's original color in both panels.
        ax.scatter(cloud[0], cloud[1], cloud[2], c=points[2], s=8)
        ax.set(
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            zlim=(-limit, limit),
            xlabel="x",
            ylabel="y",
            zlabel="z",
            title=title,
        )
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=20, azim=-55)

    output = Path(__file__).resolve().parent / "figures" / "flatten_3d.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)

    print(f"Saved {output}")


if __name__ == "__main__":
    main()