from __future__ import annotations
from execution_time import time_execution
import numpy as np
import matplotlib.pyplot as plt

Matrix = list[list[float]]
Vector = list[float]

# Matrix-vector multiplication
@time_execution
def matvec_loops(A: Matrix, x: Vector) -> Vector:
    """Return A @ x using pure Python."""
    m = len(A)
    n = len(A[0])
    if len(x) != n:
        raise ValueError("Invalid shapes.")
    result = []
    for i in range(m):
        total = 0
        for j in range(n):
            total += A[i][j] * x[j]
        result.append(total)
    return result

# List comprehension version
@time_execution
def matvec_comprehension(A: Matrix, x: Vector) -> Vector:
    """Return A @ x using list comprehension."""
    n = len(A[0])
    if len(x) != n:
        raise ValueError("Invalid shapes.")
    return [
        sum(aij * xj for aij, xj in zip(row, x))
        for row in A
    ]

@time_execution
def matvec_columns(A: Matrix, x: Vector) -> Vector:
    """Return A @ x as a weighted sum of the columns of A."""
    if not A:
        if x:
            raise ValueError("An empty matrix requires an empty vector.")
        return []

    n = len(A[0])
    if len(x) != n or any(len(row) != n for row in A):
        raise ValueError("A must be rectangular and have len(x) columns.")

    result = [0.0] * len(A)

    for j, weight in enumerate(x):
        for i, row in enumerate(A):
            result[i] += row[j] * weight

    return result

@time_execution
def matmul_loops(A: Matrix, B: Matrix) -> Matrix:
    """Return A @ B by computing one output column at a time."""
    if not A or not B:
        raise ValueError("A and B must be nonempty.")

    m, n = len(A), len(A[0])
    p = len(B[0])

    if any(len(row) != n for row in A) or any(len(row) != p for row in B):
        raise ValueError("A and B must be rectangular.")

    if n != len(B):
        raise ValueError("The number of columns in A must match the rows in B.")

    result = [[0.0] * p for _ in range(m)]

    for j in range(p):
        column_b = [row[j] for row in B]
        column_result = matvec_loops(A, column_b)

        for i, value in enumerate(column_result):
            result[i][j] = value

    return result

@time_execution
def is_linear(f, n: int, trials: int = 100, seed: int = 0) -> bool:
    """Numerically test linearity of a function f: R^n -> R^m.
    Check f(u + v) == f(u) + f(v) and f(c*u) == c*f(u) on random u, v, c (np.allclose)."""
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        u = rng.standard_normal(n)
        v = rng.standard_normal(n)
        c = rng.standard_normal()
        f_u = f(u)
        f_v = f(v)
        if not np.allclose(f(u + v), f_u + f_v):
            return False
        if not np.allclose(f(c * u), c * f_u):
            return False
    return True

def plot_transform(A, ax, title: str, extent: float = 2.0, n_lines: int = 9) -> None:
    """Draw on `ax`:
    - original grid lines in light grey, transformed grid lines in blue
    - the unit square before (grey fill) and after (orange fill)
    - A @ e1 as a red arrow and A @ e2 as a green arrow
    - equal aspect ratio, axes through the origin, the given title."""
    A = np.asarray(A, dtype=float)
    if A.shape != (2, 2):
        raise ValueError("A must be a 2 × 2 matrix.")

    # 1. Draw each original grid segment and its transformed copy.
    e = extent
    for t in np.linspace(-e, e, n_lines):
        vertical = np.array([[t, t], [-e, e]])
        horizontal = np.array([[-e, e], [t, t]])

        for points in (vertical, horizontal):
            ax.plot(points[0], points[1], color="lightgrey", linewidth=1, zorder=1)

            moved = A @ points
            ax.plot(moved[0], moved[1], color="tab:blue", linewidth=1, zorder=2)

    # 2. Fill the original and transformed unit squares.
    # Columns: (0, 0), (1, 0), (1, 1), (0, 1).
    square = np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
    moved_square = A @ square

    ax.fill(square[0], square[1], color="grey", alpha=0.3, zorder=3)
    ax.fill(moved_square[0], moved_square[1], color="tab:orange", alpha=0.45, zorder=3)

    # 3. Draw the transformed basis vectors from the origin.
    for j, color in enumerate(("red", "green")):
        x_tip, y_tip = A[:, j]
        ax.annotate(
            "",
            xy=(x_tip, y_tip),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 2.5,
                        "shrinkA": 0, "shrinkB": 0},
            zorder=5,
        )

    # 4. Draw the coordinate axes and use the same scale on x and y.
    ax.axhline(0, color="black", linewidth=0.8, zorder=4)
    ax.axvline(0, color="black", linewidth=0.8, zorder=4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)


# if __name__ == "__main__":

    # A = [[1, 2, 3],
    #      [4, 5, 6],]

    # B = [[9, 8],
    #      [6, 5],
    #      [3, 2]]

    # x = [2, 2, 2]

    # A = np.array([[1, 2, 3],
    #          [4, 5, 6],])

    # n = A.shape[1]

    # print(matvec_loops(A, x))
    # print(matvec_comprehension(A, x))
    # print(matvec_columns(A, x))
    # print(matmul_loops(A, B))
    # print(is_linear(lambda v: A @ v, n))       
    # print(is_linear(lambda v: A @ v + 1, n))   
    # print(is_linear(lambda v: v**2, n))
    # A = np.array([
    #     [1, 1],
    #     [0, 1],
    # ])

    # fig, ax = plt.subplots(figsize=(6, 6))
    # plot_transform(A, ax, "Horizontal shear")
    # fig.savefig("example_A.png", dpi=150, bbox_inches="tight")
    # plt.show()        
