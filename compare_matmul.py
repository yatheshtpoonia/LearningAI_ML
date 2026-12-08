import csv
from inspect import unwrap
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import transform


def median_runtime(operation, repeats):
    times = []

    for _ in range(repeats):
        start = perf_counter()
        operation()
        times.append(perf_counter() - start)

    return median(times)


def main():
    rng = np.random.default_rng(42)
    rows = []

    # Bypass timing prints on both the outer and inner function calls.
    matmul = unwrap(transform.matmul_loops)
    matvec = unwrap(transform.matvec_loops)

    with patch.object(transform, "matvec_loops", matvec):
        for n in (50, 100):
            A = rng.standard_normal((n, n))
            B = rng.standard_normal((n, n))

            # Convert outside the benchmark so conversion time isn't counted.
            A_list, B_list = A.tolist(), B.tolist()

            def run_python():
                return matmul(A_list, B_list)

            def run_numpy():
                return A @ B

            # Warm up both implementations and check their results.
            if not np.allclose(run_python(), run_numpy()):
                raise ValueError(f"Results do not match for n={n}")

            python_time = median_runtime(run_python, repeats=7)
            numpy_time = median_runtime(run_numpy, repeats=31)
            ratio = python_time / numpy_time

            rows.append((n, python_time, numpy_time, ratio))

            print(
                f"n={n}: Python {python_time:.6g} s | "
                f"NumPy {numpy_time:.6g} s | Python / NumPy = {ratio:.1f}x"
            )

    output = Path(__file__).resolve().with_name("matmul_timings.csv")

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["n", "python_seconds", "numpy_seconds", "python_over_numpy"])
        writer.writerows(rows)

    print(f"Saved {output}")


if __name__ == "__main__":
    main()