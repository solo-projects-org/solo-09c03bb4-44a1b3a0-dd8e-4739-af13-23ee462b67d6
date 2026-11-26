"""Measure edge-count and DP scaling as the number of blocks grows."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.solver import compute_edges, solve_global_orders  # noqa: E402


def main() -> None:
    block_length = 3000  # hop = 1000, so each block overlaps only gaps 1 and 2.
    rng = np.random.default_rng(20261126)
    print("n_blocks\tedges\tcost_ms\tsolve_ms\tall_unique")

    previous_solve_ms = None
    for n in (50, 100, 200, 400, 800, 1600):
        blocks = rng.normal(0.0, 0.3, size=(n, block_length, 2))

        start = time.perf_counter()
        edges, hop = compute_edges(blocks)
        cost_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        result = solve_global_orders(n, edges)
        solve_ms = (time.perf_counter() - start) * 1000.0

        ratio = ""
        if previous_solve_ms is not None:
            ratio = f"\tsolve_x{solve_ms / previous_solve_ms:.2f}"
        print(
            f"{n}\t{len(edges)}\t{cost_ms:.2f}\t{solve_ms:.2f}\t{result.all_determined}{ratio}",
            flush=True,
        )
        previous_solve_ms = solve_ms

    print(f"hop={block_length // 3}; edge count is approximately 2n-3; DP states <= 4.")


if __name__ == "__main__":
    main()
