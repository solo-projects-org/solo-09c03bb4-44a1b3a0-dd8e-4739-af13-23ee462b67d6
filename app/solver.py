"""Global track-order optimization for overlapping stereo blocks.

The solver is a bounded-width dynamic program.  With hop = floor(L / 3), a
block only overlaps a constant number of later blocks (normally two, at most
four for very short / remainder edge cases).  Therefore the DP has a constant
number of states per block and its running time is O(n) for fixed block
length, in addition to the O(total input samples) overlap-cost calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EdgeCost:
    """Squared-error cost for one overlapping block pair."""

    i: int
    j: int
    gap: int
    overlap: int
    same_order: float
    opposite_order: float


@dataclass
class SolveResult:
    cost: float
    orders: list[int]
    possible_orders: list[tuple[int, ...]]
    unique: list[bool]
    ambiguous_indices: list[int]
    all_determined: bool
    edge_count: int
    max_gap: int
    state_count: int
    elapsed_ms: float
    tolerance: float

    def public_dict(self) -> dict:
        return {
            "cost": self.cost,
            "orders": self.orders,
            "possible_orders": [list(x) for x in self.possible_orders],
            "unique": self.unique,
            "ambiguous_indices": self.ambiguous_indices,
            "all_determined": self.all_determined,
            "edge_count": self.edge_count,
            "max_gap": self.max_gap,
            "state_count": self.state_count,
            "elapsed_ms": self.elapsed_ms,
            "tolerance": self.tolerance,
        }


def default_hop(block_length: int) -> int:
    """Integer sample hop: one third of the block length, rounded down."""

    return max(1, int(block_length) // 3)


def compute_edges(blocks: np.ndarray, hop: int | None = None) -> tuple[list[EdgeCost], int]:
    """Compute same/opposite squared error for every intersecting block pair."""

    data = np.asarray(blocks, dtype=np.float64)
    if data.ndim != 3 or data.shape[2] != 2:
        raise ValueError("blocks 必须是形状 (块数, 块长, 2) 的双声道数组")

    n, length, _ = data.shape
    if hop is None:
        hop = default_hop(length)
    hop = int(hop)
    if hop <= 0:
        raise ValueError("hop 必须为正整数")

    edges: list[EdgeCost] = []
    for i in range(max(0, n - 1)):
        # g * hop < length is equivalent to g * hop <= length - 1.
        max_gap = min(n - i - 1, (length - 1) // hop)
        for gap in range(1, max_gap + 1):
            j = i + gap
            overlap = length - gap * hop
            if overlap <= 0:
                continue

            # Global overlap starts at j*hop.  For block i this is local
            # sample gap*hop; for the earlier block the tail is used, while
            # for block j the overlap is its head.
            a = data[i, gap * hop : length, :]
            b = data[j, :overlap, :]
            if a.shape[0] != overlap or b.shape[0] != overlap:
                raise AssertionError("overlap shape calculation failed")

            d_same_0 = a[:, 0] - b[:, 0]
            d_same_1 = a[:, 1] - b[:, 1]
            d_cross_0 = a[:, 0] - b[:, 1]
            d_cross_1 = a[:, 1] - b[:, 0]

            same = float(np.dot(d_same_0, d_same_0) + np.dot(d_same_1, d_same_1))
            opposite = float(np.dot(d_cross_0, d_cross_0) + np.dot(d_cross_1, d_cross_1))

            edges.append(
                EdgeCost(
                    i=i,
                    j=j,
                    gap=gap,
                    overlap=overlap,
                    same_order=max(0.0, same),
                    opposite_order=max(0.0, opposite),
                )
            )

    return edges, hop


def normalize_fixed_orders(n: int, fixed: Sequence[object] | None) -> list[int | None]:
    """Normalize manual constraints.  Block zero is always the anchor."""

    if fixed is None:
        result: list[int | None] = [None] * n
    else:
        if len(fixed) != n:
            raise ValueError(f"手动轨序数量应为 {n}，实际为 {len(fixed)}")
        result = []
        for idx, value in enumerate(fixed):
            if value is None or value == "auto":
                parsed: int | None = None
            elif isinstance(value, bool):
                parsed = int(value)
            elif isinstance(value, int):
                if value not in (0, 1):
                    raise ValueError("轨序只允许 0、1、null 或 'auto'")
                parsed = value
            elif isinstance(value, str):
                text = value.strip().lower()
                if text in ("auto", "null", "none", ""):
                    parsed = None
                elif text in ("0", "keep", "same", "保持"):
                    parsed = 0
                elif text in ("1", "swap", "opposite", "交换"):
                    parsed = 1
                else:
                    raise ValueError(f"无法识别的轨序设置: {value!r}")
            else:
                raise ValueError(f"无法识别的轨序设置: {value!r}")

            if idx == 0:
                if parsed == 1:
                    raise ValueError("首块是轨序基准，不能交换")
                parsed = 0
            result.append(parsed)

    if n > 0:
        result[0] = 0
    return result


def _options(i: int, fixed: Sequence[int | None]) -> tuple[int, ...]:
    value = fixed[i]
    if value is None:
        return (0, 1)
    return (int(value),)


def _transition_cost(
    new_index: int,
    previous_state: tuple[int, ...],
    new_order: int,
    incoming: Sequence[Sequence[tuple[int, int, float, float]]],
) -> float:
    total = 0.0
    state_len = len(previous_state)
    for _u, gap, same_cost, opposite_cost in incoming[new_index]:
        # The state ends at new_index - 1 and retains exactly enough recent
        # orders to resolve every incoming edge.
        old_order = previous_state[state_len - gap]
        total += same_cost if old_order == new_order else opposite_cost
    return total


def solve_global_orders(
    n: int,
    edges: Sequence[EdgeCost],
    fixed: Sequence[object] | None = None,
) -> SolveResult:
    """Find the minimum-error global assignment and all optimal-position ties.

    Forward DP stores the minimum prefix cost for every recent-order state.
    Backward DP stores the minimum suffix cost.  A state is on a globally
    optimal path exactly when forward + backward equals the global optimum.
    Consequently both orders of a block are reported when both occur on at
    least one globally optimal assignment.
    """

    started = time.perf_counter()
    if n < 0:
        raise ValueError("n 不能为负数")
    fixed_orders = normalize_fixed_orders(n, fixed)

    incoming: list[list[tuple[int, int, float, float]]] = [[] for _ in range(n)]
    max_gap = 0
    for edge in edges:
        if not (0 <= edge.i < edge.j < n):
            raise ValueError(f"edge indices out of range: {edge}")
        incoming[edge.j].append((edge.i, edge.gap, edge.same_order, edge.opposite_order))
        max_gap = max(max_gap, edge.gap)

    # Keep the last max_gap orders in a state.  With no edges, keep one order
    # so that the state still identifies the current block.
    keep = max(1, max_gap)

    if n == 0:
        elapsed = (time.perf_counter() - started) * 1000.0
        return SolveResult(
            cost=0.0,
            orders=[],
            possible_orders=[],
            unique=[],
            ambiguous_indices=[],
            all_determined=True,
            edge_count=0,
            max_gap=0,
            state_count=0,
            elapsed_ms=elapsed,
            tolerance=0.0,
        )

    first_options = _options(0, fixed_orders)
    first_layer: dict[tuple[int, ...], float] = {(order,): 0.0 for order in first_options}
    forward: list[dict[tuple[int, ...], float]] = [first_layer]
    parents: list[dict[tuple[int, ...], tuple[int, ...] | None]] = [{state: None for state in first_layer}]

    for i in range(1, n):
        current: dict[tuple[int, ...], float] = {}
        parent: dict[tuple[int, ...], tuple[int, ...] | None] = {}
        for old_state, old_cost in forward[-1].items():
            for order in _options(i, fixed_orders):
                added = _transition_cost(i, old_state, order, incoming)
                new_state = (old_state + (order,))[-keep:]
                candidate = old_cost + added
                previous_best = current.get(new_state)
                if previous_best is None or candidate < previous_best:
                    current[new_state] = candidate
                    parent[new_state] = old_state
        if not current:
            raise RuntimeError("DP 没有可行状态；手动约束可能无效")
        forward.append(current)
        parents.append(parent)

    final_layer = forward[-1]
    best_cost = min(final_layer.values())

    # Backward suffix DP.
    backward: list[dict[tuple[int, ...], float] | None] = [None] * n
    backward[n - 1] = {state: 0.0 for state in final_layer}
    for i in range(n - 2, -1, -1):
        suffix: dict[tuple[int, ...], float] = {}
        layer = forward[i]
        assert layer is not None
        for state in layer:
            best_suffix = math.inf
            for order in _options(i + 1, fixed_orders):
                added = _transition_cost(i + 1, state, order, incoming)
                new_state = (state + (order,))[-keep:]
                next_layer = backward[i + 1]
                assert next_layer is not None
                candidate = added + next_layer[new_state]
                if candidate < best_suffix:
                    best_suffix = candidate
            suffix[state] = best_suffix
        backward[i] = suffix

    # A conservative floating-point tolerance for left/right summation order.
    tolerance = 64.0 * np.finfo(np.float64).eps * max(1, n) * max(1.0, abs(best_cost))

    possible: list[tuple[int, ...]] = [()] * n
    unique: list[bool] = [False] * n
    ambiguous: list[int] = []
    total_states = 0

    for i in range(n):
        layer = forward[i]
        suffix = backward[i]
        assert suffix is not None
        values: set[int] = set()
        total_states += len(layer)
        for state, prefix_cost in layer.items():
            total_path_cost = prefix_cost + suffix[state]
            if math.isclose(total_path_cost, best_cost, rel_tol=0.0, abs_tol=tolerance):
                values.add(int(state[-1]))
        if not values:
            # Should be impossible; falling back to the minimum state avoids
            # a blank UI if an extreme floating-point edge case occurs.
            best_state = min(layer, key=lambda s: layer[s] + suffix[s])
            values = {int(best_state[-1])}
        ordered_values = tuple(sorted(values))
        possible[i] = ordered_values
        unique[i] = len(ordered_values) == 1
        if not unique[i]:
            ambiguous.append(i)

    # Reconstruct one optimal assignment.  Ties choose the lexicographically
    # smaller final state because min() iterates insertion order; this is only
    # a provisional candidate on ambiguous blocks.
    final_state = min(final_layer, key=lambda state: (final_layer[state], state))
    states: list[tuple[int, ...] | None] = [None] * n
    states[n - 1] = final_state
    for i in range(n - 1, 0, -1):
        current_state = states[i]
        assert current_state is not None
        previous_state = parents[i][current_state]
        assert previous_state is not None
        states[i - 1] = previous_state

    orders = []
    for i in range(n):
        state = states[i]
        assert state is not None
        orders.append(int(state[-1]))

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return SolveResult(
        cost=float(best_cost),
        orders=orders,
        possible_orders=possible,
        unique=unique,
        ambiguous_indices=ambiguous,
        all_determined=not ambiguous,
        edge_count=len(edges),
        max_gap=max_gap,
        state_count=2**keep,
        elapsed_ms=elapsed_ms,
        tolerance=float(tolerance),
    )


def analyze_blocks(
    blocks: np.ndarray,
    fixed: Sequence[object] | None = None,
    hop: int | None = None,
) -> tuple[SolveResult, list[EdgeCost], int]:
    edges, resolved_hop = compute_edges(blocks, hop=hop)
    n = int(np.asarray(blocks).shape[0])
    return solve_global_orders(n, edges, fixed), edges, resolved_hop
