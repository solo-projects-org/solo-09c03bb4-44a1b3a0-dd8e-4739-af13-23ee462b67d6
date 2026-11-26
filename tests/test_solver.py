from __future__ import annotations

import itertools
import random
import unittest

import numpy as np

from app.audio import encode_wav_pcm16, mix_tracks, read_wav
from app.solver import EdgeCost, compute_edges, solve_global_orders


def make_continuous_blocks(n: int = 7, hop: int = 17, seed: int = 42):
    length = 3 * hop
    total = (n - 1) * hop + length
    rng = np.random.default_rng(seed)
    source = rng.normal(0.0, 0.45, size=(total, 2))
    swaps = [0, 1, 1, 0, 1, 0, 0][:n]
    blocks = np.empty((n, length, 2), dtype=np.float64)
    for i, swap in enumerate(swaps):
        segment = source[i * hop : i * hop + length]
        blocks[i] = segment[:, [1, 0]] if swap else segment
    return blocks, swaps, hop, source


class SolverTests(unittest.TestCase):
    def test_recovers_exact_swaps_linearly_sized_graph(self):
        blocks, expected, hop, source = make_continuous_blocks()
        edges, resolved_hop = compute_edges(blocks)
        self.assertEqual(resolved_hop, hop)
        # hop = L/3 => only gaps 1 and 2 have positive overlap.
        self.assertLessEqual(max(edge.gap for edge in edges), 2)
        self.assertLessEqual(len(edges), 2 * blocks.shape[0] - 3 + 1)

        result = solve_global_orders(blocks.shape[0], edges)
        self.assertEqual(result.orders, expected)
        self.assertTrue(result.all_determined)
        self.assertEqual(result.ambiguous_indices, [])
        self.assertLess(result.cost, 1e-18)

        mixed, mix_info = mix_tracks(blocks, result.orders, hop=hop)
        self.assertEqual(mixed.shape, source.shape)
        self.assertLess(mix_info["weight_sum_error"], 1e-12)
        # Exact overlapping source segments plus partition-of-unity weights
        # must reconstruct the common timeline without level changes.
        np.testing.assert_allclose(mixed, source, atol=1e-12, rtol=1e-12)

    def test_dual_mono_block_is_only_ambiguous_then_manual_resolves(self):
        blocks, _expected, hop, _source = make_continuous_blocks(n=6, hop=20, seed=7)
        # Make block 3 dual-mono.  Same-order and opposite-order edge costs
        # involving this block become equal.
        blocks[3, :, 1] = blocks[3, :, 0]

        edges, _ = compute_edges(blocks, hop=hop)
        result = solve_global_orders(blocks.shape[0], edges)
        self.assertIn(3, result.ambiguous_indices)
        self.assertEqual(result.possible_orders[3], (0, 1))
        self.assertFalse(result.all_determined)

        fixed_zero = [None, None, None, 0, None, None]
        resolved_zero = solve_global_orders(blocks.shape[0], edges, fixed_zero)
        self.assertTrue(resolved_zero.all_determined)
        self.assertEqual(resolved_zero.orders[3], 0)

        fixed_one = [None, None, None, 1, None, None]
        resolved_one = solve_global_orders(blocks.shape[0], edges, fixed_one)
        self.assertTrue(resolved_one.all_determined)
        self.assertEqual(resolved_one.orders[3], 1)
        self.assertAlmostEqual(resolved_one.cost, resolved_zero.cost, places=8)

    def test_first_block_cannot_be_swapped(self):
        blocks, _expected, hop, _source = make_continuous_blocks(n=3)
        edges, _ = compute_edges(blocks, hop=hop)
        with self.assertRaises(ValueError):
            solve_global_orders(3, edges, [1, None, None])

    def test_manual_constraint_length_validation(self):
        blocks, _expected, hop, _source = make_continuous_blocks(n=3)
        edges, _ = compute_edges(blocks, hop=hop)
        with self.assertRaises(ValueError):
            solve_global_orders(3, edges, [None, None])

    def test_dp_optimum_and_ties_match_brute_force(self):
        rng = random.Random(1234)
        for _trial in range(80):
            n = rng.randint(1, 8)
            edges = []
            max_gap = rng.choice([1, 2, 3, max(1, n - 1)])
            for i in range(n):
                for j in range(i + 1, n):
                    if j - i <= max_gap and rng.random() < 0.8:
                        edges.append(
                            EdgeCost(
                                i=i,
                                j=j,
                                gap=j - i,
                                overlap=rng.randint(1, 20),
                                same_order=rng.random() * 100.0,
                                opposite_order=rng.random() * 100.0,
                            )
                        )

            fixed: list[object] | None = [None] * n
            fixed[0] = 0
            if rng.random() < 0.6 and n > 1:
                for index in rng.sample(range(1, n), rng.randint(1, n - 1)):
                    fixed[index] = rng.choice([0, 1])

            result = solve_global_orders(n, edges, fixed)
            constrained = fixed

            brute_cost = float("inf")
            brute_possible = [set() for _ in range(n)]
            for bits in itertools.product((0, 1), repeat=n):
                if any(f is not None and bit != f for bit, f in zip(bits, constrained)):
                    continue
                cost = 0.0
                for edge in edges:
                    cost += (
                        edge.same_order
                        if bits[edge.i] == bits[edge.j]
                        else edge.opposite_order
                    )
                if cost < brute_cost - 1e-9:
                    brute_cost = cost
                    brute_possible = [set() for _ in range(n)]
                if abs(cost - brute_cost) <= 1e-8:
                    for i, bit in enumerate(bits):
                        brute_possible[i].add(bit)

            self.assertAlmostEqual(result.cost, brute_cost, places=6)
            for i in range(n):
                self.assertEqual(set(result.possible_orders[i]), brute_possible[i])

    def test_mix_weights_sum_to_one(self):
        n, length, hop = 5, 30, 10
        rng = np.random.default_rng(9)
        blocks = rng.uniform(-0.8, 0.8, size=(n, length, 2))
        orders = [0, 1, 0, 1, 0]
        mixed, info = mix_tracks(blocks, orders, hop=hop)

        self.assertEqual(mixed.shape, ((n - 1) * hop + length, 2))
        self.assertLess(info["weight_sum_error"], 1e-12)
        self.assertGreaterEqual(float(np.min(mixed)), -1.0 - 1e-12)
        self.assertLessEqual(float(np.max(mixed)), 1.0 + 1e-12)

    def test_pcm16_wav_roundtrip(self):
        rng = np.random.default_rng(3)
        audio = rng.uniform(-1, 1, size=(1234, 2))
        wav = encode_wav_pcm16(audio, 16000)
        decoded, sample_rate = read_wav(wav)
        self.assertEqual(sample_rate, 16000)
        self.assertEqual(decoded.shape, (1234, 2))
        # Encoding uses symmetric PCM16 peak 32767 while decoding divides by
        # 32768, so allow quantization plus that tiny scale difference.
        self.assertLess(float(np.max(np.abs(decoded - audio))), 2.0 / 32767.0)


if __name__ == "__main__":
    unittest.main()
