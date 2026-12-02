#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import absolute_import, division

import math
import unittest

from fastdtw.fastdtw import dtw, fastdtw


class FastdtwCornerCasesTest(unittest.TestCase):
    def test_inf_distance_does_not_raise_index_error(self):
        distance, path = fastdtw([float('inf'), 2.0], [1.0, 2.0])
        self.assertTrue(math.isinf(distance))
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (1, 1))

        distance_exact, path_exact = dtw([float('inf'), 2.0], [1.0, 2.0])
        self.assertTrue(math.isinf(distance_exact))
        self.assertEqual(path_exact[0], (0, 0))
        self.assertEqual(path_exact[-1], (1, 1))

    def test_custom_inf_barrier_distance(self):
        def barrier_dist(a, b):
            if a < 0 or b < 0:
                return float('inf')
            return abs(a - b)

        distance, path = fastdtw([-1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0])
        self.assertEqual(path[0], (0, 0))
        distance_b, path_b = fastdtw(
            [-1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0], dist=barrier_dist
        )
        self.assertTrue(math.isinf(distance_b))
        self.assertEqual(path_b[0], (0, 0))
        self.assertEqual(path_b[-1], (4, 2))
        self.assertEqual(distance, 5.0)

    def test_finite_branch_preferred_over_nan_branch(self):
        def nan_off_diag(a, b):
            if a == 1.0 and b == 2.0:
                return float('nan')
            return abs(a - b)

        distance, path = dtw([1.0, 2.0], [1.0, 2.0], dist=nan_off_diag)
        self.assertEqual(distance, 0.0)
        self.assertEqual(path, [(0, 0), (1, 1)])

    def test_nan_distance_does_not_raise_index_error(self):
        distance, path = fastdtw([float('nan'), 2.0], [1.0, 2.0])
        self.assertTrue(math.isnan(distance))
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (1, 1))

        distance_mid, path_mid = fastdtw(
            [1.0, float('nan'), 3.0, 4.0, 5.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        )
        self.assertTrue(math.isnan(distance_mid))
        self.assertEqual(path_mid[0], (0, 0))
        self.assertEqual(path_mid[-1], (4, 4))

    def test_empty_inputs(self):
        self.assertEqual(fastdtw([], []), (0, []))
        self.assertEqual(dtw([], []), (0, []))
        with self.assertRaises(ValueError):
            fastdtw([], [1.0])
        with self.assertRaises(ValueError):
            fastdtw([1.0], [])
        with self.assertRaises(ValueError):
            dtw([], [1.0])
        with self.assertRaises(ValueError):
            dtw([1.0], [])


if __name__ == '__main__':
    unittest.main()
