"""End-to-end checks for fixed and shared process conditions."""

import csv
import io
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import physbo

import nimo


class ProcessConditions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        os.chdir(tmp.name)
        # Only temperatures other than 100 have training data. Training IDs
        # are interleaved with eligible, excluded and partially measured rows.
        self.rows = [
            ["x", "temp", "time", "a", "unused", "b"],
            [0, 80, 50, 1, None, 7],
            [1, 100, 50, None, None, None],
            [2, 80, 60, None, None, None],
            [3, 120, 60, 3, None, 5],
            [4, 100, 60, None, 0, None],
            [5, 100, 50, None, None, 9],
            [6, 120, 50, 8, 3, 4],
            [7, 100, 70, None, None, None],
            [8, 100, 60, None, None, None],
            [9, 80, 80, 6, None, 2],
        ]
        self.fixed = {1: 100, 2: 50}

    def select(self, method, process, n=2, objectives=(2, 0), source=None, dest=None, **kwargs):
        with redirect_stdout(io.StringIO()):
            return nimo.selection(
                method, self.rows if source is None else source, dest, 3, n,
                process_X=process, objective_indices=list(objectives), re_seed=4, **kwargs)

    def test_all_training_rows_reach_each_physbo_search(self):
        for process, stages in [(self.fixed, 1), ({1: 100, 2: None}, 2)]:
            for objectives, module in [((0,), physbo.search.discrete),
                                       ((2, 0), physbo.search.discrete_multi)]:
                with self.subTest(process=process, objectives=objectives), patch.object(
                        module, "Policy", wraps=module.Policy) as policy:
                    result = self.select("BOMP", process, objectives=objectives,
                                         output_res=True, training_res=True)
                    chosen = {row[0] for row in result[1:]}
                    self.assertIn(chosen, [{1, 5}, {4, 8}] if stages == 2 else [{1, 5}])
                    for row in result[1:]:
                        self.assertEqual(row[1:], self.rows[row[0] + 1][:3])
                    self.assertEqual(policy.call_count, stages)
                    training = {0, 3, 6, 9}
                    pool = sorted(training | ({1, 4, 5, 8} if stages == 2 else {1, 5}))
                    for stage, call in enumerate(policy.call_args_list):
                        ids, targets = call.kwargs["initial_data"]
                        expected = [1, 3, 8, 6] if len(objectives) == 1 else [
                            [7, 1], [5, 3], [4, 8], [2, 6]]
                        np.testing.assert_array_equal(targets, expected)
                        # The first descriptor equals the original candidate ID.
                        x = call.kwargs["test_X"][:, 0]
                        original_ids = x * np.std(pool) + np.mean(pool)
                        np.testing.assert_allclose(original_ids[ids], sorted(training), atol=1e-10)
                        expected_pool = sorted(chosen | training) if stage else pool
                        np.testing.assert_allclose(original_ids, expected_pool, atol=1e-10)
                    for file, expected_ids in [("training_res.csv", [0, 3, 6, 9]),
                                               ("output_res.csv", [1, 5] if stages == 1 else [1, 4, 5, 8])]:
                        data = np.loadtxt(file, delimiter=",", skiprows=1)
                        np.testing.assert_array_equal(data[:, :3], [self.rows[i+1][:3] for i in expected_ids])

    def test_all_none_matches_index_list(self):
        for method in ("BOMP", "RE"):
            with self.subTest(method=method):
                self.assertEqual(self.select(method, {1: None, 2: None}),
                                 self.select(method, [1, 2]))

    def test_bomp_uses_first_search_to_choose_shared_time(self):
        # First-stage pool IDs are [0, 1, 3, 4, 5, 6, 8, 9]. Force each
        # feasible time in turn, then let PHYSBO select the actual batch.
        policy = physbo.search.discrete.Policy
        original = policy.bayes_search
        for first, time in [(1, 50), (3, 60)]:
            def search(instance, **kwargs):
                if kwargs["num_search_each_probe"] == 1:
                    return [first]
                return original(instance, **kwargs)

            with self.subTest(time=time), patch.object(policy, "bayes_search", search):
                batch = self.select("BOMP", {1: 100, 2: None}, objectives=(0,))
                self.assertEqual([row[2:] for row in batch[1:]], [[100, time]] * 2)
                self.assertNotEqual(batch[1][1], batch[2][1])

    def test_csv_input_output_and_original_ids(self):
        with open("pool.csv", "w", newline="") as stream:
            csv.writer(stream).writerows(self.rows)
        for method in ("RE", "BOMP"):
            with self.subTest(method=method):
                self.select(method, self.fixed, source="pool.csv", dest="batch.csv")
                with open("batch.csv", newline="") as stream:
                    header, *batch = csv.reader(stream)
                self.assertEqual(header, ["actions", "x", "temp", "time"])
                self.assertEqual(sorted([float(v) for v in row] for row in batch),
                                 [[1, 1, 100, 50], [5, 5, 100, 50]])

    def test_fixed_roundoff_with_shared_time_preserves_source_values(self):
        self.rows[2][1] = 0.3
        self.rows[6][1] = 0.3 + 5e-11
        with open("pool.csv", "w", newline="") as stream:
            csv.writer(stream).writerows(self.rows)
        for method in ("RE", "BOMP"):
            for source in (self.rows, "pool.csv"):
                with self.subTest(method=method, source=type(source).__name__):
                    batch = self.select(method, {1: 0.1 + 0.2, 2: None}, source=source)
                    self.assertEqual(sorted(batch[1:]), [[1, 1, 0.3, 50], [5, 5, 0.3 + 5e-11, 50]])

    def test_fixed_tolerance_is_absolute_and_inclusive(self):
        self.rows[2][1] = -1e-10
        self.rows[6][1] = 1e-10
        self.rows[5][1] = np.nextafter(1e-10, np.inf)
        for method in ("RE", "BOMP"):
            with self.subTest(method=method):
                batch = self.select(method, {1: 0, 2: 50.0})
                self.assertEqual({row[0] for row in batch[1:]}, {1, 5})
                with self.assertRaisesRegex(ValueError, "Only 2 eligible"):
                    self.select(method, {1: 0}, n=3)
                # A relative tolerance would also admit 100 for this target.
                with self.assertRaisesRegex(ValueError, "column 1"):
                    self.select(method, {1: 100 + 1e-8})

    def test_partial_eligibility_and_single_proposal(self):
        for method in ("RE", "BOMP"):
            with self.subTest(method=method):
                result = self.select(method, self.fixed, n=1, repropose_partial=False)
                self.assertEqual(result[1:], [[1, 1, 100, 50]])
                with self.assertRaisesRegex(ValueError, "Only 1 eligible"):
                    self.select(method, self.fixed, repropose_partial=False)
                result = self.select(method, {2: None, 1: 100}, repropose_partial=False)
                self.assertEqual({row[0] for row in result[1:]}, {4, 8})

    def test_constant_column_preserved_in_diagnostics(self):
        for row in self.rows[1:]:
            row[1] = 100
        self.select("BOMP", self.fixed, objectives=(0,), output_res=True, training_res=True)
        for name in ("output_res.csv", "training_res.csv"):
            with open(name, newline="") as stream:
                header, *rows = csv.reader(stream)
            for row in rows:
                self.assertEqual(len(row), len(header))
                self.assertEqual(float(row[1]), 100)

    def test_missing_or_insufficient_conditions_do_not_overwrite_output(self):
        output = Path("batch.csv")
        output.write_text("original")
        for method in ("RE", "BOMP"):
            for process, message in [
                ({1: 111}, "column 1.*111"),
                ({1: 100, 2: 80}, "combination"),
                ({1: 120}, "Only 0 eligible"),
                ({1: 100, 2: 70}, "Only 1 eligible"),
                ({1: 100, 0: None}, "process group"),
            ]:
                with self.subTest(method=method, process=process):
                    with self.assertRaisesRegex(ValueError, message):
                        self.select(method, process, dest=output)
                    self.assertEqual(output.read_text(), "original")

    def test_invalid_process_specifications(self):
        for method in ("RE", "BOMP"):
            for process in [[-1], [3], [True], [1, 1], [{1: 100}, 1],
                            [{1: 100}, {2: 50}], {}, {3: None}, {-1: 50},
                            {True: None}, {1: float("inf")}, {1: float("nan")},
                            {1: "100"}, {1: True}, {"1": 100}]:
                with self.subTest(method=method, process=process):
                    with self.assertRaisesRegex(ValueError, "process_X"):
                        self.select(method, process, n=1)
