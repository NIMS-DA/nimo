"""Round trips between selection and both measurement registration APIs."""

import csv
import io
import itertools
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

import nimo


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)
    return path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


class TestObjectiveUpdates(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        np.random.seed(7)
        random.seed(7)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source.csv"
        self.pool = Path(tmp.name) / "pool.csv"
        self.small = [["x", "a", "b"], [0, 7, None], [1, None, 8]]

    def test_three_selected_ten_or_fifty_registered(self):
        fields = ["x", "z"] + [f"y{i}" for i in range(50)]
        pool = [fields] + [[i, i % 2] + [None] * 50 for i in range(4)]
        pool[1][-2] = "残す,keep"
        pool[2][2] = pool[2][10] = pool[2][15] = 1
        pool[3][2] = 42
        with redirect_stdout(io.StringIO()):
            proposals = nimo.selection("RE", pool, None, 50, 3, objective_indices=[0, 8, 13], re_seed=1)
        self.assertEqual({row[0] for row in proposals[1:]}, {0, 2, 3})
        for insert, file_in, file_out, full in itertools.product([False, True], repeat=4):
            with self.subTest(insert=insert, file_in=file_in, file_out=file_out, full=full):
                indices = list(range(50)) if full else [13, 0, 8, 3, 49, 11, 23, 5, 28, 39]
                kwargs = {} if full else dict(objective_indices=indices)
                values = [[action * 100 + i for i in indices] for action, *_ in proposals[1:]]
                expected = deepcopy(pool)
                for (action, *_), measurements in zip(proposals[1:], values):
                    for i, value in zip(indices, measurements):
                        expected[action + 1][2 + i] = str(value) if insert and file_in else value
                source = proposals
                if insert:
                    source = [["x", "z"] + [f"y{i}" for i in indices]]
                    source += [row[1:] + y for row, y in zip(proposals[1:], values)]
                if file_in:
                    source = save(self.source, source)
                original = source.read_bytes() if file_in else deepcopy(source)
                dest = save(self.pool, pool) if file_out else deepcopy(pool)
                if insert:
                    result = nimo.insert_objectives(source, dest, 50, **kwargs)
                else:
                    result = nimo.output_update(source, dest, 50, values, **kwargs)
                self.assertEqual(source.read_bytes() if file_in else source, original)
                if file_out:
                    self.assertIsInstance(result, nimo.insert_objectives if insert else nimo.output_update)
                    self.assertTrue(dest.read_bytes().startswith(b"\xef\xbb\xbf"))
                    self.assertEqual(read(dest), read(save(dest.parent / "expected.csv", expected)))
                else:
                    self.assertIs(result, dest)
                    self.assertEqual(dest, expected)

    def test_physbo_closed_loop_in_memory(self):
        pool = [["x", "z"] + [f"y{i}" for i in range(50)]]
        for i in range(15):
            y = [None] * 50
            if i < 10:
                y[0], y[8], y[13] = i % 3, i % 5, i**2
            pool.append([i, i % 2] + y)
        options = dict(method="PHYSBO", input_file=pool, output_file=None, num_objectives=50,
                       objective_indices=[0, 8, 13], num_proposals=1)
        with redirect_stdout(io.StringIO()):
            proposals = nimo.selection(**options)
            measured = [13, 8, 0, 1, 2, 3, 4, 5, 6, 7]
            nimo.output_update(proposals, pool, 50, list(range(10)), objective_indices=measured)
            second = nimo.selection(**options)
        self.assertNotEqual(second[1][0], proposals[1][0])
        self.assertEqual([pool[proposals[1][0] + 1][2 + i] for i in measured], list(range(10)))
        nimo.insert_objectives([pool[0], second[1][1:] + list(range(50))], pool, 50)
        self.assertEqual(pool[second[1][0] + 1][2:], list(range(50)))

    def test_missing_and_overwrite(self):
        for blank in [None, np.nan, np.float32("nan"), "", "  ", "NaN"]:
            for overwrite in [True, False]:
                with self.subTest(blank=blank, overwrite=overwrite):
                    pool = deepcopy(self.small)
                    nimo.output_update([["actions"], [0], [1]], pool, 2,
                                       [[blank, 0], [3, 4]], overwrite=overwrite)
                    self.assertEqual(pool[1:], [[0, 7, 0], [1, 3, 4 if overwrite else 8]])
                    pool[1][2] = blank
                    nimo.insert_objectives([pool[0], [0, 99, 0], [1, blank, blank]], pool, 2,
                                           overwrite=overwrite)
                    self.assertEqual(pool[1:], [[0, 99 if overwrite else 7, 0],
                                               [1, 3, 4 if overwrite else 8]])

    def test_csv_partial_insert_preserves_precision_and_blanks(self):
        pool = save(self.pool, [["x", "a", "b"], ["0.123456", "1.2340", ""]])
        source = save(self.source, [["x", "a", "b"], ["0.12346", "", "0"]])
        nimo.insert_objectives(source, pool, 2)
        self.assertEqual(read(pool)[1], ["0.123456", "1.2340", "0"])

    def test_legacy_flat_batch_and_single_proposal(self):
        pool = save(self.pool, [["x", "y"], [0, ""], [1, ""]])
        nimo.output_update(save(self.source, [["actions"], [1], [0]]), pool, 1, [8, 9])
        self.assertEqual(read(pool)[1:], [["0", "9"], ["1", "8"]])
        nimo.output_update([["actions"], [0]], self.small, 2, ["alpha", 0])
        nimo.output_update([["actions"], [np.int64(1)]], self.small, 2, np.array([[2, 3]]),
                           objective_indices=np.array([1, 0]))
        self.assertEqual(self.small[1:], [[0, "alpha", 0], [1, 3, 2]])

    def test_invalid_updates_leave_both_destinations_untouched(self):
        p = [["actions"], [0], [1]]
        calls = [
            (nimo.output_update, [["actions"], [0], [bad]], dict(objective_values=[[1, 2], [3, 4]]))
            for bad in [-1, 2, 0, 1.5, True, "invalid"]
        ]
        calls += [(nimo.output_update, p, dict(objective_values=v))
                  for v in ([], [1, 2], [[1, 2]], [[1, 2], [3]], [[1, 2], [3, np.inf]])]
        calls += [(nimo.insert_objectives, [self.small[0], [0, 1, 2], [bad, 3, 4]], {})
                  for bad in [0, 5, None, "bad", np.inf]]
        calls.append((nimo.insert_objectives, [["x", "a"], [0, 1]], {}))
        for indices in ([], [0, 0], [-1], [True], [2], [0.1]):
            calls.append((nimo.output_update, p, dict(objective_values=[1, 2], objective_indices=indices)))
        for call, source, kwargs in calls:
            for file_out in [True, False]:
                with self.subTest(call=call, source=source, kwargs=kwargs, file_out=file_out):
                    dest = save(self.pool, self.small) if file_out else deepcopy(self.small)
                    original = dest.read_bytes() if file_out else deepcopy(dest)
                    with self.assertRaises(ValueError):
                        call(source, dest, 2, **kwargs)
                    self.assertEqual(dest.read_bytes() if file_out else dest, original)

    def test_ambiguous_matches_ndigits_and_aliases(self):
        pool = [["x", "a"], [0.123451, 1], [0.123452, 2]]
        source = [pool[0], [0.123452, 7]]
        with self.assertRaisesRegex(ValueError, "Multiple"):
            nimo.insert_objectives(source, pool, 1)
        nimo.insert_objectives(source, pool, 1, 6)
        self.assertEqual(pool[1:], [[0.123451, 1], [0.123452, 7]])
        for dest in (pool, save(self.pool, pool)):
            with self.assertRaises(ValueError):
                nimo.insert_objectives(dest, dest, 1)

    def test_file_failures_preserve_pool_and_remove_temporary_files(self):
        dest = save(self.pool, self.small)
        original = dest.read_bytes()
        source = save(self.source, [self.small[0], [0, 1, 2], [1, 3, np.inf]])
        with self.assertRaisesRegex(ValueError, "infinite"):
            nimo.insert_objectives(source, dest, 2)
        self.assertEqual(dest.read_bytes(), original)
        with patch("nimo.output_tools._objective_io.os.replace", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                nimo.output_update([["actions"], [0]], dest, 2, [11, 12])
        self.assertEqual(dest.read_bytes(), original)
        self.assertEqual(set(dest.parent.iterdir()), {dest, source})
