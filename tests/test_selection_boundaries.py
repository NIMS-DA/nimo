"""Regression checks for selection I/O, row alignment and small candidate pools."""

import csv
import io
import itertools
import os
import random
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import nimo
from nimo.ai_tools._selection_io import project_objectives, split_candidates
from nimo.ai_tools.ai_tool_llmep import LLMEP


class SelectionBoundaries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        os.chdir(tmp.name)
        np.random.seed(7)
        self.data = [["x", "y"], [0, 2], [1, None], [2, None]]
        self.source = Path("input.csv")
        self.source.write_text("x,y\n0,2\n1,\n2,\n")

    def select(self, method="ES", rows=None, count=1, n=1, out=None, **kwargs):
        with redirect_stdout(io.StringIO()):
            return nimo.selection(
                method, self.data if rows is None else rows, out, count, n, **kwargs
            )

    def test_pdc_rejects_unknown_options(self):
        rows = [["x", "label"], [0, 0], [1, 1], [2, None]]
        cases = [
            ("pdc_estimation", "EI"),
            ("pdc_sampling", "RS"),
        ]
        for name, value in cases:
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"{name} must be"):
                self.select("PDC", rows=rows, **{name: value})

    def test_paths_and_aliases(self):
        before = self.source.read_bytes()
        Path("alias").symlink_to(self.source)
        os.link(self.source, "hard")
        for out, indices in itertools.product([self.source, "alias", "hard"], [None, [0]]):
            with (
                self.subTest(out=out, indices=indices),
                self.assertRaisesRegex(ValueError, "overwrite"),
            ):
                self.select(rows=self.source, out=out, objective_indices=indices)
            self.assertEqual(self.source.read_bytes(), before)

    def test_diagnostics_cannot_overwrite(self):
        cases = [
            ("PDC", "output_res_classes.csv", dict(output_res=True)),
            ("PHYSBO", "training_res.csv", dict(training_res=True)),
            ("PTR", "output_res.csv", dict(output_res=True)),
            ("SLESA", "slesa_log_index.csv", {}),
            ("BALD", "bald.json", dict(bald_log_file="bald.json")),
            ("LLMEP", "log.attempt_1.json", {}),
        ]
        for method, filename, kwargs in cases:
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "overwrite"):
                self.select(method, out=filename, **kwargs)
            self.assertFalse(Path(filename).exists())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.select("BLOX", rows="output_res.csv", output_res=True)

    def test_quoted_cells_utf8_and_bom(self):
        rows = [["温度, K", "圧力", "y"], [1, 0, 4], [2, 1, None], [3, 0, " "]]
        with self.source.open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerows(rows)
        for source, indices in itertools.product([rows, self.source], [None, [0]]):
            result = self.select(rows=source, n=2, objective_indices=indices)
            self.assertEqual(result, [["actions", "温度, K", "圧力"], [1, 2.0, 1.0], [2, 3.0, 0.0]])

    def test_bad_csv_fails_before_output(self):
        for content in (
            "",
            "x,y\n",
            "x,y\n1,2\n\n3,\n",
            "x,y\n1,2,3\n",
            "x,y\n1,typo\n2,\n",
            "x,y\n,\n",
            "x,y\ninf,\n",
            "x,y\n1,-inf\n",
        ):
            self.source.write_text(content)
            for indices in (None, [0]):
                with self.subTest(content=content, indices=indices), self.assertRaises(ValueError):
                    self.select(rows=self.source, out="out.csv", objective_indices=indices)
                self.assertFalse(Path("out.csv").exists())

    def test_invalid_counts_and_single_property_methods(self):
        for val in (0, -1, True, np.bool_(True), 1.5, "2"):
            with self.assertRaisesRegex(ValueError, "num_proposals"):
                self.select(n=val)
            with self.assertRaisesRegex(ValueError, "num_objectives"):
                self.select(count=val)
        with self.assertRaises(ValueError):
            self.select(rows=self.source, count=2)
        for method in ("NTS", "BALD", "LSE", "PDC", "RSVM", "COMBI", "SLESA"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "one selected"):
                self.select(method, [["x", "a", "b"], [0, 999, None]], count=2)

    def test_all_observation_patterns_and_orders(self):
        indices = [0, 8, 13]
        rows = [["x"] + [f"y{i}" for i in range(50)]]
        masks = list(itertools.product([False, True], repeat=3))
        for i, mask in enumerate(masks):
            values = ["ignored"] * 50
            for j, measured, missing in zip(indices, mask, (None, "", np.nan)):
                values[j] = 100 * i + j if measured else missing
            rows.append([i] + values)
        for order in itertools.permutations(indices):
            table = project_objectives(rows, 50, order)
            for learn, retry in itertools.product([False, True], repeat=2):
                y, x, train, pool = split_candidates(
                    table, 3, partial_observations=learn, repropose_partial=retry
                )
                np.testing.assert_array_equal(x.ravel(), range(8))
                self.assertEqual(train.tolist(), list(range(1, 8)) if learn else [7])
                self.assertEqual(pool, list(range(7)) if retry else [0])
                for row, i in zip(y, train):
                    expected = [
                        100 * i + j if masks[i][indices.index(j)] else np.nan for j in order
                    ]
                    np.testing.assert_equal(row, expected)

    def test_selection_update_selection_on_original_50_columns(self):
        fields = ["x"] + [f"y{i}" for i in range(50)]
        rows = [fields] + [[str(i)] + [""] * 49 + [f"keep-{i}"] for i in range(4)]
        rows[1][1] = "17"
        rows[2][1] = rows[2][9] = rows[2][14] = "2"
        with self.source.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
        opts = dict(rows=self.source, count=50, objective_indices=[13, 0, 8])
        self.select(out="proposals.csv", **opts)
        with open("proposals.csv") as f:
            self.assertEqual(list(csv.reader(f)), [["actions", "x"], ["0", "0.0"]])
        rows[1][9], rows[1][14] = "18", "19"
        with redirect_stdout(io.StringIO()):
            nimo.output_update("proposals.csv", self.source, 50, [rows[1][1:]])
        with self.source.open() as f:
            self.assertEqual(list(csv.reader(f)), rows)
        self.assertEqual(self.select(**opts)[1], [2, 2.0])

    def test_doe_batch_size(self):
        rows = [
            ["x", "a", "b"],
            [0, 1, 1],
            [0, 2, None],
            [0, 3, None],
            [2, None, None],
            [5, None, None],
            [8, None, None],
            [10, None, None],
        ]
        for mode, retry in itertools.product(
            ("greedy", "distance", "d-optimal", "d_optimal", "lhs"), [False, True]
        ):
            out = self.select("DOE", rows, 2, 2, mode=mode, max_iter=8, repropose_partial=retry)
            ids = {r[0] for r in out[1:]}
            self.assertEqual(len(out), 3)
            self.assertEqual(len(ids), 2)
            self.assertTrue(ids <= set(range(1 if retry else 3, 7)))
        self.assertEqual(len(self.select("DOE", [["x", "a"], [1, None]], mode="lhs")), 2)
        with self.assertRaises(ValueError):
            self.select("DOE", mode="bad")

    def test_infeasible_process_groups(self):
        rows = [["x", "p", "y"], [1, 0, None], [2, 1, None], [3, 1, None]]
        self.assertEqual(
            {r[0] for r in self.select("RE", rows, n=2, process_X=[1], re_seed=1)[1:]}, {1, 2}
        )
        for method in ("RE", "BOMP"):
            with self.assertRaisesRegex(ValueError, "process group"):
                self.select(method, rows, n=2, process_X=[0])
        with self.assertRaisesRegex(ValueError, "process_X"):
            self.select("BOMP", n=2)

    def test_exhaustion_and_initialization(self):
        for method in ("PHYSBO", "PTR", "BLOX", "DOE", "RE", "SLESA", "NTS", "RSVM"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "eligible"):
                self.select(method, n=3, sample_mode="moderate")
        self.assertEqual(len(self.select(n=3)), 3)  # ES returns the remaining rows
        with self.assertRaisesRegex(ValueError, "fully measured"):
            self.select("PHYSBO", [["x", "a", "b"], [1, None, 2], [2, 3, None]], count=2)
        with self.assertRaisesRegex(ValueError, "physbo_score"):
            self.select("PHYSBO", physbo_score="bad")

    def test_ptr_ranges_and_no_complete_rows(self):
        for bounds in ([[4, 1]], [["max", "min"]], [[np.nan, 1]], [[1]]):
            with self.assertRaisesRegex(ValueError, "ptr_ranges"):
                self.select("PTR", [["x", "a"], [1, 0], [2, 1], [3, None]], ptr_ranges=bounds)
        rows = (
            [["x", "a", "b"]]
            + [[i, i if i % 2 else None, None if i % 2 else i] for i in range(10)]
            + [[10, None, None]]
        )
        bounds = [["min", "max"], [1, 5]]
        result = self.select(
            "PTR",
            rows,
            2,
            ptr_ranges=bounds,
            partial_observations=True,
            repropose_partial=False,
            output_res=True,
        )
        self.assertEqual(bounds, [["min", "max"], [1, 5]])
        self.assertEqual(result[1][0], 10)
        score = np.loadtxt("output_res.csv", delimiter=",", skiprows=1)[-1]
        self.assertTrue(0 <= score <= 1)

    def test_blox_small_training_set(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rows = [["x", "y"], [1, 2], [2, 3], [3, 4], [4, None]]
            self.assertEqual(self.select("BLOX", rows)[1], [3, 4.0])

    def test_combi_one_pair(self):
        rows = [["x", "y", "z", "w"]] + [
            [10 + i, 60 - i - i % 3, 30 + i % 3, i % 4 if i < 8 else None] for i in range(12)
        ]
        params = dict(combi_ranges=[[10, 90]] * 3, spread_elements=[[0, 1]])
        with self.assertRaisesRegex(ValueError, "at least two"):
            self.select("COMBI", rows, **params)
        result = self.select("COMBI", rows, n=2, **params)
        self.assertEqual(result[1][-1], result[2][-1])
        for action, *composition in result[1:]:
            self.assertEqual(action, -1)
            self.assertAlmostEqual(sum(composition), 100)

    def test_llmep_csv_in_prompt(self):
        rows = [["id", "desc,units", "a", "b"], ["003", 'a,"b"\nc', 4, None]]
        with patch("nimo.ai_tools.ai_tool_llmep.anthropic.Anthropic"):
            model = LLMEP(rows, None, 2, 1, None, None, "mock", 1, None, "test", None)
        _, features, train, pool = model.load_data()
        text, _ = model._build_candidates_text(features, train, pool)
        self.assertEqual(
            list(csv.reader(io.StringIO(text)))[1], ["0", "003", 'a,"b"\nc', "4", "unknown"]
        )

    def test_diagnostics_keep_constant_descriptors(self):
        for method, count, options in (
            ("PHYSBO", 1, {}),
            ("PHYSBO", 2, {"physbo_score": "EHVI"}),
            ("NTS", 1, {"sample_mode": "moderate", "minimization": True}),
            ("SLESA", 1, {"slesa_beta_max": 1.0, "slesa_beta_num": 4, "re_seed": 1}),
        ):
            with self.subTest(method=method, count=count):
                rows = [["x", "constant", "z", "a", "b"][:3+count]]
                for i in range(16):
                    measured = [i % 5 + 20, 16 - i][:count]
                    rows.append([i, 10, i % 2] + (measured if i < 8 else [None] * count))
                if method == "SLESA":
                    first = self.select(method, rows, count, 2, **options)
                    nimo.output_update(first, rows, count, [21, 25])
                for name in ("output_res.csv", "training_res.csv"):
                    Path(name).unlink(missing_ok=True)
                self.select(method, rows, count, 2, output_res=True, training_res=True, **options)
                paths = ["output_res.csv"]
                if method == "PHYSBO":
                    paths.append("training_res.csv")
                for name in paths:
                    with open(name, newline="") as stream:
                        header, *data = csv.reader(stream)
                    self.assertEqual(header[:3], rows[0][:3])
                    expected = [r[:3] for r in rows[1:] if (r[-1] is None) == (name == "output_res.csv")]
                    self.assertEqual([list(map(float, r[:3])) for r in data], expected)
                    self.assertTrue(all(len(r) == len(header) for r in data))
                    if method == "NTS":
                        self.assertTrue(all(float(r[3]) > 0 for r in data))

    def test_combi_requires_one_anchor_and_optional_initialization(self):
        rows = [["a", "b", "c", "y"], [10, 30, 60, None], [20, 30, 50, None]]
        options = dict(combi_ranges=[[1, 99]] * 3, spread_elements=[[0, 1]])
        with self.assertRaisesRegex(ValueError, "measured data"):
            self.select("COMBI", rows, n=3, **options)
        batch = self.select("COMBI", rows, n=3, physbo_score="RE", **options)
        self.assertEqual(len(batch), 4)
        rows[1][-1] = 1
        self.assertEqual(len(self.select("COMBI", rows, n=3, physbo_score="RE", **options)), 4)
        rows[2][-1] = 2
        with self.assertRaisesRegex(ValueError, "eligible"):
            self.select("COMBI", rows, n=3, **options)

    def test_model_input_errors(self):
        with self.assertRaisesRegex(ValueError, "measured data"):
            self.select("NTS", [["x", "y"], [1, None]], sample_mode="moderate")
        for method in ("BOMP", "PHYSBO"):
            with self.assertRaisesRegex(ValueError, "physbo_score"):
                self.select(method, [["x", "a", "b"], [1, None, None]], count=2, physbo_score="EI")

    def test_slesa_tied_initial_measurements_preserve_history(self):
        rows = [["x", "y"]] + [[i, None] for i in range(8)]
        options = dict(slesa_beta_max=1, slesa_beta_num=4, re_seed=1)
        first = self.select("SLESA", rows, n=2, **options)
        nimo.output_update(first, rows, 1, [5, 5])
        history = Path("slesa_log_index.csv")
        before = history.read_bytes()
        with self.assertRaisesRegex(ValueError, "distinct measurements"):
            self.select("SLESA", rows, n=2, **options)
        with self.assertRaisesRegex(ValueError, "num_proposals"):
            self.select("SLESA", rows, n=3, **options)
        self.assertEqual(history.read_bytes(), before)
        self.assertFalse(Path("slesa_log_e.csv").exists())

    def test_rsvm_small_training_set(self):
        rows = [["x", "y"], [0, 1], [1, 2], [2, 3], [3, None], [4, None]]
        self.assertEqual(self.select("RSVM", rows)[1][0], 4)
        rows[3][-1] = None
        with self.assertRaisesRegex(ValueError, "comparisons"):
            self.select("RSVM", rows)
