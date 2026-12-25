"""Extended multi-objective checks. Run explicitly with
python -m unittest discover -s tests -p selection_matrix.py -v
"""

import contextlib
import csv
import io
import itertools
import json
import os
import random
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import nimo


def run_batch(method, use_partial, repropose, mode, list_input, list_output, minimize):
    pool = [["x", "z"] + [f"y{i}" for i in range(50)]]
    for i in range(20):
        targets = ["not numeric"] * 50
        targets[0], targets[8], targets[13] = ((i + 3) % 7, i % 4 - 0.2 * i, i**2)
        if i in (0, 3, 11):
            targets[0] = None
        if i in (2, 13):
            targets[8] = ""
        if i == 8:
            targets[13] = None
        if i >= 14:
            targets[0] = targets[8] = targets[13] = None
        pool.append([i, i % 2] + targets)
    original = deepcopy(pool)
    source = pool if list_input else Path("input.csv")
    if not list_input:
        with source.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_ALL).writerows(pool)
        saved = source.read_bytes()
    np.random.seed(7)
    random.seed(7)
    eligible = [0, 2, 3, 8, 11, 13] if repropose else []
    eligible.extend(range(14, 20))
    destination = None if list_output else Path("output.csv")
    with patch("nimo.ai_tools.ai_tool_llmep.anthropic.Anthropic") as client:
        Path("prompt.md").write_text("Propose two candidates")
        resp = client.return_value.messages.create.return_value
        resp.content = [
            SimpleNamespace(
                type="text",
                text=json.dumps(dict(runs=[dict(run=1, selected_indices=eligible[:2])])),
            )
        ]
        resp.stop_reason = "end_turn"
        resp.usage = None
        resp.model_dump.return_value = {}
        proposals = nimo.selection(
            method,
            source,
            destination,
            50,
            2,
            objective_indices=[13, 0, 8],
            partial_observations=use_partial,
            repropose_partial=repropose,
            mode="greedy",
            process_X=[1],
            blox_batch_mode=mode,
            minimization=minimize,
            ptr_ranges=[["min", "max"], [2, 5], [-1, 2]],
            re_seed=1,
            output_res=True,
            training_res=True,
            prompt_file="prompt.md",
            system_prompt_file="prompt.md",
            num_runs=1,
            api_key="mock",
            llm_model="mock",
        )
    assert original == pool
    if not list_input:
        assert saved == source.read_bytes()
    if not list_output:
        with destination.open() as f:
            proposals = list(csv.reader(f))
    assert proposals[0] == ["actions", "x", "z"] and len(proposals) == 3, proposals
    data = np.asarray(proposals[1:], float)
    chosen = data[:, 0].astype(int).tolist()
    assert len(set(chosen)) == 2 and set(chosen) <= set(eligible), proposals
    np.testing.assert_array_equal(data[:, 1], chosen)
    np.testing.assert_array_equal(data[:, 2], np.array(chosen) % 2)
    if method in ("RE", "BOMP"):
        assert data[0, 2] == data[1, 2]
    if method in ("BLOX", "PTR", "PHYSBO", "BOMP"):
        with open("output_res.csv") as f:
            h, *results = csv.reader(f)
        assert h[:5] == ["x", "z", "y13", "y0", "y8"], h
        d = np.array(results, float)
        assert np.isfinite(d).all(), d
        np.testing.assert_array_equal(d[:, 0], eligible)
        if use_partial and repropose:
            for row in d:
                for j, k in enumerate([13, 0, 8]):
                    measured = pool[int(row[0]) + 1][k + 2]
                    if measured not in (None, ""):
                        assert np.isclose(row[j + 2], measured)
        if method in ("PHYSBO", "BOMP"):
            training = np.loadtxt("training_res.csv", delimiter=",", skiprows=1)
            np.testing.assert_array_equal(training[:, 0], [1, 4, 5, 6, 7, 9, 10, 12])
    return chosen


class SelectionMatrix(unittest.TestCase):
    def test_three_of_fifty(self):
        """Cross-check all four I/O modes for each supported combination."""
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        for method in ("RE", "ES", "DOE", "LLMEP", "PHYSBO", "BOMP", "PTR", "BLOX"):
            cases = itertools.product(
                (False, True) if method in ("PTR", "BLOX") else (False,),
                (False, True),
                ("fixed", "refit") if method == "BLOX" else ("fixed",),
                (False, True) if method in ("PHYSBO", "BOMP") else (False,),
            )
            for partial, repropose, mode, minimize in cases:
                reference = None
                for list_input, list_output in itertools.product((False, True), repeat=2):
                    with self.subTest(
                        method=method,
                        partial=partial,
                        repropose=repropose,
                        mode=mode,
                        minimize=minimize,
                        list_input=list_input,
                        list_output=list_output,
                    ):
                        with (
                            tempfile.TemporaryDirectory() as tmp,
                            contextlib.redirect_stdout(io.StringIO()),
                        ):
                            cwd = os.getcwd()
                            try:
                                os.chdir(tmp)
                                chosen = run_batch(
                                    method,
                                    partial,
                                    repropose,
                                    mode,
                                    list_input,
                                    list_output,
                                    minimize,
                                )
                            finally:
                                os.chdir(cwd)
                        if reference is None:
                            reference = chosen
                        self.assertEqual(chosen, reference)
