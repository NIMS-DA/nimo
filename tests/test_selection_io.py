"""Run from the repository root with python -m unittest discover -s tests."""
import csv
import io
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import nimo


def candidates_for(method):
    data = [['x1', 'x2', 'x3', 'y']] if method == 'COMBI' else [['x1', 'x2', 'y']]
    for i in range(12):
        y = [0.5, 1.0, 0.7, 0.4, 0.9, 1.1, 0.8, 0.6, None, '', np.nan, None][i]
        if method in ('PDC', 'BALD') and i < 8:
            y = 'alpha' if i % 2 else 'beta'
        if method == 'COMBI':
            data.append([10 + i, 60 - i - i % 3, 30 + i % 3, y])
        elif method == 'LLMEP':
            data.append(['sample-' + str(i), 'blue', y])
        else:
            data.append([i, i % 2, y])
    return data


def run_selection(method, list_input, list_output):
    candidates = candidates_for(method)
    original = deepcopy(candidates)
    source = candidates
    if not list_input:
        source = Path('candidates.csv')
        with source.open('w', newline='') as f:
            writer = csv.writer(f)
            for row in candidates:
                writer.writerow(['' if v is np.nan else v for v in row])
    destination = None if list_output else Path('proposals.csv')
    if method == 'LLMEP':
        Path('prompt.md').write_text('Choose two rows.', encoding='utf-8')
    options = {
        'RE': dict(re_seed=1),
        'BOMP': dict(process_X=[1]),
        'BALD': dict(bald_samples=32),
        'COMBI': dict(combi_ranges=[[10, 90]] * 3, spread_elements=[[0, 1], [0, 2], [1, 2]]),
        'NTS': dict(sample_mode='moderate', re_seed=1),
        'DOE': dict(mode='greedy'),
        'PTR': dict(ptr_ranges=[[0.3, 0.8]]),
        'SLESA': dict(slesa_beta_max=1.0, slesa_beta_num=5, re_seed=1),
        'LSE': dict(lse_threshold=0.7),
        'LLMEP': dict(num_runs=1, prompt_file='prompt.md', system_prompt_file='prompt.md',
                      llm_model='mock', api_key='test'),
    }
    np.random.seed(7)
    random.seed(7)
    # Only the external API is mocked. Run LLMEP parsing, voting and logging.
    with patch('nimo.ai_tools.ai_tool_llmep.anthropic.Anthropic') as client:
        response = client.return_value.messages.create.return_value
        response.content = [SimpleNamespace(type='text', text='{"runs":[{"run":1,"selected_indices":[10,8]}]}')]
        response.stop_reason = 'end_turn'
        response.usage = None
        response.model_dump.return_value = {}
        result = nimo.selection(method=method, input_file=source, output_file=destination,
                                num_objectives=1, num_proposals=2, **options.get(method, {}))
    if candidates != original:
        raise AssertionError('Input mutated')
    return result


class SelectionIOTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tempdir.name)
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())

    def test_modes(self):
        for method in nimo.selection.available_methods:
            expected = None
            for list_input, list_output in [(False, False), (False, True), (True, False), (True, True)]:
                with self.subTest(method=method, list_input=list_input, list_output=list_output):
                    folder = Path(self.tempdir.name, f'{method}-{list_input}-{list_output}')
                    folder.mkdir()
                    os.chdir(folder)
                    with redirect_stdout(io.StringIO()):
                        result = run_selection(method, list_input, list_output)
                    self.assertEqual(Path('candidates.csv').exists(), not list_input)
                    self.assertEqual(Path('proposals.csv').exists(), not list_output)
                    if list_output:
                        self.assertIsInstance(result, list)
                        for row in result[1:]:
                            self.assertIs(type(row[0]), int)
                            if method != 'LLMEP':
                                self.assertTrue(all(type(v) is float for v in row[1:]))
                        table = result
                    else:
                        self.assertIsInstance(result, nimo.selection)
                        with open('proposals.csv', newline='') as f:
                            reader = csv.reader(f)
                            table = [next(reader)]
                            for action, *values in reader:
                                table.append([int(action)] + (values if method == 'LLMEP' else list(map(float, values))))
                    self.assertEqual(table[0], ['actions'] + candidates_for(method)[0][:-1])
                    self.assertEqual(len(table), 3)
                    if method == 'COMBI':
                        for action, *values in table[1:]:
                            self.assertEqual(action, -1)
                            self.assertAlmostEqual(sum(values), 100)
                    else:
                        for action, *values in table[1:]:
                            self.assertIn(action, range(8, 12))
                            self.assertEqual(values, candidates_for(method)[action + 1][:-1])
                    if expected is None:
                        expected = table
                    self.assertEqual(table, expected)
                    if list_input and list_output and method not in ('SLESA', 'LLMEP'):
                        self.assertEqual(list(folder.iterdir()), [])

    def test_multiple_objectives(self):
        rows = [['T, K', 'y1', 'y2'], [100, 2, 3], [200, None, ''], [300, np.nan, np.nan]]
        self.assertEqual(nimo.selection('ES', rows, None, 2, 2),
                         [['actions', 'T, K'], [1, 200.0], [2, 300.0]])

    def test_physbo_three_of_fifty(self):
        full = [['x', 'z'] + [f'y{i}' for i in range(50)]]
        reduced = [['x', 'z', 'y0', 'y8', 'y13']]
        for i in range(16):
            # Ignored properties have the opposite observation pattern.
            values = [None if i < 10 else 'ignored'] * 50
            targets = [i**2, i % 3, (10 - i)**2] if i < 10 else [None] * 3
            values[0], values[8], values[13] = targets
            if i == 10:
                values[0], values[13] = 100, 0  # missing y8 only
            full.append([i, i % 2] + values)
            reduced.append([i, i % 2] + targets)
        original = deepcopy(full)
        source = Path('full.csv')
        with source.open('w', newline='', encoding='utf-8-sig') as f:
            csv.writer(f).writerows(full)
        before = source.read_bytes()

        def run(data, count, indices=None, destination=None):
            np.random.seed(7)
            with redirect_stdout(io.StringIO()):
                result = nimo.selection('PHYSBO', data, destination, count, 2,
                                        objective_indices=indices,
                                        output_res=True, training_res=True)
            if destination is not None:
                self.assertEqual(result.num_objectives, 50)
                self.assertEqual(result.input_file, source)
                with destination.open() as f:
                    rows = csv.reader(f)
                    result = [next(rows)] + [[int(i), float(x), float(z)] for i, x, z in rows]
            diagnostics = []
            for name, n in [('training_res.csv', 10), ('output_res.csv', 6)]:
                with open(name) as f:
                    header, *rows = csv.reader(f)
                self.assertEqual(header, reduced[0] + ['variance0', 'variance1', 'variance2'])
                self.assertEqual(len(rows), n)
                diagnostics.extend(rows)
            return result, np.asarray(diagnostics, dtype=float)

        expected, predictions = run(reduced, 3)
        self.assertEqual(expected[0], ['actions', 'x', 'z'])
        self.assertEqual(len(expected), 3)
        for data, out in [(full, None), (source, Path('proposals.csv'))]:
            proposals, actual = run(data, 50, [0, 8, 13], out)
            self.assertEqual(proposals, expected)
            np.testing.assert_allclose(actual, predictions)
        self.assertEqual(full, original)
        self.assertEqual(source.read_bytes(), before)

    def test_selected_order_and_incomplete_rows(self):
        rows = [['x', 'a', 'b', 'c'], [1, 11, None, 31], [2, 12, 22, ''],
                [3, np.nan, 23, 33], [4, None, 24, None]]
        with patch('nimo.ai_tools.ai_tool_physbo.PHYSBO.calc_ai', return_value=[1]) as calc:
            nimo.selection('PHYSBO', rows, None, 3, 1, objective_indices=[2, 0])
        data = calc.call_args.kwargs
        np.testing.assert_array_equal(data['X_all'], [[1], [2], [3], [4]])
        np.testing.assert_array_equal(data['t_train'], [[31, 11]])
        np.testing.assert_array_equal(data['train_actions'], [0])
        self.assertEqual(data['test_actions'], [1, 2, 3])
        self.assertEqual(nimo.selection('ES', rows, None, 3, 1, objective_indices=[1]),
                         [['actions', 'x'], [0, 1.0]])

    def test_invalid_objective_indices(self):
        rows = [['x', 'a', 'b'], [1, None, None]]
        for indices in ([], [0, 0], [-1], [2], [0.5], ['0'], [True], 0, [[1]]):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, 'objective_indices'):
                nimo.selection('PHYSBO', rows, None, 2, 1, objective_indices=indices)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            nimo.selection('NTS', rows, None, 2, 1, objective_indices=[0, 1])
        source = Path('candidates.csv')
        source.write_text('x,a,b\n1,,\n')
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            nimo.selection('ES', source, source, 2, 1, objective_indices=[0])

    def test_invalid_table(self):
        for rows in ([], [['x', 'y']], [1, 2], [[1, 2], [2, None]], [['x', 'y'], [1]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                nimo.selection('RE', rows, None, 1, 1)

    def test_extra_outputs(self):
        rows = candidates_for('PHYSBO')
        with redirect_stdout(io.StringIO()):
            nimo.selection('PHYSBO', rows, None, 1, 1, output_res=True, training_res=True)
            nimo.selection('BALD', candidates_for('BALD'), None, 1, 1,
                           bald_samples=32, bald_log_file='diagnostics.json')
        self.assertEqual(rows[0], ['x1', 'x2', 'y'])
        self.assertEqual({p.name for p in Path.cwd().iterdir()},
                         {'output_res.csv', 'training_res.csv', 'diagnostics.json'})


class CandidateWidthTest(unittest.TestCase):
    def test_csv_width_matches_header_even_when_all_rows_agree(self):
        from nimo.ai_tools._selection_io import validate_candidates

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidates.csv"
            for row in ("1,A", "1,2,3,A"):
                with self.subTest(row=row):
                    path.write_text(f"x,y,label\n{row}\n{row}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Candidate row 2 must have 3 columns"):
                        validate_candidates(path, 1)
