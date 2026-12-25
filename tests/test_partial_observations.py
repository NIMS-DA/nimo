"""Observation masks, selection eligibility and original candidate IDs."""
import csv
import io
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import nimo
from nimo.ai_tools.ai_tool_llmep import LLMEP
from nimo.ai_tools._selection_io import split_candidates


class PartialObservationsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(random.setstate, random.getstate())
        os.chdir(tmp.name)
        np.random.seed(5)
        self.rows = [['x', 'a', 'b'], [0, 1, 2], [1, 5, None], [2, None, 3],
                     [3, None, None], [4, 3, 2], [5, '', '']]

    def select(self, method, count, **options):
        with redirect_stdout(io.StringIO()):
            return nimo.selection(method, self.rows, None, 2, count, **options)

    def test_default_reproposes_without_partial_training(self):
        for name in ('BLOX', 'PTR'):
            with self.subTest(method=name), patch(
                f'nimo.ai_tools.ai_tool_{name.lower()}.{name}.calc_ai', return_value=[1]
            ) as calc:
                self.select(name, 1)
                args = calc.call_args.kwargs
                self.assertEqual(args['train_actions'].tolist(), [0, 4])
                self.assertEqual(args['test_actions'], [1, 2, 3, 5])

    def test_flags_independent(self):
        for learn in [False, True]:
            for retry in [False, True]:
                y, _, train, pool = split_candidates(
                    self.rows, 2, partial_observations=learn, repropose_partial=retry)
                self.assertEqual(train.tolist(), [0, 1, 2, 4] if learn else [0, 4])
                self.assertEqual(pool, [1, 2, 3, 5] if retry else [3, 5])
                self.assertEqual(np.isfinite(y).sum(axis=0).tolist(), [3, 3] if learn else [2, 2])
        for key in ('partial_observations', 'repropose_partial'):
            with self.assertRaisesRegex(ValueError, key):
                self.select('RE', 1, **{key: 'False'})

    def test_no_model(self):
        for method in ('ES', 'RE', 'DOE'):
            with self.subTest(method=method):
                for options, ids in [({}, {1, 2, 3, 5}), ({'repropose_partial': False}, {3, 5})]:
                    out = self.select(method, len(ids), mode='greedy', **options)
                    self.assertEqual({r[0] for r in out[1:]}, ids)
        with patch('nimo.ai_tools.ai_tool_doe.DOE.calc_ai', return_value=[3]) as calc:
            self.select('DOE', 1)
            self.assertEqual(calc.call_args.kwargs['train_actions'].tolist(), [0, 4])
            self.select('DOE', 1, repropose_partial=False)
        self.assertEqual(calc.call_args.kwargs['train_actions'].tolist(), [0, 1, 2, 4])

    def test_selected_properties_only_csv(self):
        with open('in.csv', 'w', newline='') as f:
            csv.writer(f).writerows([r + ['ignored' if i == 0 else 99] for i, r in enumerate(self.rows)])
        nimo.selection('ES', 'in.csv', 'out.csv', 3, 2, objective_indices=[1, 0], repropose_partial=False)
        with open('out.csv') as f:
            self.assertEqual(list(csv.reader(f)), [['actions', 'x'], ['3', '3.0'], ['5', '5.0']])

    def test_complete_policy_remaps_actions(self):
        for name in ['PHYSBO', 'BOMP']:
            method = f'nimo.ai_tools.ai_tool_{name.lower()}.{name}.calc_ai'
            with patch(method, return_value=[1]) as calc:
                self.assertEqual(self.select(name, 1, repropose_partial=False)[1], [3, 3.0])
                args = calc.call_args.kwargs
                self.assertEqual(args['train_actions'].tolist(), [0, 2])
                self.assertEqual(args['test_actions'], [1, 3])
                np.testing.assert_array_equal(args['X_all'].ravel(), [0, 3, 4, 5])
                self.assertEqual(self.select(name, 1)[1], [1, 1.0])
                self.assertEqual(calc.call_args.kwargs['test_actions'], [1, 2, 3, 5])
                with self.assertRaisesRegex(ValueError, 'complete training'):
                    self.select(name, 1, partial_observations=True)

    def test_llmep_known_values_and_eligibility(self):
        for options, retry in [({}, True), ({'repropose_partial': False}, False)]:
            with patch('nimo.ai_tools.ai_tool_llmep.anthropic.Anthropic'):
                model = LLMEP(self.rows, None, 2, 1, None, None, 'mock', 1, None, 'test',
                              None, **options)
            _, features, train, test = model.load_data()
            text, _ = model._build_candidates_text(features, train, test)
            self.assertIn('1,1,5,unknown', text)
            self.assertEqual(test, [1, 2, 3, 5] if retry else [3, 5])
            if not retry:
                with self.assertRaisesRegex(ValueError, 'unavailable'):
                    model._aggregate_votes({'runs': [{'selected_indices': [1]}]}, test)

    def test_ptr_known_values_and_batch(self):
        # A and B each have a different set of measurements. The fully
        # observed points are not required to fit independent GP models.
        self.rows = [['x', 'a', 'b'], [0, 0.5, None], [1, None, 4], [2, 0.3, None],
                     [3, None, 0.4], [4, None, None], [5, None, 0.6]]
        fits = []
        with patch('nimo.ai_tools.ai_tool_ptr.physbo.gp.Model') as factory:
            gp = factory.return_value
            gp.fit.side_effect = lambda x, y, config: fits.append(x.ravel().tolist())
            gp.get_post_fmean.side_effect = lambda x, z: np.full(len(z), 0.5)
            gp.get_post_fcov.side_effect = lambda x, z: np.ones(len(z))
            result = self.select('PTR', 2, partial_observations=True,
                                 ptr_ranges=[[0, 1], [0, 1]], output_res=True)
        self.assertEqual(fits[:2], [[0, 2], [1, 3, 5]])
        # One prediction fills one gap, without duplicating a real measurement.
        self.assertEqual(sum(map(len, fits[2:])), 6)
        self.assertEqual(len(set(r[0] for r in result[1:])), 2)
        scores = np.loadtxt('output_res.csv', delimiter=',', skiprows=1)
        self.assertEqual(scores[1, 2], 4)
        self.assertEqual(scores[1, 3], 0)
        self.assertGreater(scores[0, 3], scores[4, 3])

    def test_blox_reference_and_refit(self):
        from nimo.ai_tools import ai_tool_blox as blox
        self.rows = [['x', 'a', 'b']] + [[i, i, 6-i] for i in range(6)]
        self.rows.extend([[6, None, 9], [7, 10, None], [8, None, 8]])
        for mode in ('fixed', 'refit'):
            fits = []
            with patch.object(blox, 'GridSearchCV') as grid, patch.object(blox, 'RandomForestRegressor') as rf:
                grid.return_value.best_params_ = {'n_estimators': 10}
                rf.return_value.fit.side_effect = lambda x, y: fits.append(len(y))
                rf.return_value.predict.side_effect = lambda x: np.ones(len(x))
                out = self.select('BLOX', 2, partial_observations=True,
                                  output_res=True, blox_batch_mode=mode)
            self.assertEqual(fits[:2], [7, 8])
            self.assertEqual(sum(fits[2:]), 16 if mode == 'refit' else 0)
            self.assertNotEqual(out[1][0], out[2][0])
            predictions = np.loadtxt('output_res.csv', delimiter=',', skiprows=1)
            np.testing.assert_equal(predictions[:, 1:3], [[1, 9], [10, 1], [1, 8]])
            self.assertTrue(np.isfinite(predictions).all())
        self.rows = [self.rows[0]] + self.rows[-3:] + [[9, None, None]]
        with self.assertRaisesRegex(ValueError, 'fully measured'):
            self.select('BLOX', 1, partial_observations=True)
