"""Unit tests for ``python/MS_build_ML.py`` (OUTPUT activity models).

All fixtures are synthetic: fake compound ids, random features, public SMILES only.

Run from the project root:

    python -m unittest tests.test_ms_build_ml -v
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                       # headless — before any pyplot import

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/gtamo/Scripts')

from sklearn.ensemble import RandomForestClassifier
import ML_Class
from python.MS_build_ML import OUTPUT


class NoRegistry:
    """Registry stand-in for a dry run: any call fails the test."""
    def __getattr__(self, attr):
        raise AssertionError(f'dry run touched the registry ({attr})')


class FakeRegistry:
    """Registry stand-in for a real run: an empty vault that records each add()."""
    def __init__(self):
        self.added = []

    def list(self):
        return pd.DataFrame({'id': [], 'experiment_name': []})

    def add(self, **kw):
        self.added.append(kw)
        return 7


def synthetic(n=120, seed=0):
    """MS / MF_features / serac_df with ndown spread over 0..40 and 6 features that carry it."""
    rng = np.random.default_rng(seed)
    ids = [f'C-{i:04d}' for i in range(n)]
    ndown = rng.integers(0, 41, n)
    feats = pd.DataFrame(rng.normal(size=(n, 6)) + ndown[:, None] / 20, columns=[f'F{i}' for i in range(6)])
    data = SimpleNamespace(MS=pd.DataFrame({'compound': ids, 'ndown': ndown}),
                           MF_features=feats.assign(compound=ids)[['compound'] + list(feats.columns)],
                           serac_df=pd.DataFrame({'compound': ids, 'smiles': ['CCO'] * n}))
    return data


def params(registry):
    """PARAMS stand-in with the three model names and a registry."""
    return SimpleNamespace(FEATURES_TYPE='MF_2048', registry=registry, NON_SILENT_MODEL_NAME='t_non_silent',
                           SINGLELOW_MODEL_NAME='t_single_low', HIGH_MODEL_NAME='t_high')


def rf():
    """small seeded forest, so two runs give the same CV"""
    return RandomForestClassifier(n_estimators=20, random_state=0, n_jobs=1)


class TestActivityModelDryRun(unittest.TestCase):

    def test_dry_run_keeps_the_registry_closed(self):
        """
        Input: synthetic library, a registry that fails on any call, dry_run=True for the 3 models.
        Expected: no registry call, model ids None, one CV row per compound with the right label rule,
        and metrics = ML_Class.metrics_from_pred_df of the stored predictions.
        Rationale: the notebook replicates the CV of a CLI push without writing to MLTrail.
        """
        data, out = synthetic(), OUTPUT()
        p = params(NoRegistry())
        out.save_non_silent_model(data, p, model=rf(), dry_run=True)
        out.save_single_low_model(data, p, model=rf(), dry_run=True)
        out.save_high_model(data, p, model=rf(), dry_run=True)
        ndown = data.MS.set_index('compound')['ndown']
        for cv, mid, pred, rule in ((out.non_silent_cv, out.non_silent_model_id, out.non_silent_pred, lambda x: x > 0),
                                    (out.single_low_cv, out.single_low_model_id, out.single_low_pred, lambda x: x.between(1, 12)),
                                    (out.high_cv, out.high_model_id, out.high_pred, lambda x: x > 25)):
            # no id on a dry run
            self.assertIsNone(mid)
            # one CV row per compound, the columns of ML_Class (it stores each id as a 1-element array)
            cmp = pred['compound'].map(lambda a: np.ravel(a)[0])
            self.assertEqual(sorted(cmp), sorted(data.MS['compound']))
            self.assertEqual(pred.columns.tolist(), ['compound', 'fold', 'real_y', 'pred_y', 'probas'])
            # the label follows the model's rule
            self.assertTrue((pred['real_y'].to_numpy() == rule(ndown.loc[cmp]).astype(int).to_numpy()).all())
            # the metrics are those of the stored predictions
            self.assertEqual(cv, ML_Class.metrics_from_pred_df(pred))

    def test_dry_run_cv_equals_the_registered_cv(self):
        """
        Input: the same synthetic library twice: dry run, then a real run on an empty fake vault.
        Expected: the same CV predictions, the registered metrics = the dry-run metrics rounded to 3,
        one add() call and the id it returns.
        Rationale: the numbers seen in the notebook are the ones the CLI will push.
        """
        data = synthetic(seed=1)
        dry, real, reg = OUTPUT(), OUTPUT(), FakeRegistry()
        dry.save_high_model(data, params(NoRegistry()), model=rf(), dry_run=True)
        real.save_high_model(data, params(reg), model=rf())
        # same CV predictions on both paths
        pd.testing.assert_frame_equal(dry.high_pred, real.high_pred)
        # one registration with the dry-run metrics, and its id stored
        self.assertEqual(len(reg.added), 1)
        self.assertEqual(reg.added[0]['metrics'], {k: round(v, 3) for k, v in dry.high_cv.items()})
        self.assertEqual(real.high_model_id, 7)
        self.assertEqual(reg.added[0]['experiment_name'], 't_high')


if __name__ == '__main__':
    unittest.main()
