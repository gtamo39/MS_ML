"""Unit tests for ``python/score_library.py`` (library scoring with the ADME_ML MLTrail models).

All fixtures are synthetic: fake compound ids, random values, public SMILES only. No vault and no
ADME_ML config are opened — the stages that need them are not touched here.

Run from the project root:

    python -m unittest tests.test_score_library -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/gtamo/Scripts')

from python.score_library import INV, assemble, distance_terms, featurize


class TestTransforms(unittest.TestCase):
    """The modelling space -> raw unit inverses, which give every printed ADME value."""

    def test_inverses(self):
        """log10 of 1 is 10, identity keeps the value, logit_pct of 0 is 50% unbound."""
        # the three transforms ADME_ENDPOINTS names
        self.assertAlmostEqual(float(INV['log10'](np.array([1.0]))[0]), 10.0)
        self.assertAlmostEqual(float(INV['identity'](np.array([2.5]))[0]), 2.5)
        self.assertAlmostEqual(float(INV['logit_pct'](np.array([0.0]))[0]), 50.0)


class TestDistanceTerms(unittest.TestCase):
    """The Tanimoto distances are computed in query blocks, which must not change the answer."""

    def test_blocks_match_one_call(self):
        """7 query rows in blocks of 2 give the same distances as one call on all 7."""
        rng = np.random.default_rng(0)
        q = rng.integers(0, 2, (7, 16)).astype(np.float32)
        ref = rng.integers(0, 2, (5, 16)).astype(np.float32)
        adme = SimpleNamespace(nn_tanimoto_dist=lambda a, b: 1.0 - (a @ b.T).max(1))   # stand-in metric
        # blocked and single-call results agree row by row
        blocked = distance_terms(q, {'d_train': ref}, 2, adme)['d_train']
        self.assertTrue(np.allclose(blocked, adme.nn_tanimoto_dist(q, ref)))


class TestFeaturizeResume(unittest.TestCase):
    """Featurization caches one parquet per chunk; a second call must not recompute them."""

    def test_chunks_are_cached(self):
        """4 public smiles in chunks of 2 give 2 parquets, and a second call rewrites neither."""
        df = pd.DataFrame({'compound': ['C_001', 'C_002', 'C_003', 'C_004'],
                           'smiles': ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'CCN']})
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            paths = featurize(df, work, 2, 2)
            # one chunk file per 2 compounds, each holding its own rows
            self.assertEqual([p.name for p in paths], ['feat_0000.parquet', 'feat_0001.parquet'])
            self.assertEqual(len(pd.read_parquet(paths[0])), 2)
            stamps = [p.stat().st_mtime_ns for p in paths]
            # a second call reuses the cache: the files are untouched
            featurize(df, work, 2, 2)
            self.assertEqual([p.stat().st_mtime_ns for p in paths], stamps)


class TestAssemble(unittest.TestCase):
    """The assembly joins the stage parquets onto the input compounds."""

    def _work(self, d):
        """Write one RF stage, one chemprop stage and one extra stage for 3 compounds, C_002 absent
        from the RF stage (it stands for a compound whose smiles did not featurize)."""
        work = Path(d)
        pd.DataFrame({'compound': ['C_001', 'C_003'], 'logd_pred': [1.0, 2.0],
                      'logd_confidence': [0.8, 0.4]}).to_parquet(work / 'rf_logd.parquet', index=False)
        pd.DataFrame({'compound': ['C_001', 'C_003'],
                      'logd_pred': [9.0, 9.5]}).to_parquet(work / 'cp_logd.parquet', index=False)
        pd.DataFrame({'compound': ['C_001', 'C_003'], 'Px_pred': [0.7, 0.2],
                      'Px_confidence': [0.4, 0.6]}).to_parquet(work / 'x_Px.parquet', index=False)
        return work

    def test_override_order_and_missing_row(self):
        """The chemprop value replaces the RF one, the RF confidence stays, and the compound with no
        features keeps its row with NaN."""
        df = pd.DataFrame({'compound': ['C_001', 'C_002', 'C_003'], 'smiles': ['CCO', 'bad', 'CCN']})
        with tempfile.TemporaryDirectory() as d:
            out = assemble(df, self._work(d), {'logd': {}}, {'logd': {}}, {'Px': {}},
                           ['logd'], str(Path(d) / 'preds.csv'))
        # the column order: ids, then the endpoint, then the extra classifier
        self.assertEqual(out.columns.tolist(),
                         ['compound', 'smiles', 'logd_pred', 'logd_confidence', 'Px_pred', 'Px_confidence'])
        # the chemprop value wins, and the confidence is still the RF one
        self.assertEqual(out.set_index('compound').loc['C_001', 'logd_pred'], 9.0)
        self.assertEqual(out.set_index('compound').loc['C_001', 'logd_confidence'], 0.8)
        # every input compound keeps a row; the unfeaturized one is NaN everywhere
        self.assertEqual(len(out), 3)
        self.assertTrue(out.set_index('compound').loc['C_002'].drop('smiles').isna().all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
