"""Unit tests for ``python/functions.py``.

Coverage tiers:
  - **Tier A (behavioural):** deterministic data-transform / enrichment / stats
    helpers — assert real expected values.
  - **Tier B (smoke):** plot / parallel / file-IO helpers — run under the Agg
    backend (or a tmp dir) and assert they don't raise and return / write the
    right kind of thing (can't assert pixels).
  - **Tier C (skipped):** the two interactive 3D builders and the live
    OpenTargets call — explicit ``@unittest.skip`` so the gaps are visible.

All fixtures are synthetic; any chemistry uses public SMILES / HGNC symbols only
(no project data). File fixtures live in ``tests/data/``.

Run from the project root:

    python -m unittest tests.test_functions -v
"""
import sys
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                       # headless — before any pyplot import
import matplotlib.pyplot as plt

# Project root + Scripts on sys.path so imports work regardless of CWD.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/gtamo/Scripts')
DATA = Path(__file__).resolve().parent / 'data'

import python.functions as fn


# ----------------------------------------------------------------------
# Shared fixtures (synthetic; public symbols only)
# ----------------------------------------------------------------------

def _gene2term(rows, collection='C'):
    """rows: list of (gene, term_id, term_name) -> gene2term long frame."""
    return pd.DataFrame(rows, columns=['gene', 'term_id', 'term_name']).assign(collection=collection)


def _func_enrich(rows):
    """rows: list of (compound, function, gsea_NES) -> tidy enrichment frame."""
    return pd.DataFrame(rows, columns=['compound', 'function', 'gsea_NES'])


def _ms_two_tranches():
    """Small MS metadata across two screening tranches (every activity bin present)."""
    return pd.DataFrame({'date': ['2026-06-01'] * 3 + ['2026-06-16'] * 3,
                         'activity': ['Silent', 'Low (2-10)', 'High (>25)',
                                      'Silent', 'Single (1)', 'Medium (11-25)']})


def _volcano_genes():
    """One compound: 12 significant-down genes D00..D11 whose score grows with the index, one up, one ns."""
    i = np.arange(12)
    down = pd.DataFrame({'genes': [f'D{k:02d}' for k in i], 'logfc': -1.5 - 0.2 * i,
                         'pvalue': 10.0 ** -(2 + i), 'significant': 1.0})
    rest = pd.DataFrame({'genes': ['UP1', 'NS1'], 'logfc': [2.0, 0.1],
                         'pvalue': [1e-4, 0.8], 'significant': [1.0, 0.0]})
    return pd.concat([down, rest], ignore_index=True).assign(compound='C1')


class _MockReg:
    """Stand-in for the ML_Reg module: a fixed-R² CV harness so plate-drop
    orchestration can be tested without the real regressor."""
    def __init__(self, r2=0.5):
        self.r2 = r2

    def run_K_Fold_Xval_Regression(self, ml, **kw):
        return None, pd.DataFrame({'real': [0.0], 'pred': [0.0]})

    def get_reg_metrics_from_preddf(self, df_pred, v=False):
        return {'r2': self.r2}


# ======================================================================
# Tier A — MS / df_raw collapse
# ======================================================================

class TestMSCollapse(unittest.TestCase):

    def test_keep_latest_batch_then_date(self):
        """A screened under batch 1 & 2 -> keep batch 2 (both gene rows); B
        under batch 1 on two dates -> keep the later date. All gene rows of the
        winning (batch,date) survive."""
        df = pd.DataFrame([
            ('A', 1, '2024-01-01', 'g1'), ('A', 1, '2024-01-01', 'g2'),
            ('A', 2, '2024-01-01', 'g1'), ('A', 2, '2024-01-01', 'g2'),
            ('B', 1, '2024-01-01', 'g1'), ('B', 1, '2024-02-01', 'g1'),
        ], columns=['compound', 'batch', 'date', 'genes'])
        out = fn.keep_latest_batch_per_compound(df, verbose=False)
        # A keeps only its highest batch (2), both gene rows
        self.assertEqual(set(out.loc[out['compound'] == 'A', 'batch']), {2})
        # B keeps only its latest date
        self.assertEqual(set(out.loc[out['compound'] == 'B', 'date']), {'2024-02-01'})
        # winning screens: A(batch2)=2 rows + B(latest date)=1 row = 3
        self.assertEqual(len(out), 3)

    def test_collapse_ms_latest_measurement_keeps_value_stamps_earliest_date(self):
        """SRB1 (ndown=3, 2026-06-01) + (ndown=5, 2026-06-16) collapses to one
        row with the LATEST measurement (ndown=5) stamped with the EARLIEST date
        (2026-06-01)."""
        ms = pd.DataFrame({'compound': ['SRB1', 'SRB1', 'SRB2'],
                           'ndown': [3, 5, 1],
                           'date': ['2026-06-01', '2026-06-16', '2026-06-10']})
        out = fn.collapse_ms_latest_measurement(ms, verbose=False)
        row = out[out['compound'] == 'SRB1'].iloc[0]
        # one row per compound
        self.assertEqual(len(out), 2)
        # latest measurement kept
        self.assertEqual(row['ndown'], 5)
        # stamped with earliest date
        self.assertEqual(pd.Timestamp(row['date']), pd.Timestamp('2026-06-01'))


# ======================================================================
# Tier A — proteomics loader (synthetic raw + metadata exports)
# ======================================================================

class TestLoadProteomics(unittest.TestCase):

    def test_serac_mode_dedups_filters_and_joins(self):
        """serac recipe: drop the exclude_sources rows (compared upper-case), keep
        the latest-dated row per Molecule Name, drop noisy plates, and keep only
        molecule-batches present in the metadata. SRB-0388 (VENDOR, excluded as
        'vendor') is dropped from MS; SRB-0386 survives MS but its only raw rows
        are on Plate12 (dropped); SRB-0385 keeps its 2026-04-29 row over the
        2026-04-01 one. Both frames carry the source."""
        df_raw, MS = fn.load_proteomics_data(
            str(DATA / 'sample_px_raw_serac.csv'),
            str(DATA / 'sample_px_meta_serac.csv'),
            exclude_sources=['vendor'], verbose=False)
        # the excluded compound is filtered out of the metadata
        self.assertEqual(set(MS['Molecule Name']),
                         {'SRB-0000385', 'SRB-0000386', 'SRB-0000387'})
        # the metadata Source becomes source, upper-cased, on MS and on the raw rows of its batch
        self.assertEqual(set(MS['source']), {'SERAC'})
        self.assertEqual(set(df_raw['source']), {'SERAC'})
        # one row per compound after the latest-date dedup
        self.assertEqual(len(MS), 3)
        # SRB-0385 keeps its latest screen date
        kept = MS.loc[MS['Molecule Name'] == 'SRB-0000385',
                      'MSData - Proteomics activities: Date'].iloc[0]
        self.assertEqual(pd.Timestamp(kept), pd.Timestamp('2026-04-29'))
        # raw keeps only 0385 (0386 dropped by Plate12, 0388 not in MS)
        self.assertEqual(set(df_raw['compound']), {'SRB-0000385', 'SRB-0000387'})
        # MoleculeBatchID split into compound + batch
        self.assertEqual(set(df_raw['batch']), {'001'})

    def test_default_excludes_bms_only(self):
        """The default exclude_sources is ('BMS',), not the old 'SERAC only' rule:
        a source that is not excluded (here VENDOR, as EVOTEC in the real data)
        stays in MS and in df_raw, with its own source."""
        df_raw, MS = fn.load_proteomics_data(
            str(DATA / 'sample_px_raw_serac.csv'),
            str(DATA / 'sample_px_meta_serac.csv'),
            verbose=False)
        # SRB-0388 (VENDOR) stays in the metadata
        self.assertIn('SRB-0000388', set(MS['Molecule Name']))
        # its raw rows stay too, tagged with its source
        self.assertEqual(df_raw.groupby('compound')['source'].first().to_dict(),
                         {'SRB-0000385': 'SERAC', 'SRB-0000387': 'SERAC', 'SRB-0000388': 'VENDOR'})

    def test_cddvault_mode_renames_and_filters(self):
        """cddvault recipe: rename SMILES->smiles + raw 'unique'->'uniquecontrast',
        auto-detect the 'Batch Molecule-Batch ID' join key, drop Plate15, and keep
        only molecule-batches in the metadata (SRB-0392 absent from metadata is
        dropped by the inner join)."""
        df_raw, MS = fn.load_proteomics_data(
            str(DATA / 'sample_px_raw_cddvault.csv'),
            str(DATA / 'sample_px_meta_cddvault.csv'),
            mode='cddvault', verbose=False)
        # SMILES renamed on the metadata side
        self.assertIn('smiles', MS.columns)
        self.assertNotIn('SMILES', MS.columns)
        # raw 'unique' aligned to the earlier tranche's 'uniquecontrast'
        self.assertIn('uniquecontrast', df_raw.columns)
        self.assertNotIn('unique', df_raw.columns)
        # only 0390 survives (0391 dropped by Plate15, 0392 not in metadata)
        self.assertEqual(set(df_raw['compound']), {'SRB-0000390'})
        # the unprefixed 'Source' ('Serac', as in the 20260529 export) is read and upper-cased
        self.assertEqual(set(MS['source']), {'SERAC'})
        self.assertEqual(set(df_raw['source']), {'SERAC'})

    def test_bad_mode_raises(self):
        """An unknown mode raises ValueError rather than silently mis-loading."""
        # only 'serac' / 'cddvault' are valid recipes
        with self.assertRaises(ValueError):
            fn.load_proteomics_data(str(DATA / 'sample_px_raw_serac.csv'),
                                    str(DATA / 'sample_px_meta_serac.csv'),
                                    mode='nonsense', verbose=False)


# ======================================================================
# Tier A — FBX tranche loader (synthetic MEASURE / REPORT exports)
# ======================================================================

class TestLoadFbxTranche(unittest.TestCase):

    FBX = DATA / 'fbx'

    def test_main_tranche_crosswalk_and_filters(self):
        """One FBX folder -> (df_raw_fbx, MS_fbx). REPORT maps uniquecontrast ->
        srbnumber -> compound+batch; KO plate dropped (uc5), control (SRB-0099)
        + contaminant (SRB-0002) dropped, QC contrast with no srbnumber (ucQC)
        dropped; MS keeps the max-nr_down row per compound (SRB-0001 -> 8)."""
        dfx, msx = fn.load_fbx_tranche(str(self.FBX / '20260616'),
                                       control_compounds=['SRB-0000099'],
                                       contaminants=['SRB-0000002'], verbose=False)
        # exact target schemas
        self.assertEqual(list(dfx.columns), fn.FBX_DFRAW_COLS)
        self.assertEqual(list(msx.columns), fn.FBX_MS_COLS)
        # only the two clean compounds survive every filter
        self.assertEqual(set(dfx['compound']), {'SRB-0000001', 'SRB-0000005'})
        # uc1(2 genes)+uc2(1)+uc6(1) = 4 per-gene rows; KO/control/contaminant/QC gone
        self.assertEqual(len(dfx), 4)
        # KO plate removed entirely
        self.assertNotIn('PwKO1', set(dfx['MSPlate']))
        # srbnumber split into compound + batch
        self.assertEqual(set(dfx['batch']), {'001'})
        # MS: one row per compound, representative = max nr_down
        self.assertEqual(set(msx['compound']), {'SRB-0000001', 'SRB-0000005'})
        self.assertEqual(msx.loc[msx['compound'] == 'SRB-0000001', 'ndown'].item(), 8)
        # origin tag + parsed tranche date
        self.assertTrue((msx['origin'] == 'MS20260616').all())
        self.assertEqual(pd.Timestamp(msx['date'].iloc[0]), pd.Timestamp('2026-06-16'))

    def test_reexport_suffix_folder_globs_and_dates(self):
        """A '_2' re-export folder (files named *_FBX_MEASURE_02.csv) is globbed
        despite the suffix; origin keeps the full folder name while the date
        parses from the leading YYYYMMDD."""
        dfx, msx = fn.load_fbx_tranche(str(self.FBX / '20260616_2'), verbose=False)
        # the *_02 file was found and loaded
        self.assertEqual(set(dfx['compound']), {'SRB-0000001'})
        # origin keeps the distinct folder name ...
        self.assertTrue((msx['origin'] == 'MS20260616_2').all())
        # ... but the date still parses (leading 8 digits)
        self.assertEqual(pd.Timestamp(msx['date'].iloc[0]), pd.Timestamp('2026-06-16'))


# ======================================================================
# Tier A — Px database (RDS) source + MS derived from df_raw
# ======================================================================

def _rds_tables():
    """The four FBX tables a fake Px database serves, in the real column order.

    uc1 is inserted two times (id 1, then id 5 with a different logfc); uc2 sits in both the main
    and the glues table; uc8 has no date in PX_DATES. uc4 exists only in the archive.
    """
    measure = pd.DataFrame([
        # uc1, gene A: the OLD insert, then the NEW one
        dict(id=1, pg='P1', genes='AAA', uniquecontrast='uc1', logfc=-0.5, pvalue=1e-3, adjpval=0.01, significant=1, plate='Pw01'),
        dict(id=5, pg='P1', genes='AAA', uniquecontrast='uc1', logfc=-2.0, pvalue=1e-9, adjpval=0.01, significant=1, plate='Pw01'),
        dict(id=2, pg='P2', genes='BBB', uniquecontrast='uc2', logfc=-9.9, pvalue=1e-9, adjpval=0.01, significant=1, plate='Pw02'),
        dict(id=3, pg='P3', genes='CCC', uniquecontrast='uc3', logfc=-1.0, pvalue=1e-4, adjpval=0.02, significant=1, plate='Pw03'),
        dict(id=4, pg='P4', genes='DDD', uniquecontrast='uc8', logfc=-1.0, pvalue=1e-4, adjpval=0.02, significant=1, plate='Pw08'),
    ])
    glues = pd.DataFrame([
        dict(id=7, pg='P2', genes='BBB', uniquecontrast='uc2', logfc=-3.0, pvalue=1e-6, adjpval=0.01, significant=1, plate='Pw02'),
    ])
    report = pd.DataFrame([
        dict(id=1, uniquecontrast='uc1', srbnumber='SRB-0000001-001', plate='Pw01', nr_down=4, activity='Low (2-10)'),
        dict(id=2, uniquecontrast='uc2', srbnumber='SRB-0000002-001', plate='Pw02', nr_down=1, activity='Single (1)'),
        dict(id=3, uniquecontrast='uc3', srbnumber='SRB-0000003-001', plate='Pw03', nr_down=30, activity='High (>25)'),
        dict(id=4, uniquecontrast='uc8', srbnumber='SRB-0000008-001', plate='Pw08', nr_down=2, activity='Low (2-10)'),
    ])
    glues_report = pd.DataFrame([
        dict(id=7, uniquecontrast='uc2', srbnumber='SRB-0000002-001', plate='Pw02', nr_down=9, activity='Low (2-10)'),
    ])
    return {'px_fbx_measure': measure, 'px_fbx_glues': glues,
            'px_fbx_report': report, 'px_fbx_glues_report': glues_report}


class TestLoadFbxRds(unittest.TestCase):
    """fn.load_fbx_rds — the Px database as the FBX source, one entry per experiment date."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        pd.DataFrame([
            dict(uniquecontrast='uc1', molecule_batch_id='SRB-0000001-001', plate='Pw01', date='2026-06-16', source='FBX'),
            dict(uniquecontrast='uc2', molecule_batch_id='SRB-0000002-001', plate='Pw02', date='2026-06-16', source='FBX'),
            dict(uniquecontrast='uc3', molecule_batch_id='SRB-0000003-001', plate='Pw03', date='2026-06-30', source='FBX'),
            dict(uniquecontrast='uc4', molecule_batch_id='SRB-0000004-001', plate='Pw04', date='2026-06-30', source='FBX'),
            dict(uniquecontrast='uc9', molecule_batch_id='SRB-0000009-001', plate='Pw09', date='2026-04-29', source='df_raw'),
        ]).to_csv(root / 'PX_dates.csv', index=False)
        # the archive holds uc4 (the database lacks it) and a stale uc1 (the database wins)
        pd.DataFrame([
            dict(id=90, pg='P4', genes='EEE', uniquecontrast='uc4', logfc=-1.5, pvalue=1e-5, adjpval=0.01, significant=1, plate='Pw04'),
            dict(id=91, pg='P1', genes='AAA', uniquecontrast='uc1', logfc=-0.1, pvalue=0.5, adjpval=0.9, significant=0, plate='Pw01'),
        ]).to_parquet(root / 'fbx_measure.parquet', index=False)
        pd.DataFrame([
            dict(id=90, uniquecontrast='uc4', srbnumber='SRB-0000004-001', plate='Pw04', nr_down=7, activity='Low (2-10)'),
            dict(id=91, uniquecontrast='uc1', srbnumber='SRB-0000001-001', plate='Pw01', nr_down=99, activity='High (>25)'),
        ]).to_parquet(root / 'fbx_report.parquet', index=False)
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def _load(self, tables=None, **kw):
        tables = tables or _rds_tables()
        with unittest.mock.patch.object(fn, 'rds_table', lambda table, **_: tables[table].copy()):
            return fn.load_fbx_rds('fake-host', px_dates=str(self.root / 'PX_dates.csv'),
                                   archive_dir=str(self.root), verbose=False, **kw)

    def test_one_entry_per_date_and_schemas(self):
        """Each experiment date becomes one tranche, in the df_raw / MS schemas the folders give."""
        out = self._load()
        # uc1+uc2 are 2026-06-16, uc3+uc4 are 2026-06-30; uc8 has no date, uc9 is not FBX
        self.assertEqual(sorted(out), ['20260616', '20260630'])
        dfx, msx = out['20260616']
        # the loader returns exactly the target schemas, so a plain concat lines up
        self.assertEqual(list(dfx.columns), fn.FBX_DFRAW_COLS)
        self.assertEqual(list(msx.columns), fn.FBX_MS_COLS)
        # origin + date are stamped from the PX_DATES date, as a folder name would stamp them
        self.assertTrue((msx['origin'] == 'MS20260616').all())
        self.assertEqual(pd.Timestamp(msx['date'].iloc[0]), pd.Timestamp('2026-06-16'))

    def test_newest_insert_and_glues_win(self):
        """A contrast uploaded two times keeps the highest id; a glues copy beats the main copy."""
        dfx, msx = self._load()['20260616']
        # uc1 keeps the id-5 insert, not the id-1 one
        self.assertAlmostEqual(dfx.loc[dfx['uniquecontrast'] == 'uc1', 'logfc'].item(), -2.0)
        # uc2 comes from px_fbx_glues (-3.0), not from px_fbx_measure (-9.9)
        self.assertAlmostEqual(dfx.loc[dfx['uniquecontrast'] == 'uc2', 'logfc'].item(), -3.0)
        # the glues REPORT supplies its nr_down too
        self.assertEqual(msx.loc[msx['compound'] == 'SRB-0000002', 'ndown'].item(), 9)

    def test_archive_fills_only_what_the_database_lacks(self):
        """uc4 comes from the archive; the archive's stale uc1 never overrides the database."""
        dfx16, _ = self._load()['20260616']
        dfx30, _ = self._load()['20260630']
        # uc4 is present although no table serves it
        self.assertIn('uc4', set(dfx30['uniquecontrast']))
        # uc1 keeps the database row (significant), not the archive's non-significant one
        self.assertEqual(dfx16.loc[dfx16['uniquecontrast'] == 'uc1', 'significant'].item(), 1)

    def test_plate_and_compound_filters_apply(self):
        """The MS_ML rules still run on the database rows: plate substrings and control ids."""
        out = self._load(control_compounds=['SRB-0000003'], drop_plate_substr=('Pw01',))
        dfx16, _ = out['20260616']
        dfx30, _ = out['20260630']
        # Pw01 matched the plate-drop rule, so uc1 is gone
        self.assertNotIn('uc1', set(dfx16['uniquecontrast']))
        # SRB-0000003 is a control, so uc3 is gone and only the archived uc4 is left
        self.assertEqual(set(dfx30['compound']), {'SRB-0000004'})

    def test_cdd_dates_fill_undated(self):
        """With cdd_dates, an experiment that PX_DATES does not date takes the CDD batch date of its
        (batch, plate) pair and lands in that day's tranche. A glues contrast matches by the plate in
        its name, because the real glues tables ship no plate. A dated experiment keeps its PX_DATES day."""
        tables, uc7 = _rds_tables(), 'SRB7_vs_DMSO_complement_Pw77'
        tables['px_fbx_glues'] = pd.concat([tables['px_fbx_glues'], pd.DataFrame([dict(
            id=8, pg='P7', genes='GGG', uniquecontrast=uc7, logfc=-1.2, pvalue=1e-5, adjpval=0.01, significant=1)])],
            ignore_index=True).drop(columns='plate')
        tables['px_fbx_glues_report'] = pd.concat([tables['px_fbx_glues_report'], pd.DataFrame([dict(
            id=8, uniquecontrast=uc7, srbnumber='SRB-0000007-001', nr_down=3, activity='Low (2-10)')])],
            ignore_index=True).drop(columns='plate')
        cdd = pd.DataFrame([('SRB-0000008-001', 'Pw08', '2026-08-18'), ('SRB-0000007-001', 'Pw77', '2026-08-18'),
                            ('SRB-0000001-001', 'Pw01', '2026-05-01')], columns=['molecule_batch_identifier', 'plate', 'date'])
        cdd['date'] = pd.to_datetime(cdd['date'])
        with unittest.mock.patch.object(fn, 'rds_table', lambda table, **_: tables[table].copy()):
            out = fn.load_fbx_rds('fake-host', px_dates=str(self.root / 'PX_dates.csv'), archive_dir=str(self.root),
                                  cdd_dates=cdd, verbose=False)
        # uc8 (no PX_DATES date) and the glues contrast form the new 2026-08-18 tranche
        self.assertEqual(sorted(out), ['20260616', '20260630', '20260818'])
        dfx, msx = out['20260818']
        self.assertEqual(set(dfx['uniquecontrast']), {'uc8', uc7})
        self.assertTrue((msx['origin'] == 'MS20260818').all())
        # uc1 keeps its PX_DATES day, although CDD lists another day for its pair
        self.assertIn('uc1', set(out['20260616'][0]['uniquecontrast']))

    def test_glues_report_of_2026_12(self):
        """
        Input: the fake database with px_fbx_glues_report in its columns of 2026-12-01: the batch id in
        `molecule_batch_id` (no `srbnumber`), the genes in `target_` (`target` empty). PX_DATES dates the glues
        contrast uc2 alone on 2026-06-20. CDD dates a second glues contrast, which PX_DATES does not date.
        Expected: the same tranches as the same database in the old columns.
        Rationale: without `srbnumber`, a glues contrast lost its compound and its CDD date, and a date with glues
        contrasts only raised KeyError: 0 in format_fbx_frames (MS_ActivityClass, 2026-12-02).
        """
        dates = pd.read_csv(self.root / 'PX_dates.csv')
        dates.loc[dates['uniquecontrast'] == 'uc2', 'date'] = '2026-06-20'
        dates.to_csv(self.root / 'PX_dates.csv', index=False)
        old, uc7 = _rds_tables(), 'SRB7_vs_DMSO_complement_Pw77'
        old['px_fbx_glues'] = pd.concat([old['px_fbx_glues'], pd.DataFrame([dict(
            id=8, pg='P7', genes='GGG', uniquecontrast=uc7, logfc=-1.2, pvalue=1e-5, adjpval=0.01, significant=1)])],
            ignore_index=True).drop(columns='plate')
        g = old['px_fbx_glues_report']
        old['px_fbx_glues_report'] = pd.concat([g, g.assign(id=8, uniquecontrast=uc7, nr_down=3)], ignore_index=True).drop(columns='plate')
        new = dict(old, px_fbx_glues_report=old['px_fbx_glues_report'].rename(columns={'srbnumber': 'molecule_batch_id'})
                   .assign(target=None, target_='BBB'))
        cdd = pd.DataFrame({'molecule_batch_identifier': g['srbnumber'], 'plate': 'Pw77', 'date': pd.Timestamp('2026-08-18')})
        ref, got = (self._load(tables=t, cdd_dates=cdd) for t in (old, new))
        # uc2 forms its own tranche, and uc7 takes its CDD date
        self.assertEqual(sorted(got), ['20260616', '20260620', '20260630', '20260818'])
        self.assertEqual(set(got['20260620'][0]['uniquecontrast']), {'uc2'})
        self.assertEqual(set(got['20260818'][0]['uniquecontrast']), {uc7})
        # every tranche is the same as with the old columns
        for k in ref:
            pd.testing.assert_frame_equal(got[k][0], ref[k][0])
            pd.testing.assert_frame_equal(got[k][1], ref[k][1])


class TestFbxDates(unittest.TestCase):
    """fn.fbx_dates — the PX_DATES day of an FBX experiment, else the CDD batch date of its (batch, plate) pair."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.px = Path(self.tmp.name) / 'PX_dates.csv'
        pd.DataFrame([dict(uniquecontrast='uc1', date='2026-06-16', source='FBX'),
                      dict(uniquecontrast='uc2', date=None, source='FBX'),
                      dict(uniquecontrast='uc9', date='2026-04-29', source='df_raw')]).to_csv(self.px, index=False)
        self.cdd = pd.DataFrame([('SRB-0000001-001', 'Pw01', '2026-05-01'), ('SRB-0000002-001', 'Pw02', '2026-08-18'),
                                 ('SRB-0000003-001', 'Pw03', '2026-08-17'), ('SRB-0000003-001', 'Pw03', '2026-08-18')],
                                columns=['molecule_batch_identifier', 'plate', 'date'])
        self.cdd['date'] = pd.to_datetime(self.cdd['date'])

    def tearDown(self):
        self.tmp.cleanup()

    def test_px_dates_first_then_cdd(self):
        """A PX_DATES day wins. An experiment with no PX_DATES day takes the latest CDD day of its pair,
        also through the Pw plate in its name. An experiment with no pair gets no day."""
        report = pd.DataFrame([('uc1', 'SRB-0000001-001', 'Pw01'), ('uc2', 'SRB-0000002-001', 'Pw02'),
                               ('uc3', 'SRB-0000003-001', 'DGN_A1_Pw03'), ('uc3', 'SRB-0000003-001', 'DGN_A1_Pw03'),
                               ('uc4', 'SRB-0000004-001', 'Pw04')], columns=['uniquecontrast', 'srbnumber', 'plate'])
        out = fn.fbx_dates(str(self.px), report, self.cdd, verbose=False)
        # uc1 from PX_DATES; uc2 (empty PX_DATES day) and uc3 (Pw03 in the name, latest of two days) from CDD; no uc4
        self.assertEqual(out, {'uc1': '2026-06-16', 'uc2': '2026-08-18', 'uc3': '2026-08-18'})

    def test_px_dates_only(self):
        """Without cdd, only the FBX rows of PX_DATES that have a day count."""
        # uc2 has no day and uc9 is not FBX
        self.assertEqual(fn.fbx_dates(str(self.px), verbose=False), {'uc1': '2026-06-16'})

    def test_nothing_to_date(self):
        """When PX_DATES dates every experiment, the CDD step adds nothing and does not fail."""
        report = pd.DataFrame([('uc1', 'SRB-0000001-001', 'Pw01')], columns=['uniquecontrast', 'srbnumber', 'plate'])
        # the empty lookup still gives the PX_DATES dict
        self.assertEqual(fn.fbx_dates(str(self.px), report, self.cdd, verbose=False), {'uc1': '2026-06-16'})


class TestEnsureFbxPlate(unittest.TestCase):

    def test_plate_rebuilt_from_the_contrast_suffix(self):
        """A validation export ships no `plate`; the uniquecontrast suffix carries it."""
        d = pd.DataFrame({'uniquecontrast': ['SRB1_vs_DMSO_complement_Pw144VM', 'x_complement_Pw02']})
        # the text after the last '_complement_' becomes the plate
        self.assertEqual(list(fn.ensure_fbx_plate(d)['plate']), ['Pw144VM', 'Pw02'])

    def test_existing_plate_is_left_alone(self):
        """A frame that already has `plate` is returned unchanged."""
        d = pd.DataFrame({'uniquecontrast': ['a_complement_Pw99'], 'plate': ['Pw01']})
        # the file's own value wins over the name
        self.assertEqual(fn.ensure_fbx_plate(d)['plate'].item(), 'Pw01')


class TestPxSources(unittest.TestCase):
    """join_sources / cdd_pair_value / tag_fbx_sources / cdd_px_sources — the proteomics source of
    each experiment, from CDD 'MSData - Proteomics activities: Source' (synthetic ids only)."""

    def setUp(self):
        # CDD rows: B3 has a BMS and a SERAC row on the same plate name, as Plate1-14 in the real data
        self.src = pd.DataFrame([
            ('SRB-0000001-001', 'Pw01', 'SERAC'), ('SRB-0000002-001', 'EM_S00001_Q1_H', 'EVOTEC'),
            ('SRB-0000003-001', 'Plate1', 'BMS'), ('SRB-0000003-001', 'Plate1', 'SERAC'),
            ('SRB-0000004-001', 'Pw07', 'SERAC'), ('SRB-0000006-001', 'Pw50', 'BMS'),
            ('SRB-0000007-001', 'Pw60', 'BMS'), ('SRB-0000007-001', 'Pw61', 'SERAC')],
            columns=['molecule_batch_identifier', 'plate', 'source'])

    def test_join_sources(self):
        """Sorted unique non-null sources joined by '+'; a group with none gives NaN."""
        # duplicates and NaN go, the order is alphabetical
        self.assertEqual(fn.join_sources(pd.Series(['SERAC', 'BMS', 'SERAC', np.nan])), 'BMS+SERAC')
        # no source at all
        self.assertTrue(pd.isna(fn.join_sources(pd.Series([np.nan, None]))))

    def test_cdd_pair_value_pair_then_pw(self):
        """Exact (batch, plate) first, then the Pw plate inside the name; no batch-only fallback,
        so a batch that EVOTEC screened gets NaN on a plate that CDD does not list."""
        exp = pd.DataFrame([
            ('SRB-0000001-001', 'Pw01'), ('SRB-0000002-001', 'EM_S00001_Q1_H'), ('SRB-0000003-001', 'Plate1'),
            ('SRB-0000004-001', 'DGN_A1_Pw07'), ('SRB-0000004-001', 'Pw07WT'), ('SRB-0000005-001', 'Pw01'),
            ('SRB-0000002-001', 'Pw99')], columns=['MoleculeBatchID', 'MSPlate'], index=list('abcdefg'))
        tag = fn.cdd_pair_value(exp, self.src, 'source', fn.join_sources)
        # pair matches, the joined pair, the two Pw fallbacks
        self.assertEqual(tag[list('abcde')].tolist(), ['SERAC', 'EVOTEC', 'BMS+SERAC', 'SERAC', 'SERAC'])
        # unknown batch, and a known batch on an unlisted plate: NaN, on the index of exp
        self.assertTrue(tag[['f', 'g']].isna().all())
        self.assertEqual(list(tag.index), list('abcdefg'))

    def test_tag_fbx_sources_excludes_whole_tags(self):
        """EXCLUDE_SOURCES drops experiments whose tag is an excluded source; a joined tag stays.
        An MS row goes only when every experiment of its compound goes; its source joins the
        experiments that stay, NaN for a compound with no experiment."""
        exp = [('uc1', 'C1', 'SRB-0000001-001', 'Pw01'), ('uc3', 'C3', 'SRB-0000003-001', 'Plate1'),
               ('uc4', 'C4', 'SRB-0000006-001', 'Pw50'), ('uc5', 'C5', 'SRB-0000007-001', 'Pw60'),
               ('uc6', 'C5', 'SRB-0000007-001', 'Pw61')]
        df_raw = pd.DataFrame([e + (g,) for e in exp for g in ('G1', 'G2')],
                              columns=['uniquecontrast', 'compound', 'MoleculeBatchID', 'MSPlate', 'genes'])
        MS = pd.DataFrame({'compound': ['C1', 'C3', 'C4', 'C5', 'C9'], 'ndown': [1, 2, 3, 4, 5]})
        out_raw, out_ms = fn.tag_fbx_sources(df_raw, MS, self.src, exclude=['BMS'])
        # the two BMS experiments go, every gene row of the others stays
        self.assertEqual(sorted(out_raw['uniquecontrast'].unique()), ['uc1', 'uc3', 'uc6'])
        self.assertEqual(len(out_raw), 6)
        # C4 had only a BMS experiment; C5 keeps its SERAC one; C9 has none and stays
        self.assertEqual(out_ms.set_index('compound')['source'].fillna('NA').to_dict(),
                         {'C1': 'SERAC', 'C3': 'BMS+SERAC', 'C5': 'SERAC', 'C9': 'NA'})
        # no exclusion: every row stays, and C5 joins both sources
        all_raw, all_ms = fn.tag_fbx_sources(df_raw, MS, self.src)
        self.assertEqual((len(all_raw), len(all_ms)), (len(df_raw), len(MS)))
        self.assertEqual(all_ms.set_index('compound').loc['C5', 'source'], 'BMS+SERAC')

    def test_tag_fbx_sources_empty_tranche(self):
        """A skipped tranche (empty frames) passes through with a source column."""
        out_raw, out_ms = fn.tag_fbx_sources(pd.DataFrame(columns=fn.FBX_DFRAW_COLS),
                                             pd.DataFrame(columns=fn.FBX_MS_COLS), self.src, exclude=['BMS'])
        # both stay empty and gain the column
        self.assertEqual((len(out_raw), len(out_ms)), (0, 0))
        self.assertIn('source', out_raw.columns)
        self.assertIn('source', out_ms.columns)

    @unittest.skipUnless(Path('/home/gtamo/CDD_Vault_API/python/get_library.py').exists(), 'needs ~/CDD_Vault_API')
    def test_cdd_vault_df_one_walk(self):
        """One row per (molecule, batch), one row for a molecule with no batch; fields resolve as in get_df
        (the real ColumnResolver); 'collection' joins the collection names, empty for none. Only the
        session and the paging are faked, so nothing goes over the network."""
        sys.path.append('/home/gtamo/CDD_Vault_API/python')   # appended: its module names never shadow ours
        import get_library
        mols = [{'name': 'SRB-0000001', 'collections': [{'id': 1, 'name': 'AJ'}, {'id': 2, 'name': 'AK'}],
                 'molecule_fields': {'Subseries': 'AJ'},
                 'batches': [{'molecule_batch_identifier': 'SRB-0000001-001', 'batch_fields': {'Lib Flavor': 'Main'}},
                             {'molecule_batch_identifier': 'SRB-0000001-002', 'batch_fields': {}}]},
                {'name': 'SRB-0000002', 'collections': None, 'molecule_fields': {'Subseries': 'AC'}, 'batches': []}]
        fake_lib = SimpleNamespace(API_BASE='https://x', ColumnResolver=get_library.ColumnResolver,
                                   load_token=lambda path: 'fake-token', make_session=lambda token: 'session')
        fake_pd = SimpleNamespace(_paginate=lambda s, url, page_size=1000: iter(mols))
        with unittest.mock.patch.dict(sys.modules, {'get_library': fake_lib, 'get_protocol_data': fake_pd}):
            out = fn.cdd_vault_df(['name', 'molecule_batch_identifier', 'collection', 'Subseries', 'Lib Flavor'])
        # two batch rows for the first molecule, one row for the molecule with no batch
        self.assertEqual(out['name'].tolist(), ['SRB-0000001', 'SRB-0000001', 'SRB-0000002'])
        # collections joined; empty for none; molecule and batch fields resolved, empty when missing
        self.assertEqual(out['collection'].tolist(), ['AJ;AK', 'AJ;AK', ''])
        self.assertEqual(out['Subseries'].tolist(), ['AJ', 'AJ', 'AC'])
        self.assertEqual(out['Lib Flavor'].tolist(), ['Main', '', ''])

    def test_cdd_px_sources_reads_readouts(self):
        """The protocol rows become (batch, plate, source, date, ligase, ndown, activity) by readout name,
        source and ligase upper-cased, date read from dd.mm.yyyy, Nr. Down as a number; the CDD helpers
        are faked, so nothing goes over the network."""
        rows = [{'readouts': {'11': {'value': 'SRB-0000001-001'}, '12': {'value': 'Pw01'}, '13': {'value': ' Evotec '},
                              '14': {'value': '18.08.2026'}, '15': {'value': 'Fbxo31'}, '16': {'value': 7},
                              '17': {'value': 'Low (2-10)'}}},
                {'readouts': {'11': {'value': 'SRB-0000002-001'}, '12': {'value': 'Plate1'}}}]
        fake_lib = SimpleNamespace(load_token=lambda path: 'fake-token', make_session=lambda token: 'session')
        fake_pd = SimpleNamespace(readout_names=lambda s, v, p: {11: 'Molecule-Batch ID', 12: 'MSPlate', 13: 'Source', 14: 'Date',
                                                                 15: 'Ligase', 16: 'Nr. Down', 17: 'Cmpd Activity'},
                                  protocol_rows=lambda s, v, p: rows)
        with unittest.mock.patch.dict(sys.modules, {'get_library': fake_lib, 'get_protocol_data': fake_pd}):
            out = fn.cdd_px_sources(121861)
        # one row per protocol row, in the documented columns
        self.assertEqual(out.columns.tolist(), ['molecule_batch_identifier', 'plate', 'source', 'date', 'ligase', 'ndown', 'activity'])
        self.assertEqual(out['plate'].tolist(), ['Pw01', 'Plate1'])
        # stripped and upper-cased; a missing readout gives NA
        self.assertEqual(out.loc[0, 'source'], 'EVOTEC')
        self.assertTrue(pd.isna(out.loc[1, 'source']))
        # the CDD date as a timestamp; a missing day gives NaT
        self.assertEqual(out.loc[0, 'date'], pd.Timestamp('2026-08-18'))
        self.assertTrue(pd.isna(out.loc[1, 'date']))
        # the ligase upper-cased, Nr. Down a number, Cmpd Activity as given; missing ones are NA
        self.assertEqual((out.loc[0, 'ligase'], out.loc[0, 'ndown'], out.loc[0, 'activity']), ('FBXO31', 7, 'Low (2-10)'))
        self.assertTrue(pd.api.types.is_numeric_dtype(out['ndown']))
        self.assertTrue(out.loc[1, ['ligase', 'ndown', 'activity']].isna().all())


class TestCddMsRows(unittest.TestCase):
    """cdd_ms_rows — one MS row per compound from the CDD proteomics rows (MS_FROM_CDD and the library
    Nr. Down / Cmpd Activity). Synthetic ids only."""

    def setUp(self):
        T = pd.Timestamp
        self.cdd = pd.DataFrame([
            # C1: the latest batch (-002) and its latest date win, then the most proteins down; date = earliest of all rows
            ('SRB-0000001-001', 'Pw01', 'SERAC', T('2026-05-19'), 'FBXO31', 30, 'High (>25)'),
            ('SRB-0000001-002', 'Pw02', 'SERAC', T('2026-07-24'), 'FBXO31', 1, 'Single (1)'),
            ('SRB-0000001-002', 'Pw03', 'SERAC', T('2026-07-24'), 'FBXO31', 5, 'Low (2-10)'),
            ('SRB-0000001-002', 'Pw04', 'SERAC', T('2026-06-01'), 'FBXO31', 9, 'Low (2-10)'),
            # C2: the BMS row is newer and louder, but an excluded source
            ('SRB-0000002-001', 'Pw10', 'SERAC', T('2026-07-24'), 'FBXO31', 2, 'Low (2-10)'),
            ('SRB-0000002-001', 'Pw11', 'BMS', T('2026-08-18'), 'FBXO31', 40, 'High (>25)'),
            # C3: UBR only; C4: a noisy plate only; C5: a KO plate only (lower case)
            ('SRB-0000003-001', 'Pw20', 'SERAC', T('2026-07-24'), 'UBR', 4, 'Low (2-10)'),
            ('SRB-0000004-001', 'Plate12', 'SERAC', T('2025-03-04'), 'FBXO31', 3, 'Low (2-10)'),
            ('SRB-0000005-001', 'pw30ko', 'SERAC', T('2026-07-24'), 'FBXO31', 6, 'Low (2-10)'),
            # C6: a row with no date never wins, even with more proteins down; C7: two sources joined
            ('SRB-0000006-001', 'Pw40', 'SERAC', pd.NaT, 'FBXO31', 50, 'High (>25)'),
            ('SRB-0000006-001', 'Pw41', 'SERAC', T('2026-05-19'), 'FBXO31', 0, 'Silent'),
            ('SRB-0000007-001', 'EM_S00016_Q1_H', 'EVOTEC', T('2026-08-18'), 'FBXO31', 1, 'Single (1)'),
            ('SRB-0000007-001', 'Pw50', 'SERAC', T('2026-07-24'), 'FBXO31', 0, 'Silent'),
            # not a compound id
            ('XYZ', 'Pw60', 'SERAC', T('2026-07-24'), 'FBXO31', 2, 'Low (2-10)')],
            columns=['molecule_batch_identifier', 'plate', 'source', 'date', 'ligase', 'ndown', 'activity'])

    def test_filters_then_one_row_per_compound(self):
        """Excluded sources, other ligases, noisy plates and KO plates go first; each compound then keeps its
        latest batch, its latest date, its loudest row; date = its earliest date; origin 'CDD'."""
        out = fn.cdd_ms_rows(self.cdd, exclude=['BMS'], ligases=['FBXO31'], drop_plates=['Plate12'],
                             drop_plate_substr=('MLN', 'KO', 'Eval')).set_index('compound')
        # the MS schema, one row per compound that keeps a row
        self.assertEqual(out.reset_index().columns.tolist(), fn.FBX_MS_COLS + ['source'])
        self.assertEqual(sorted(out.index), ['SRB-0000001', 'SRB-0000002', 'SRB-0000006', 'SRB-0000007'])
        self.assertTrue(out['origin'].eq('CDD').all())
        # C1: batch -002 on 2026-07-24, the loudest of the two (5), stamped with the earliest date of all its rows
        self.assertEqual((out.loc['SRB-0000001', 'ndown'], out.loc['SRB-0000001', 'activity']), (5, 'Low (2-10)'))
        self.assertEqual(out.loc['SRB-0000001', 'date'], pd.Timestamp('2026-05-19'))
        # C2: the SERAC row, not the excluded BMS one; C6: the dated row; C7: the later EVOTEC row, both sources
        self.assertEqual((out.loc['SRB-0000002', 'ndown'], out.loc['SRB-0000002', 'source']), (2, 'SERAC'))
        self.assertEqual((out.loc['SRB-0000006', 'ndown'], out.loc['SRB-0000006', 'date']), (0, pd.Timestamp('2026-05-19')))
        self.assertEqual((out.loc['SRB-0000007', 'ndown'], out.loc['SRB-0000007', 'source']), (1, 'EVOTEC+SERAC'))

    def test_no_filters(self):
        """With no filter, every compound id stays, and an excluded-elsewhere BMS row can win."""
        out = fn.cdd_ms_rows(self.cdd).set_index('compound')
        # seven compounds; the bad id goes
        self.assertEqual(len(out), 7)
        # C2 now takes the newer, louder BMS row
        self.assertEqual((out.loc['SRB-0000002', 'ndown'], out.loc['SRB-0000002', 'source']), (40, 'BMS+SERAC'))

    def test_empty(self):
        """No row left gives an empty frame in the MS schema."""
        out = fn.cdd_ms_rows(self.cdd, ligases=['NONE'])
        # empty, with the columns
        self.assertEqual((len(out), out.columns.tolist()), (0, fn.FBX_MS_COLS + ['source']))


class TestReadValidatedCmp(unittest.TestCase):

    def test_strips_upper_cases_and_adds_the_molecule_id(self):
        """A glue list with stray spaces, a lower-case gene, a -002 batch, a bare molecule id and one
        batch on two genes: every cell is stripped, the genes are upper-cased, one row stays per file
        row, and compound is the molecule id, so the curve, the t-SNE and the table join on it."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'glue.csv'
            p.write_text('genes,Batch Molecule-Batch ID\n'
                         'TP53,SRB-0000001-001\n'
                         ' brd4 ,SRB-0000002-002 \n'
                         'MYC,SRB-0000003\n'
                         'KRAS,SRB-0000002-002\n')
            v = fn.read_validated_cmp(str(p))
        # the file columns are kept and compound is added, one row per file row
        self.assertEqual(v.columns.tolist(), ['genes', 'Batch Molecule-Batch ID', 'compound'])
        # cells are stripped and genes upper-cased
        self.assertEqual(v['genes'].tolist(), ['TP53', 'BRD4', 'MYC', 'KRAS'])
        # the batch id keeps its batch, without the stray space
        self.assertEqual(v['Batch Molecule-Batch ID'].iloc[1], 'SRB-0000002-002')
        # batch id -> molecule id; a molecule id stays as it is
        self.assertEqual(v['compound'].tolist(), ['SRB-0000001', 'SRB-0000002', 'SRB-0000003', 'SRB-0000002'])


class TestMsFromDfRaw(unittest.TestCase):
    """fn.ms_from_df_raw — the per-compound summary recomputed from df_raw."""

    def _frames(self, pvalue=1e-8):
        """df_raw with a loud and a quiet experiment for C1, a silent C2, and an MS row for a
        compound df_raw never saw (C3)."""
        rows = [dict(compound='SRB-0000001', uniquecontrast='uc_lo', MSPlate='Pw01', pg=f'P{i}',
                     logfc=-2.0, pvalue=pvalue, significant=1) for i in range(3)]
        rows += [dict(compound='SRB-0000001', uniquecontrast='uc_hi', MSPlate='Pw02', pg=f'P{i}',
                      logfc=-1.0, pvalue=1e-4, significant=1) for i in range(8)]
        rows += [dict(compound='SRB-0000002', uniquecontrast='uc_s', MSPlate='Pw03', pg='P1',
                      logfc=0.3, pvalue=0.4, significant=0)]
        MS = pd.DataFrame({'compound': ['SRB-0000001', 'SRB-0000002', 'SRB-0000003'],
                           'ndown': [3.0, 0.0, 40.0], 'origin': 'MS20260616',
                           'activity': ['Low (2-10)', 'Silent', 'High (>25)'],
                           'date': pd.Timestamp('2026-06-16')})
        return MS, pd.DataFrame(rows)

    def test_derives_and_keeps_the_delivered_pair(self):
        """ndown/activity come from df_raw; the delivered pair survives as *_src."""
        out = fn.ms_from_df_raw(*self._frames(), verbose=False)
        r1 = out[out['compound'] == 'SRB-0000001'].iloc[0]
        # the loudest experiment wins: 8 protein groups on uc_hi, not 3 on uc_lo
        self.assertEqual(r1['ndown'], 8)
        self.assertEqual(r1['uniquecontrast'], 'uc_hi')
        self.assertEqual(r1['MSPlate'], 'Pw02')
        # the bin follows the derived ndown, so Low (2-10) stays Low (2-10) at 8
        self.assertEqual(r1['activity'], 'Low (2-10)')
        # the delivered values are untouched
        self.assertEqual(r1['ndown_src'], 3.0)
        self.assertEqual(r1['activity_src'], 'Low (2-10)')
        # ms_score = max over the kept rows of -log10(p) * -logfc = 4 * 1.0
        self.assertAlmostEqual(r1['ms_score'], 4.0)

    def test_silent_and_uncovered_compounds(self):
        """A compound df_raw covers but never hits is Silent; one it never saw keeps its value."""
        out = fn.ms_from_df_raw(*self._frames(), verbose=False).set_index('compound')
        # covered, no significant-down row -> ndown 0, Silent, no representative experiment
        self.assertEqual(out.loc['SRB-0000002', 'ndown'], 0)
        self.assertEqual(out.loc['SRB-0000002', 'activity'], 'Silent')
        self.assertTrue(pd.isna(out.loc['SRB-0000002', 'uniquecontrast']))
        # absent from df_raw -> the delivered number is kept rather than read as 0
        self.assertEqual(out.loc['SRB-0000003', 'ndown'], 40.0)
        self.assertEqual(out.loc['SRB-0000003', 'activity'], 'High (>25)')

    def test_zero_pvalue_is_floored_not_infinite(self):
        """A p-value that underflowed to 0 is floored at the smallest positive p in df_raw."""
        MS, df_raw = self._frames(pvalue=0.0)
        out = fn.ms_from_df_raw(MS, df_raw, verbose=False)
        # every scored compound stays finite (SRB-0000003 has no df_raw row, so its score is NaN)
        self.assertTrue(np.isfinite(out['ms_score'].dropna()).all())
        # ... and uc_hi still wins on count, so the score is unchanged at 4.0
        self.assertAlmostEqual(out.loc[out['compound'] == 'SRB-0000001', 'ms_score'].item(), 4.0)


# ======================================================================
# Tier A — gene-set / enrichment
# ======================================================================

class TestTanimotoDistanceMatrix(unittest.TestCase):
    """Vectorised Tanimoto distance between binary rows."""

    BITS = np.array([[1, 1, 1, 0],       # a
                     [1, 1, 1, 0],       # b — identical to a
                     [0, 0, 0, 1],       # c — shares nothing with a
                     [1, 0, 0, 1],       # d — 1 shared of 4 united with a
                     [0, 0, 0, 0]])      # e — empty

    def test_known_distances(self):
        """Identical rows give 0, disjoint rows 1, and 1-of-4 shared gives 0.75."""
        d = fn.tanimoto_distance_matrix(self.BITS, dtype=np.float64)
        # the diagonal is zero and the matrix is symmetric
        self.assertTrue(np.allclose(np.diag(d), 0) and np.allclose(d, d.T))
        # two identical rows sit on top of each other
        self.assertAlmostEqual(d[0, 1], 0.0)
        # two rows sharing no bit are as far apart as the metric allows
        self.assertAlmostEqual(d[0, 2], 1.0)
        # a and d share 1 bit of the 4 their union holds
        self.assertAlmostEqual(d[0, 3], 1 - 1 / 4)

    def test_empty_row_sits_at_distance_one(self):
        """An all-zero row shares nothing, so it is 1 away from every row but itself."""
        d = fn.tanimoto_distance_matrix(self.BITS, dtype=np.float64)
        # distance 1 to all four other rows, 0 to itself
        self.assertTrue(np.allclose(d[4, :4], 1.0) and d[4, 4] == 0.0)

    def test_matches_the_rdkit_tools_pairwise_version(self):
        """Same numbers as Rdkit_tools.get_RDKiTTanimoto_distance_matrix, which loops per pair."""
        import Rdkit_tools as rdkit_tools
        bits = (np.random.default_rng(0).random((40, 60)) < 0.15).astype(int)
        frame = pd.DataFrame(bits)
        frame.insert(0, 'compound', [f'C_{i:03d}' for i in range(len(bits))])
        ref = rdkit_tools.get_RDKiTTanimoto_distance_matrix(frame, frame).to_numpy()
        # the two implementations agree to floating-point exactness
        self.assertTrue(np.allclose(ref, fn.tanimoto_distance_matrix(bits, dtype=np.float64)))

    def test_accepts_a_dataframe(self):
        """A DataFrame of bits works as well as an array, columns ignored."""
        d = fn.tanimoto_distance_matrix(pd.DataFrame(self.BITS, columns=list('wxyz')), dtype=np.float64)
        # same answer as the array form
        self.assertTrue(np.allclose(d, fn.tanimoto_distance_matrix(self.BITS, dtype=np.float64)))


class TestBinarySvdEmbedding(unittest.TestCase):
    """TF-IDF + SVD features for sparse 0/1 profiles, read with a cosine metric."""

    # proteins 0-2 are co-hit by many compounds; protein 5 is hit alone
    BITS = np.array([[1, 1, 0, 0, 0, 0],
                     [1, 1, 1, 0, 0, 0],
                     [0, 1, 1, 0, 0, 0],
                     [1, 0, 1, 0, 0, 0],
                     [1, 0, 0, 0, 0, 0],      # hits only protein 0
                     [0, 0, 1, 0, 0, 0],      # hits only protein 2
                     [0, 0, 0, 1, 1, 0],
                     [0, 0, 0, 1, 1, 0],
                     [0, 0, 0, 0, 1, 1]])

    def test_shape_and_unit_rows(self):
        """One row per compound, n_components columns, each row of unit length."""
        f = fn.binary_svd_embedding(self.BITS, n_components=3)
        # the requested width
        self.assertEqual(f.shape, (9, 3))
        # unit rows, so a dot product is the cosine similarity
        self.assertTrue(np.allclose(np.linalg.norm(f, axis=1), 1.0))

    def test_reproducible(self):
        """The same seed gives the same features."""
        # identical output on a second call
        self.assertTrue(np.allclose(fn.binary_svd_embedding(self.BITS, 3, random_state=0),
                                    fn.binary_svd_embedding(self.BITS, 3, random_state=0)))

    def test_co_hit_proteins_bring_compounds_together(self):
        """Two compounds hitting DIFFERENT but co-hit proteins end up closer than an unrelated pair."""
        f = fn.binary_svd_embedding(self.BITS, n_components=2)
        # rows 4 and 5 share no protein, so their Tanimoto distance is 1
        self.assertEqual(fn.tanimoto_distance_matrix(self.BITS)[4, 5], 1.0)
        # yet proteins 0 and 2 are co-hit, so in SVD space 4 and 5 sit closer than 4 and 6
        self.assertGreater(f[4] @ f[5], f[4] @ f[6])


class TestLabelPointsVertical(unittest.TestCase):
    """Names on vertical lines along a rising curve (the discovery-curve labels of Px_Universe 9092b849)."""

    def setUp(self):
        self.fig, self.ax = plt.subplots(figsize=(8, 5), dpi=100)
        self.cx = np.arange(1, 6001)
        self.cy = 6000 * (1 - np.exp(-self.cx / 6000))
        self.ax.scatter(self.cx, self.cy, s=4)
        self.note = self.ax.text(0.98, 0.04, 'note\nnote\nnote', transform=self.ax.transAxes, ha='right', va='bottom')

    def tearDown(self):
        plt.close(self.fig)

    def _place(self, x):
        y = self.cy[x - 1]
        texts, lines = fn.label_points_vertical(self.ax, x, y, [f'GENE{i:02d}' for i in range(len(x))],
                                                curve_x=self.cx, curve_y=self.cy, avoid=[self.note],
                                                text_kw=dict(fontsize=8, fontweight='bold'))
        r = self.fig.canvas.get_renderer()
        return x, y, texts, lines, [t.get_window_extent(r) for t in texts], self.ax.get_window_extent(r)

    def test_lines_are_vertical_and_reach_their_label(self):
        """10 spread points -> 10 lines, each at the x of its point, starting at the point, ending on its label."""
        x, y, texts, lines, boxes, _ = self._place(np.linspace(300, 5700, 10).astype(int))
        segs = lines.get_segments()
        # one line per point
        self.assertEqual(len(segs), 10)
        # each line is vertical, at the x of its point, from the point
        for s, px, py in zip(segs, x, y):
            self.assertAlmostEqual(s[0, 0], px, places=6)
            self.assertAlmostEqual(s[1, 0], px, places=6)
            self.assertAlmostEqual(s[0, 1], py, places=6)
        # each line ends on the edge of its own label (the label x-range holds the line)
        to_px = self.ax.transData
        for s, b in zip(segs, boxes):
            ex, ey = to_px.transform(s[1])
            self.assertTrue(b.x0 - 1 <= ex <= b.x1 + 1)
            self.assertTrue(min(abs(ey - b.y0), abs(ey - b.y1)) < 1)

    def test_spread_points_give_a_clean_layout(self):
        """10 spread points -> no two labels overlap, every label inside the axes and off the note."""
        _, _, _, _, boxes, A = self._place(np.linspace(300, 5700, 10).astype(int))
        nb = self.note.get_window_extent(self.fig.canvas.get_renderer())
        # no two labels overlap
        self.assertFalse(any(boxes[i].overlaps(boxes[j]) for i in range(10) for j in range(i + 1, 10)))
        # every label inside the axes and clear of the note
        self.assertTrue(all(A.x0 <= b.x0 and b.x1 <= A.x1 and A.y0 <= b.y0 and b.y1 <= A.y1 for b in boxes))
        self.assertFalse(any(b.overlaps(nb) for b in boxes))

    def test_edge_point_label_stays_inside(self):
        """A point at x=1 -> its label slides right to stay inside the axes; its line stays at x=1."""
        x, _, _, lines, boxes, A = self._place(np.array([1, 3000]))
        # the label is inside the axes
        self.assertGreaterEqual(boxes[0].x0, A.x0)
        # the line is still at the x of the point
        self.assertAlmostEqual(lines.get_segments()[0][0, 0], 1.0, places=6)

    def test_date_axis(self):
        """Dates as x on a date axis -> each line sits at the date of its point, from the point to its label."""
        dates = pd.date_range('2024-01-01', periods=6000, freq='3h')
        self.ax.clear()
        self.ax.scatter(dates, self.cy, s=4)
        pick = np.array([500, 2500, 4500])
        texts, lines = fn.label_points_vertical(self.ax, dates[pick], self.cy[pick], ['A', 'B', 'C'],
                                                curve_x=dates, curve_y=self.cy, text_kw=dict(fontsize=8))
        segs = lines.get_segments()
        # one vertical line per point, at the x the date axis gives that date, starting at the point
        for s, i in zip(segs, pick):
            self.assertAlmostEqual(s[0, 0], self.ax.convert_xunits(dates[i:i + 1].to_numpy())[0], places=6)
            self.assertAlmostEqual(s[1, 0], s[0, 0], places=9)
            self.assertAlmostEqual(s[0, 1], self.cy[i], places=6)

    def test_axis_limits_do_not_move(self):
        """Placing labels fixes the limits: they equal the limits before the call."""
        lim = (self.ax.get_xlim(), self.ax.get_ylim())
        self._place(np.array([500, 2500, 4500]))
        # the axes limits stay as they were
        self.assertEqual((self.ax.get_xlim(), self.ax.get_ylim()), lim)


class TestPlotSetIntersections(unittest.TestCase):
    """UpSet view of overlapping gene sets — the replacement for a Venn past 3 sets."""

    SETS = {'Lipo':  ['TP53', 'MYC', 'EGFR', 'CDK4', 'KRAS', 'AKT1'],
            'Music': ['TP53', 'MYC', 'BRAF', 'AKT1'],
            'Sonic': ['TP53', 'KRAS', 'BRAF', 'PTEN'],
            'Macro': ['CDK4', 'EGFR', 'VHL']}

    def test_patterns_partition_the_union(self):
        """4 sets over 9 distinct genes -> every gene lands in exactly one pattern."""
        fig, s = fn.plot_set_intersections(self.SETS)
        # no gene is counted twice and none is lost
        self.assertEqual(s['size'].sum(), 9)
        # the pattern label names exactly the sets holding its members, in set order
        self.assertEqual(s.loc[s['pattern'] == 'Lipo & Music & Sonic', 'members'].item(), 'TP53')
        # members of a pattern come out sorted
        self.assertEqual(s.loc[s['pattern'] == 'Lipo & Music', 'members'].item(), 'AKT1;MYC')
        plt.close(fig)

    def test_unique_and_shared_degrees(self):
        """A gene in one set only gives a degree-1 pattern; a shared one a higher degree."""
        fig, s = fn.plot_set_intersections(self.SETS)
        deg = dict(zip(s['pattern'], s['degree']))
        # VHL sits in Macro alone, TP53 in three sets
        self.assertEqual(deg['Macro'], 1)
        self.assertEqual(deg['Lipo & Music & Sonic'], 3)
        plt.close(fig)

    def test_sort_and_cuts(self):
        """sort / min_size / max_patterns choose which patterns reach the figure."""
        fig, by_size = fn.plot_set_intersections(self.SETS, sort='size')
        # the size sort runs from the biggest pattern down
        self.assertEqual(list(by_size['size']), sorted(by_size['size'], reverse=True))
        fig2, by_deg = fn.plot_set_intersections(self.SETS, sort='degree')
        # the degree sort puts the unique-to-one patterns first
        self.assertTrue(by_deg['degree'].is_monotonic_increasing)
        fig3, big = fn.plot_set_intersections(self.SETS, min_size=2)
        # a floor of 2 keeps only the patterns two genes or more share
        self.assertTrue((big['size'] >= 2).all() and len(big) == 2)
        fig4, cut = fn.plot_set_intersections(self.SETS, max_patterns=2)
        # the cut applies after the sort
        self.assertEqual(len(cut), 2)
        [plt.close(f) for f in (fig, fig2, fig3, fig4)]

    def test_names_panel_replaces_the_bars(self):
        """`names` prints the members themselves, with the pattern size above each column."""
        fig, s = fn.plot_set_intersections(self.SETS, names=2)
        # no bar survives, and every drawn name plus one size label per pattern is text
        self.assertFalse(fig.axes[0].patches)
        self.assertEqual(len(fig.axes[0].texts),
                         sum(min(2, n) for n in s['size']) + len(s))
        # the size label still carries the full count, not the 2 names shown
        self.assertIn('2', [t.get_text() for t in fig.axes[0].texts])
        plt.close(fig)

    def test_rank_orders_names_and_members(self):
        """`rank` drives both the printed order and the `members` column; `highlight` recolours."""
        rank = ['VHL', 'TP53', 'MYC', 'AKT1']          # the rest fall back to alphabetical
        fig, s = fn.plot_set_intersections(self.SETS, names=5, rank=rank, highlight=['VHL'],
                                           highlight_color='#E65D32')
        # MYC precedes AKT1 although 'AKT1' sorts first alphabetically
        self.assertEqual(s.loc[s['pattern'] == 'Lipo & Music', 'members'].item(), 'MYC;AKT1')
        # a member outside `rank` lands after the ranked ones
        self.assertEqual(s.loc[s['pattern'] == 'Lipo & Macro', 'members'].item(), 'CDK4;EGFR')
        # only the highlighted member wears the accent colour
        self.assertEqual([t.get_text() for t in fig.axes[0].texts if t.get_color() == '#E65D32'],
                         ['VHL'])
        plt.close(fig)

    def test_figure_panels(self):
        """The figure carries the three panels, one bar per pattern and `order`'s rows."""
        fig, s = fn.plot_set_intersections(self.SETS, order=['Sonic', 'Music', 'Lipo', 'Macro'])
        # bar panel, dot matrix, set-total panel and the blank corner
        self.assertEqual(len(fig.axes), 4)
        # one intersection bar per drawn pattern
        self.assertEqual(len(fig.axes[0].patches), len(s))
        # the set rows follow `order`, top to bottom
        self.assertEqual([t.get_text() for t in fig.axes[1].get_yticklabels()],
                         ['Sonic', 'Music', 'Lipo', 'Macro'])
        plt.close(fig)


class TestEnrichment(unittest.TestCase):

    def test_gene_category_long_shape(self):
        """{gene: category} -> long frame with gene/collection/term_id/term_name,
        term_id == term_name == the category."""
        out = fn.gene_category_long({'A': 'CatX', 'B': 'CatY'})
        # exact column contract for gsea_preranked / ora_enrichment
        self.assertEqual(list(out.columns), ['gene', 'collection', 'term_id', 'term_name'])
        # collection label applied; term_id mirrors the category
        self.assertTrue((out['collection'] == 'Function').all())
        self.assertEqual(out.loc[out['gene'] == 'A', 'term_name'].item(), 'CatX')

    def test_load_gmt_parses_and_uppercases(self):
        """Parse tests/data/sample.gmt -> long table; genes upper-cased, 2 sets."""
        g = fn.load_gmt({'Hallmark': str(DATA / 'sample.gmt')})
        # one collection, two gene sets
        self.assertEqual(g['collection'].unique().tolist(), ['Hallmark'])
        self.assertEqual(g['term_name'].nunique(), 2)
        # gene symbols upper-cased and a known member present
        self.assertIn('TP53', set(g['gene']))

    def test_load_gmt_missing_raises(self):
        """A glob matching no file raises FileNotFoundError (not silent empty)."""
        # missing pattern must raise, not return an empty frame
        with self.assertRaises(FileNotFoundError):
            fn.load_gmt({'X': str(DATA / 'does_not_exist_*.gmt')})

    def test_categorize_genes_keyword_and_default(self):
        """A gene whose term name hits a category keyword maps to that category;
        a gene with no categorisable term -> 'Other'; an out-of-table gene
        requested via genes= is guaranteed an 'Other' key."""
        g2t = _gene2term([('GX', 't1', 'DNA replication fork'),
                          ('GY', 't2', 'totally unrelated process')])
        out = fn.categorize_genes(g2t, genes={'GX', 'GY', 'GZ'})
        # keyword 'dna replication' -> the DNA replication category
        self.assertEqual(out['GX'], 'DNA replication')
        # no categorisable term -> default
        self.assertEqual(out['GY'], 'Other')
        # gene absent from the table still gets a key (default)
        self.assertEqual(out['GZ'], 'Other')

    def test_ora_enrichment_detects_overrepresented_term(self):
        """A term whose members are concentrated in the query set scores a low
        p; a term with < min_overlap hits is dropped."""
        g2t = _gene2term([('A', 'T1', 'T1'), ('B', 'T1', 'T1'), ('C', 'T1', 'T1'),
                          ('D', 'T1', 'T1'), ('E', 'T1', 'T1'),
                          ('F', 'T2', 'T2'), ('G', 'T2', 'T2'), ('H', 'T2', 'T2')])
        bg = list('ABCDEFGHIJ')
        out = fn.ora_enrichment({'A', 'B', 'C'}, bg, g2t, collections=('C',),
                                min_overlap=2, max_term_size=500)
        # T1 (3/5 hits) is reported; T2 (0 hits) is dropped by min_overlap
        self.assertIn('T1', set(out['term_id']))
        self.assertNotIn('T2', set(out['term_id']))
        # contract columns + correct overlap count k
        self.assertEqual(out.loc[out['term_id'] == 'T1', 'k'].item(), 3)
        for col in ['collection', 'term_id', 'k', 'K', 'n', 'N', 'p', 'fdr', 'overlap_genes']:
            self.assertIn(col, out.columns)

    def test_gsea_preranked_direction_and_sign(self):
        """A gene set concentrated at the TOP of the ranking enriches 'up'
        (NES>0); one at the bottom enriches 'down' (NES<0). Seeded null ->
        deterministic sign."""
        ranks = pd.Series({f'g{i}': float(12 - i) for i in range(12)})   # g0=12 (top) .. g11=1
        g2t = _gene2term([('g0', 'UP', 'UP'), ('g1', 'UP', 'UP'), ('g2', 'UP', 'UP'),
                          ('g9', 'DOWN', 'DOWN'), ('g10', 'DOWN', 'DOWN'), ('g11', 'DOWN', 'DOWN')])
        out = fn.gsea_preranked(ranks, g2t, collections=('C',), min_size=3,
                                max_size=100, n_perm=200, seed=0)
        up = out[out['term_id'] == 'UP'].iloc[0]
        down = out[out['term_id'] == 'DOWN'].iloc[0]
        # top-concentrated set -> up / positive NES
        self.assertEqual(up['direction'], 'up')
        self.assertGreater(up['NES'], 0)
        # bottom-concentrated set -> down / negative NES
        self.assertEqual(down['direction'], 'down')
        self.assertLess(down['NES'], 0)


# ======================================================================
# Tier A — signature / fingerprint / distance
# ======================================================================

class TestSignature(unittest.TestCase):

    def test_mean_logfc_rank_aggregates_and_uppercases(self):
        """Mean per-gene logFC over the chosen compounds only, gene symbols
        upper-cased; compounds outside the set are excluded."""
        df = pd.DataFrame({'compound': ['C1', 'C1', 'C2', 'C2', 'C3'],
                           'genes': ['g1', 'g2', 'g1', 'g2', 'g1'],
                           'logfc': [2.0, 4.0, 4.0, 6.0, 100.0]})
        r = fn.mean_logfc_rank(df, {'C1', 'C2'})
        # mean over C1+C2 per gene, index upper-cased
        self.assertAlmostEqual(r['G1'], 3.0)
        self.assertAlmostEqual(r['G2'], 5.0)
        # C3 (excluded) does not leak into the ranking
        self.assertEqual(len(r), 2)

    def test_select_strong_signature_compounds(self):
        """Keep a compound only if it is BOTH active (activity in bins) AND has a
        peak |NES| >= threshold."""
        fe = _func_enrich([('C1', 'f1', 2.5), ('C1', 'f2', 0.1),    # strong
                           ('C2', 'f1', 0.5), ('C2', 'f2', -0.3),   # weak
                           ('C3', 'f1', 3.0), ('C3', 'f2', 0.0)])   # strong but silent
        ms = pd.DataFrame({'compound': ['C1', 'C2', 'C3'],
                           'activity': ['Low (2-10)', 'High (>25)', 'Silent']})
        out = fn.select_strong_signature_compounds(fe, ms, max_abs_nes=2.0, verbose=False)
        # only C1 is active AND strong
        self.assertEqual(set(out['compound']), {'C1'})

    def test_label_signature_clusters(self):
        """Each cluster is named by its strongest |mean NES| function + arrow;
        compound-function names split on ' / ' and take the first token."""
        means = pd.DataFrame(
            {'Cell cycle / mitosis': [-3.0, 0.2], 'DNA replication': [0.5, 2.5],
             'Transport / vesicle': [1.0, -0.3]}, index=[0, 1])
        labels = fn.label_signature_clusters(means)
        # strongest pole is cell-cycle-down for C0
        self.assertEqual(labels[0], 'C0: Cell cycle ↓')
        # strongest pole is DNA-replication-up for C1
        self.assertEqual(labels[1], 'C1: DNA replication ↑')

    def test_signature_matrix_from_enrichment_pivots_and_fills(self):
        """Pivot tidy enrichment to compound × function; missing cells filled."""
        fe = _func_enrich([('C1', 'f1', 1.0), ('C1', 'f2', 2.0), ('C2', 'f1', 3.0)])
        M = fn.signature_matrix_from_enrichment(fe)
        # compound × function matrix
        self.assertEqual(M.shape, (2, 2))
        # present value preserved
        self.assertEqual(M.loc['C1', 'f2'], 2.0)
        # missing (C2,f2) filled with the neutral 0.0
        self.assertEqual(M.loc['C2', 'f2'], 0.0)

    def test_compound_distance_matrix_cosine(self):
        """Cosine distance: identical rows -> 0, orthogonal -> 1; diagonal NaN
        (exclude_self); square + symmetric."""
        feats = pd.DataFrame({'x': [1.0, 1.0, 0.0], 'y': [0.0, 0.0, 1.0]},
                             index=['A', 'B', 'C'])
        D = fn.compound_distance_matrix(feats, metric='cosine')
        # square, indexed by compound
        self.assertEqual(D.shape, (3, 3))
        # self-distance masked
        self.assertTrue(np.isnan(D.loc['A', 'A']))
        # identical vectors -> ~0 distance
        self.assertAlmostEqual(D.loc['A', 'B'], 0.0, places=6)
        # orthogonal vectors -> ~1 distance
        self.assertAlmostEqual(D.loc['A', 'C'], 1.0, places=6)


# ======================================================================
# Tier A — metrics
# ======================================================================

class TestMetrics(unittest.TestCase):

    def test_per_class_report_perfect_prediction(self):
        """Perfect predictions + perfect probabilities -> Accuracy/F1/ROC_auc=1
        per class; returns one row per class with the metric columns."""
        y = np.array(['a', 'a', 'b', 'b'])
        proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        out = fn.per_class_report(y, y, proba, classes=['a', 'b'])
        # one row per class
        self.assertEqual(len(out), 2)
        # perfect classification -> unit metrics
        self.assertAlmostEqual(out['Accuracy'].iloc[0], 1.0)
        self.assertAlmostEqual(out['F1'].iloc[0], 1.0)
        self.assertAlmostEqual(out['ROC_auc'].iloc[0], 1.0)

    def test_floor_zero_pvalues_noop_when_no_zeros(self):
        """No 0.0 p-values -> early return, nothing floored, no render."""
        meas = pd.DataFrame({'genes': ['g1', 'g2'], 'uniquecontrast': ['u1', 'u1'],
                             'pvalue': [0.01, 0.5], 'significant': [1, 0],
                             'logfc': [-2.0, 0.1], 'plate': ['P1', 'P1']})
        res = fn.floor_zero_pvalues_and_refresh_volcanoes(meas, volcano_dir='/tmp/_unused')
        # nothing to floor -> zero counts and no render stats
        self.assertEqual(res['n_floored'], 0)
        self.assertIsNone(res['stats'])


# ======================================================================
# Tier A — plate-quality CV (small synthetic + mocked harness)
# ======================================================================

class TestPlateCV(unittest.TestCase):

    @staticmethod
    def _plate_data(n=12, genes=('G',), plates=('P1', 'P2'), seed=0):
        rng = np.random.RandomState(seed)
        comps = [f'c{i}' for i in range(n)]
        rows = []
        for g in genes:
            for p in plates:
                for c in comps:
                    rows.append((c, g, p, float(rng.normal())))
        df_raw = pd.DataFrame(rows, columns=['compound', 'genes', 'MSPlate', 'logfc_corrected'])
        MF = pd.DataFrame({'compound': comps,
                           'F1': rng.rand(n), 'F2': rng.rand(n), 'F3': rng.rand(n)})
        return df_raw, MF, comps

    def test_assess_plates_globally_structure(self):
        """LOPO scan returns the matrix / per-plate scores / drop list with the
        documented keys and the evaluated plates as matrix columns."""
        df_raw, MF, _ = self._plate_data()
        res = fn.assess_plates_globally(df_raw, MF, genes=['G'], min_train=3,
                                        min_test=2, n_rf_jobs=1, verbose=False)
        # documented return contract
        self.assertEqual(set(res), {'lopo_matrix', 'plate_scores', 'recommended_drop'})
        # both plates evaluated as columns of the LOPO matrix
        self.assertEqual(set(res['lopo_matrix'].columns), {'P1', 'P2'})
        # recommendation is a (possibly empty) list
        self.assertIsInstance(res['recommended_drop'], list)

    def test_validate_plate_drop_orchestration_with_mock(self):
        """With a fixed-R² mock harness, keep_all == drop so Δ==0; output carries
        the per-gene keep/drop/delta columns."""
        df_raw, MF, _ = self._plate_data()
        out = fn.validate_plate_drop(df_raw, MF, genes=['G'], drop_plates=['P2'],
                                     n_rf_jobs=1, verbose=False, ML_Reg_module=_MockReg(0.5))
        # delta = drop - keep_all; both 0.5 -> 0
        self.assertAlmostEqual(out.loc['G', 'delta'], 0.0)
        # the pivoted result exposes both conditions + counts
        for col in ['keep_all', 'drop', 'n_keep', 'n_drop', 'delta']:
            self.assertIn(col, out.columns)

    def test_cumulative_plate_ablation_with_mock(self):
        """k = 0..len(drop_order) rows per gene; Δ measured vs each gene's k=0
        baseline (0 here since the mock R² is constant)."""
        df_raw, MF, _ = self._plate_data()
        out = fn.cumulative_plate_ablation(df_raw, MF, genes=['G'], drop_order=['P2'],
                                           n_rf_jobs=1, verbose=False, ML_Reg_module=_MockReg(0.5))
        # one row for k=0 and one for k=1
        self.assertEqual(sorted(out['k'].unique()), [0, 1])
        # constant R² -> zero marginal delta
        self.assertTrue((out['delta'].abs() < 1e-9).all())


# ======================================================================
# Tier B — smoke tests (Agg backend / tmp dir)
# ======================================================================

class TestSmoke(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def test_function_enrichment_all_pipeline(self):
        """End-to-end per-compound ORA+GSEA over coarse categories on tiny
        synthetic data -> tidy compound × function frame with NES columns."""
        rng = np.random.RandomState(0)
        cats = {f'g{i}': ('CatA' if i < 6 else 'CatB') for i in range(12)}
        rows = []
        for comp in ['C1', 'C2']:
            for g, _cat in cats.items():
                rows.append((comp, g, float(rng.normal()), float(rng.uniform(1e-4, 1)),
                             int(rng.rand() < 0.3)))
        df_raw = pd.DataFrame(rows, columns=['compound', 'genes', 'logfc', 'pvalue', 'significant'])
        out = fn.function_enrichment_all(df_raw, cats, n_perm=50, n_jobs=1,
                                         min_overlap=1, verbose=False)
        # tidy output carries the GSEA column and both compounds
        self.assertIn('gsea_NES', out.columns)
        self.assertEqual(set(out['compound']), {'C1', 'C2'})

    def test_plot_function_enrichment_smoke(self):
        """Lollipop of per-function enrichment draws without error."""
        df = pd.DataFrame({'function': ['DNA replication', 'Cell cycle / mitosis', 'Signaling'],
                           'gsea_NES': [2.4, -1.8, 0.3], 'gsea_fdr': [0.01, 0.03, 0.6]})
        fn.plot_function_enrichment(df)
        # a figure with axes was produced
        self.assertTrue(plt.gcf().get_axes())

    def test_plot_activity_composition_bars_smoke(self):
        """Stacked activity-composition bars draw across two tranches."""
        fn.plot_activity_composition_bars(_ms_two_tranches(), annotate=False)
        # bars rendered onto an axes
        self.assertTrue(plt.gcf().get_axes())

    def test_plot_activity_composition_bars_by_group_normalized(self):
        """group_col + normalize: one 100 % bar per group, in the order asked, counts in the summary."""
        ms = _ms_two_tranches().assign(flavor=['Music', 'Music', 'Lipo', 'Lipo', 'Sonic', 'Library'])
        ax, summary = fn.plot_activity_composition_bars(
            ms, group_col='flavor', order=['Sonic', 'Music', 'Lipo', 'Library', 'Absent'],
            normalize=True, annotate=False)
        # a group named in `order` but absent from the frame is skipped, the rest keep that order
        self.assertEqual(list(summary.index), ['Sonic', 'Music', 'Lipo', 'Library'])
        # the summary holds counts, not shares — 6 compounds over the 4 bars
        self.assertEqual(summary['n'].tolist(), [1, 2, 2, 1])
        # every bar is scaled to 100 %, so the y-axis stops just above it
        self.assertAlmostEqual(ax.get_ylim()[1], 112)
        # the x-axis carries the group values, not dates
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()],
                         ['Sonic', 'Music', 'Lipo', 'Library'])

    def test_plot_activity_composition_bars_without_silent(self):
        """show_silent=False: the silent band leaves the stack, so each bar stops at its activity rate."""
        ms = _ms_two_tranches().assign(flavor=['Music'] * 4 + ['Lipo'] * 2)
        ax, summary = fn.plot_activity_composition_bars(
            ms, group_col='flavor', order=['Music', 'Lipo'], normalize=True,
            show_silent=False, annotate=False)
        # the silent band is not drawn, so it is absent from the legend
        self.assertNotIn('Silent', [t.get_text() for t in ax.get_legend().get_texts()])
        # Music holds 2 silent of 4, so its bar stops at 50 %; Lipo holds none and reaches 100 %
        tops = [max(b.get_y() + b.get_height() for b in ax.patches
                    if round(b.get_x() + b.get_width() / 2) == j) for j in (0, 1)]
        self.assertEqual([round(t) for t in tops], [50, 100])
        # the axis top follows the tallest bar drawn
        self.assertAlmostEqual(ax.get_ylim()[1], 112.0)
        # the summary still counts every compound, silent included
        self.assertEqual(summary['n'].tolist(), [4, 2])
        self.assertEqual(summary['Silent'].tolist(), [2, 0])

    def test_plot_activity_composition_bars_log_size(self):
        """log_size: each bar stands at log10 n, and its segments split that height by share."""
        ms = _ms_two_tranches().assign(flavor=['Music'] * 4 + ['Lipo'] * 2)
        ax, summary = fn.plot_activity_composition_bars(
            ms, group_col='flavor', order=['Music', 'Lipo'], log_size=True, annotate=False)
        tops = [max(b.get_y() + b.get_height() for b in ax.patches
                    if round(b.get_x() + b.get_width() / 2) == j) for j in (0, 1)]
        # Music holds 4 compounds and Lipo 2, so the bars stop at log10(4) and log10(2)
        self.assertTrue(np.allclose(tops, np.log10([4, 2])))
        # Music's bottom (silent) band is 2 of its 4 compounds, so it fills half of the bar
        silent = next(b.get_height() for b in ax.patches
                      if round(b.get_x() + b.get_width() / 2) == 0 and b.get_y() == 0)
        self.assertAlmostEqual(silent, np.log10(4) / 2)
        # the major ticks sit on whole powers of ten, labelled as sizes
        self.assertEqual(list(ax.get_yticks())[:2], [0, 1])
        self.assertEqual(ax.get_yticklabels()[0].get_text(), '1')
        # the summary still holds counts, not logs
        self.assertEqual(summary['n'].tolist(), [4, 2])

    def test_plot_activity_composition_bars_bracket(self):
        """bracket: one span per bar from the first category's bottom to the last one's top, labelled with their sum."""
        ms = pd.DataFrame({'flavor': ['A'] * 4,
                           'activity': ['Silent', 'Single (1)', 'Low (2-10)', 'Low (2-10)']})
        ax, _ = fn.plot_activity_composition_bars(ms, group_col='flavor', normalize=True, annotate=False,
                                                  show_n=False, bracket=('Single (1)', 'Low (2-10)'))
        # Single is 1 of 4 and Low 2 of 4, so the bracket reads 75 %
        self.assertEqual([t.get_text() for t in ax.texts], ['75%'])
        # the vertical stroke spans 25 % to 100 %: from Single's bottom to Low's top
        span = next(l for l in ax.lines if len(l.get_xdata()) == 4)
        self.assertEqual(sorted(span.get_ydata())[::3], [25.0, 100.0])
        # bracket lines never reach the legend
        self.assertNotIn('_child', ' '.join(t.get_text() for t in ax.get_legend().get_texts()))

    def test_plot_activity_rate_by_tranche_smoke(self):
        """Per-tranche activity-rate bar plot draws without error."""
        fn.plot_activity_rate_by_tranche(_ms_two_tranches(), annotate=False)
        # rate bars rendered onto an axes
        self.assertTrue(plt.gcf().get_axes())

    def test_plot_activity_composition_over_time_smoke(self):
        """100%-stacked activity composition area draws without error."""
        fn.plot_activity_composition_over_time(_ms_two_tranches())
        # stacked area rendered onto an axes
        self.assertTrue(plt.gcf().get_axes())

    def test_plot_activity_area_absolute_smoke(self):
        """Absolute (count) stacked activity area draws without error."""
        fn.plot_activity_area_absolute(_ms_two_tranches())
        # area rendered onto an axes
        self.assertTrue(plt.gcf().get_axes())

    def test_plot_volcano_smoke(self):
        """Single-compound volcano draws with one gene highlighted."""
        df = pd.DataFrame({'compound': ['C1'] * 4,
                           'genes': ['TP53', 'MDM2', 'CDK1', 'MYC'],
                           'logfc': [-3.0, 2.0, -0.2, 0.1],
                           'pvalue': [1e-5, 1e-4, 0.5, 0.8]})
        fn.plot_volcano(df, 'C1', 'TP53')
        # volcano rendered onto an axes
        self.assertTrue(plt.gcf().get_axes())

    def test_plot_volcano_labels_top_down_genes(self):
        """gene=None labels the top_n down genes, the highest -logfc * -log10 p first.

        12 significant-down genes whose score grows with the index, plus one up and
        one ns gene: the default top_n=10 must label D02..D11 and nothing else.
        """
        fig, ax = plt.subplots()
        fn.plot_volcano(_volcano_genes(), 'C1', None, ax=ax)
        # exactly the ten highest-scoring down genes carry a label
        self.assertEqual(sorted(t.get_text() for t in ax.texts if t.get_text()),
                         [f'D{i:02d}' for i in range(2, 12)])
        plt.close(fig)

    def test_plot_volcano_silent_gets_no_label(self):
        """gene=None on a Silent compound (no significant row with logfc < 0) labels nothing,
        although the thresholds still colour the same genes as down."""
        fig, ax = plt.subplots()
        fn.plot_volcano(_volcano_genes().assign(significant=0.0), 'C1', None, ax=ax)
        # no label: the significant flag, not the thresholds, decides the Silent case
        self.assertFalse([t for t in ax.texts if t.get_text()])
        plt.close(fig)

    def test_plot_volcano_save_path(self):
        """save_path writes the figure and creates the folder that does not exist yet."""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'new' / 'volcano.png'
            fn.plot_volcano(_volcano_genes(), 'C1', None, save_path=str(out))
            # the png exists in the folder the helper created
            self.assertTrue(out.exists())
        plt.close('all')

    def test_plot_volcano_significant_labels_top_down_genes(self):
        """gene=None with top_n=10 labels the ten highest-scoring significant down genes.

        Same 12 significant-down genes as the plot_volcano test, keyed on the compound:
        D02..D11 must carry a label and nothing else, and the y axis starts at 0.
        """
        fig, ax = plt.subplots()
        fn.plot_volcano_significant(_volcano_genes(), 'C1', None, key='compound', top_n=10, ax=ax)
        # exactly the ten highest-scoring down genes carry a label
        self.assertEqual(sorted(t.get_text() for t in ax.texts if t.get_text()),
                         [f'D{i:02d}' for i in range(2, 12)])
        # -log10 p is never negative, so the axis starts at 0
        self.assertEqual(ax.get_ylim()[0], 0)
        plt.close(fig)

    def test_plot_volcano_significant_no_label_by_default_or_silent(self):
        """The default top_n=0 labels nothing, and a Silent volcano labels nothing even with top_n=10.

        The default keeps the old behaviour for the existing callers; on a Silent volcano no row
        is significant, so there is no down gene to label.
        """
        for df, kw in [(_volcano_genes(), {}), (_volcano_genes().assign(significant=0.0), {'top_n': 10})]:
            fig, ax = plt.subplots()
            fn.plot_volcano_significant(df, 'C1', None, key='compound', ax=ax, **kw)
            # no gene label on the axes
            self.assertFalse([t for t in ax.texts if t.get_text()])
            plt.close(fig)

    def test_plot_autoresearch_progress_smoke(self):
        """Progress plot reads the sample JSONL log and returns (fig, ax)."""
        fig, ax = fn.plot_autoresearch_progress(DATA / 'sample_autoresearch.jsonl',
                                                metric_name='pr_auc')
        # returns a populated matplotlib figure/axes pair
        self.assertTrue(ax.get_lines() or ax.collections)

    def test_recompute_volcanoes_writes_image(self):
        """recompute_volcanoes renders the requested (gene, key) volcano to disk
        (exercises plot_volcano_significant + the cache writer)."""
        meas = pd.DataFrame({'genes': ['TP53', 'MDM2', 'CDK1', 'MYC'],
                             'uniquecontrast': ['u1'] * 4,
                             'logfc': [-3.0, -2.5, 0.1, 0.2],
                             'pvalue': [1e-6, 1e-5, 0.4, 0.7],
                             'significant': [1, 1, 0, 0],
                             'plate': ['P1'] * 4})
        with tempfile.TemporaryDirectory() as d:
            stats = fn.recompute_volcanoes(meas, [('TP53', 'u1')], d,
                                           significant=True, size_px=200, n_jobs=1)
            # one volcano image (SVG) produced in the cache dir
            self.assertTrue(list(Path(d).glob('*.svg')) or list(Path(d).glob('*.png')))


# ======================================================================
# Tier C — not unit-tested (explicit, so the gaps are visible)
# ======================================================================

class TestNotUnitTested(unittest.TestCase):

    @unittest.skip("network: live OpenTargets GraphQL API")
    def test_get_opentarget_disease_score(self):
        pass

    @unittest.skip("integration: interactive 3D HTML builder (network + RDKit + many files)")
    def test_plot_target_3d(self):
        pass

    @unittest.skip("integration: interactive 3D HTML builder (network + RDKit + many files)")
    def test_plot_3d_interface(self):
        pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
