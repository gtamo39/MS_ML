"""
General-purpose helpers shared across the MS_ML project.

Currently contains:
  * OpenTargets target-disease association helpers (GraphQL API + local-bulk
    parquet backend). Moved here from Statistics_tools.py.
"""

import os
import functools
import numpy as np
import pandas as pd

from tqdm import tqdm


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# OpenTargets — target-disease association scores
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

_OT_URL = 'https://api.platform.opentargets.org/api/v4/graphql'


def _ot_session():
    """Build a requests.Session with retries — mirrors the pattern used in the
    PubChem cell. Cached on the function attribute so repeated calls re-use it."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    if not hasattr(_ot_session, '_s'):
        s = requests.Session()
        s.mount('https://', HTTPAdapter(max_retries=Retry(
            total=5, backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=['POST'],
        )))
        _ot_session._s = s
    return _ot_session._s


def _ot_post(query, variables, timeout=20):
    r = _ot_session().post(_OT_URL,
                           json={'query': query, 'variables': variables},
                           timeout=timeout)
    r.raise_for_status()
    payload = r.json()
    if payload.get('errors'):
        raise RuntimeError(payload['errors'])
    return payload['data']


def _ot_resolve_target_id(gene_symbol):
    """gene symbol → Ensembl target id (None if no hit)."""
    q = '''query ($q: String!) {
      search(queryString: $q, entityNames:["target"]) { hits { id name entity } }
    }'''
    hits = _ot_post(q, {'q': gene_symbol})['search']['hits']
    return hits[0]['id'] if hits else None


def _ot_get_target_diseases(ensembl_id, size=30):
    """Top-`size` associated diseases for one Ensembl target id."""
    q = '''query ($id: String!, $size: Int!) {
      target(ensemblId: $id) {
        id approvedSymbol approvedName
        associatedDiseases(page: {index: 0, size: $size}) {
          count
          rows {
            score
            datatypeScores { id score }
            disease { id name therapeuticAreas { name } }
          }
        }
      }
    }'''
    return _ot_post(q, {'id': ensembl_id, 'size': size})['target']


_OT_DATATYPES = ['genetic_association', 'genetic_literature', 'somatic_mutation',
                 'animal_model', 'rna_expression', 'affected_pathway',
                 'literature', 'known_drug']


def get_opentarget_disease_score(df, gene_col='gene', top_n=30, verbose=True,
                                  ot_root=None):
    """
    For each gene symbol in ``df[gene_col]``, return the top-N associated
    diseases with overall + per-datatype association scores, one row per
    (gene, disease) pair.

    Two modes:
      * ``ot_root=None`` (default): query OpenTargets' GraphQL API. Suitable
        for ≤ a few hundred genes. Sends only the gene symbols; no project
        data leaves.
      * ``ot_root='/path/to/opentarget'``: read from a local bulk dump,
        scaling to thousands of genes in seconds. The folder must contain
        these subdirs (downloaded from https://platform.opentargets.org/downloads):
            target/                              (Targets core)
            disease/                             (Diseases core)
            association_overall_indirect/        (Associations - indirect)
            association_by_datatype_indirect/    (Associations - indirect, by data type)

    :param df df: dataframe with a column of gene symbols (HGNC / approved-symbol).
    :param str gene_col: name of the column holding gene symbols.
    :param int top_n: number of diseases to keep per target (sorted by overall score).
    :param bool verbose: print a [skip] line for unresolved symbols.
    :param str ot_root: if set, read from local bulk dump instead of the API.

    :return df: long-format with columns
        target_symbol | target_id | target_name | disease_name | disease_id |
        overall_score | genetic_association | genetic_literature | somatic_mutation |
        animal_model | rna_expression | affected_pathway | literature | known_drug |
        therapeutic_areas
    """
    if ot_root is not None:
        return _get_ot_score_local(df, gene_col, top_n, verbose, ot_root)

    # All networking helpers are local closures so this stays autoreload-safe
    # (a module-level ``_ot_session`` sometimes goes stale when superreload
    # patches in-place — see CLAUDE.md verify-changes note).
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    URL = 'https://api.platform.opentargets.org/api/v4/graphql'
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(
        total=5, backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=['POST'],
    )))

    def _post(q, v, timeout=20):
        r = session.post(URL, json={'query': q, 'variables': v}, timeout=timeout)
        r.raise_for_status()
        payload = r.json()
        if payload.get('errors'):
            raise RuntimeError(payload['errors'])
        return payload['data']

    def _resolve(g):
        q = '''query ($q: String!) {
          search(queryString: $q, entityNames:["target"]) { hits { id } }
        }'''
        hits = _post(q, {'q': g})['search']['hits']
        return hits[0]['id'] if hits else None

    def _diseases(eid, size):
        q = '''query ($id: String!, $size: Int!) {
          target(ensemblId: $id) {
            id approvedSymbol approvedName
            associatedDiseases(page: {index: 0, size: $size}) {
              count
              rows {
                score
                datatypeScores { id score }
                disease { id name therapeuticAreas { name } }
              }
            }
          }
        }'''
        return _post(q, {'id': eid, 'size': size})['target']

    genes = list(pd.Series(df[gene_col]).dropna().astype(str).unique())
    rows = []
    for gene in tqdm(genes, desc='OpenTargets targets'):
        try:
            tid = _resolve(gene)
            if not tid:
                if verbose:
                    print(f'  [skip] no Ensembl id for {gene!r}')
                continue
            t = _diseases(tid, size=top_n)
        except Exception as e:
            if verbose:
                print(f'  [skip] {gene!r}: {type(e).__name__} {e}')
            continue
        for r in t['associatedDiseases']['rows']:
            ds = {d['id']: d['score'] for d in r['datatypeScores']}
            rows.append({
                'target_symbol':       t['approvedSymbol'],
                'target_id':           t['id'],
                'target_name':         t['approvedName'],
                'disease_name':        r['disease']['name'],
                'disease_id':          r['disease']['id'],
                'overall_score':       r['score'],
                'genetic_association': ds.get('genetic_association', 0.0),
                'somatic_mutation':    ds.get('somatic_mutation', 0.0),
                'animal_model':        ds.get('animal_model', 0.0),
                'rna_expression':      ds.get('rna_expression', 0.0),
                'affected_pathway':    ds.get('affected_pathway', 0.0),
                'literature':          ds.get('literature', 0.0),
                'known_drug':          ds.get('known_drug', 0.0),
                'therapeutic_areas':   '|'.join(ta['name'] for ta in r['disease']['therapeuticAreas']),
            })
    return pd.DataFrame(rows)


def _get_ot_score_local(df, gene_col, top_n, verbose, ot_root):
    """
    Local-bulk backend for :func:`get_opentarget_disease_score`. Reads parquet
    files with predicate pushdown so we only pull rows for the user's genes —
    even on the full 4.7 GB association dump it returns in a few seconds.
    """
    genes = list(pd.Series(df[gene_col]).dropna().astype(str).unique())
    if verbose:
        print(f'> local OT lookup for {len(genes):,} unique gene symbols')

    # 1) Symbol → Ensembl id via the Targets core dataset (push the symbol filter into parquet)
    targets_meta = pd.read_parquet(
        os.path.join(ot_root, 'target'),
        columns=['id', 'approvedSymbol', 'approvedName'],
        filters=[('approvedSymbol', 'in', genes)],
    ).rename(columns={'id': 'target_id', 'approvedSymbol': 'target_symbol',
                      'approvedName': 'target_name'})
    if verbose:
        missing = sorted(set(genes) - set(targets_meta['target_symbol']))
        print(f'  matched {len(targets_meta):,} / {len(genes):,} symbols'
              + (f'   (e.g. unmatched: {missing[:5]} …)' if missing else ''))
    if targets_meta.empty:
        return pd.DataFrame()
    target_ids = list(targets_meta['target_id'])

    # 2) Overall associations — filter by targetId at parquet read time
    overall = pd.read_parquet(
        os.path.join(ot_root, 'association_overall_indirect'),
        columns=['diseaseId', 'targetId', 'associationScore', 'evidenceCount'],
        filters=[('targetId', 'in', target_ids)],
    ).rename(columns={'targetId': 'target_id', 'diseaseId': 'disease_id',
                      'associationScore': 'overall_score',
                      'evidenceCount': 'evidence_count'})

    # 3) Top-N diseases per target by overall score — done before the per-datatype
    #    join so the pivot only happens on the rows we'll keep.
    overall = (overall.sort_values('overall_score', ascending=False)
                      .groupby('target_id', sort=False).head(top_n))

    # 4) Per-datatype scores, filtered by (target, disease) we kept above
    keep_pairs = set(zip(overall['target_id'], overall['disease_id']))
    dt_long = pd.read_parquet(
        os.path.join(ot_root, 'association_by_datatype_indirect'),
        columns=['diseaseId', 'targetId', 'aggregationValue', 'associationScore'],
        filters=[('targetId', 'in', target_ids)],
    ).rename(columns={'targetId': 'target_id', 'diseaseId': 'disease_id',
                      'aggregationValue': 'datatype', 'associationScore': 'score'})
    dt_long = dt_long[
        list(map(lambda tup: tup in keep_pairs,
                 zip(dt_long['target_id'], dt_long['disease_id'])))
    ]
    dt_wide = (dt_long.pivot_table(index=['target_id', 'disease_id'],
                                    columns='datatype', values='score',
                                    fill_value=0.0)
                      .reset_index())

    # 5) Disease metadata (name + therapeutic-area EFO ids)
    disease_meta = pd.read_parquet(
        os.path.join(ot_root, 'disease'),
        columns=['id', 'name', 'therapeuticAreas'],
        filters=[('id', 'in', list(overall['disease_id'].unique()))],
    ).rename(columns={'id': 'disease_id', 'name': 'disease_name'})
    # Map therapeutic-area EFO ids → human-readable names within the same dataset
    ta_meta = pd.read_parquet(
        os.path.join(ot_root, 'disease'), columns=['id', 'name'],
    )
    id2name = dict(zip(ta_meta['id'], ta_meta['name']))
    def _ta_to_str(lst):
        # `lst` can be None, list, or numpy array (truthy-check is ambiguous on np.array)
        if lst is None:
            return ''
        return '|'.join(id2name.get(x, x) for x in lst)
    disease_meta['therapeutic_areas'] = disease_meta['therapeuticAreas'].apply(_ta_to_str)
    disease_meta = disease_meta.drop('therapeuticAreas', axis=1)

    # 6) Stitch
    out = (overall
           .merge(dt_wide, on=['target_id', 'disease_id'], how='left')
           .merge(targets_meta, on='target_id', how='left')
           .merge(disease_meta, on='disease_id', how='left'))

    # 7) Make sure every datatype column exists, in the canonical order, then reorder
    for c in _OT_DATATYPES:
        if c not in out.columns:
            out[c] = 0.0
    cols = (['target_symbol', 'target_id', 'target_name',
             'disease_name', 'disease_id', 'overall_score']
            + _OT_DATATYPES + ['therapeutic_areas'])
    return out[[c for c in cols if c in out.columns]].reset_index(drop=True)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Proteomics data loading + MS-recency filtering
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def join_sources(s):
    """
    Join the proteomics sources of a group into one tag: sorted, unique, non-null, separated by '+'
    (``BMS+SERAC``). A group with no source gives NaN. Used as a ``groupby(...).agg`` function.

    :param pd.Series s: the sources of one group.
    :return: str tag, or NaN.
    """
    u = sorted(set(s.dropna()))
    return '+'.join(u) if u else np.nan


def load_proteomics_data(
    raw_proteomics_path,
    clean_proteomics_path,
    drop_plates=('Plate12', 'Plate15', 'Plate23'),
    mode='serac',
    collections=('AJ', 'AK'),
    exclude_sources=('BMS',),
    verbose=True,
):
    """
    Load a raw proteomics table + its metadata table, then filter the raw rows
    to the latest/selected screen per compound with the noisy plates removed.
    Returns ``(df_raw, MS)``.

    The raw side is identical across data tranches; only the metadata recipe
    differs, switched by ``mode``:

      * ``mode='serac'`` (default) — clean CDD MS export. Drop ``CDD Number``,
        parse the screen date, and for compounds screened more than once keep
        only the latest-dated row (one per ``Molecule Name``). Join key:
        ``MSData - Proteomics activities: Molecule-Batch ID``.
      * ``mode='cddvault'`` — CDD Vault export. Rename ``SMILES`` → ``smiles``
        and keep only the ``collections`` of interest (drops PROTACs).
        Join key: ``Batch Molecule-Batch ID``.

    Common to both: the metadata ``Source`` column (with or without the
    ``MSData - Proteomics activities:`` prefix) becomes ``source``, upper-cased
    (the exports write both ``SERAC`` and ``Serac``). The rows of
    ``exclude_sources`` go first, before the latest-date step (config
    ``EXCLUDE_SOURCES``). This replaces the old ``Source == 'SERAC'`` rule, so
    a new source such as ``EVOTEC`` stays. Then read the raw table, split
    ``MoleculeBatchID`` (``SRB-0000385-001``) into ``compound`` + ``batch``,
    drop ``drop_plates`` by ``MSPlate`` (a GLOBAL rule — never per-gene), keep
    only the molecule-batches present in the metadata table, and give each raw
    row the ``source`` of its batch.

    :param str raw_proteomics_path: raw per-(compound, gene) CSV; needs
        ``MoleculeBatchID`` and ``MSPlate`` columns.
    :param str clean_proteomics_path: metadata CSV (schema depends on ``mode``);
        needs a ``Source`` column.
    :param list drop_plates: plate IDs removed from the raw table before filtering.
    :param str mode: ``'serac'`` or ``'cddvault'`` — selects the metadata recipe.
    :param list collections: ``cddvault`` mode only — Collections to keep.
    :param exclude_sources: metadata sources dropped, compared upper-case.
    :param bool verbose: print aggregate diagnostics (counts, shapes) — no
        per-compound rows are printed.

    :return: ``(df_raw, MS)`` — filtered raw table and the metadata table, both
        with a ``source`` column.
    """
    if mode not in ('serac', 'cddvault'):
        raise ValueError(f"mode must be 'serac' or 'cddvault', got {mode!r}")

    # --- Raw table (common to all tranches) ---
    # round_trip: the exports store p as a plain decimal, and the default parser cuts it after
    # ~17 digits, so every p < ~1e-17 reads as 0 (Px_interface fix of 2026-10-21).
    df_raw = pd.read_csv(raw_proteomics_path, float_precision='round_trip')
    if mode == 'cddvault':
        # Database export names this column 'unique'; match the earlier tranche.
        df_raw = df_raw.rename(columns={'unique': 'uniquecontrast'})
    parts = df_raw['MoleculeBatchID'].str.split('-', n=2, expand=True)
    df_raw['compound'] = parts[0] + '-' + parts[1]   # 'SRB-0000385'
    df_raw['batch']    = parts[2]                    # '001'

    # --- Metadata table: the source of each row (upper-cased), minus exclude_sources ---
    MS = pd.read_csv(clean_proteomics_path)
    src_col = next((c for c in ('MSData - Proteomics activities: Source', 'Source') if c in MS.columns), None)
    assert src_col is not None, f'no Source column found in {clean_proteomics_path}'
    MS['source'] = MS[src_col].astype('string').str.strip().str.upper()
    MS = MS[~MS['source'].isin([s.upper() for s in exclude_sources])]

    # --- recipe depends on `mode` ---
    if mode == 'serac':
        MS = MS.drop(['CDD Number'], axis=1)
        MS['MSData - Proteomics activities: Date'] = pd.to_datetime(
            MS['MSData - Proteomics activities: Date'])
        # If a compound is tested multiple times, keep only the latest date.
        MS = MS.sort_values('MSData - Proteomics activities: Date',
                            ascending=False).reset_index()
        MS = MS.groupby('Molecule Name').first().reset_index()
        batch_col = 'MSData - Proteomics activities: Molecule-Batch ID'
    else:
        MS = MS.rename(columns={'SMILES': 'smiles'})
        # Collections filtering deliberately dropped — PROTAC removal is now done upstream
        # via the AJ/AK-filtered serac_df; the inner merge with serac_df downstream will
        # drop anything not in those collections. Lets this mode work on stripped Vault
        # exports that lack the Collections column (e.g. the 20260529 tranche).
        # The `collections` arg above is kept for backwards compat but is now unused.
        # Join-key column varies across Vault exports — auto-detect.
        _batch_candidates = ['Batch Molecule-Batch ID', 'Molecule-Batch ID',
                             'MSData - Proteomics activities: Molecule-Batch ID']
        batch_col = next((c for c in _batch_candidates if c in MS.columns), None)
        assert batch_col is not None, (
            f"no Molecule-Batch ID column found in {clean_proteomics_path}; "
            f"expected one of {_batch_candidates}")

    if verbose:
        print(f'> mode={mode} | MS rows: {len(MS):,} | join key: {batch_col} '
              f'| sources kept: {MS["source"].value_counts().to_dict()} (excluded: {list(exclude_sources)})')
        if mode == 'serac':
            print('>', MS['Molecule Name'].nunique(), 'unique compounds')
            print('> Ligase(s)', list(MS['MSData - Proteomics activities: Ligase'].unique()))
            print('> Cellline', list(MS['MSData - Proteomics activities: Cell line'].unique()))
        else:
            print('> Collections kept:', list(collections))

    # --- Drop noisy plates (GLOBAL rule) + keep only molecule-batches in MS, with the source of their batch ---
    df_raw = df_raw[~df_raw['MSPlate'].isin(list(drop_plates))]
    df_raw = df_raw[df_raw['MoleculeBatchID'].isin(MS[batch_col])]
    df_raw['source'] = df_raw['MoleculeBatchID'].map(MS.groupby(batch_col)['source'].agg(join_sources))
    if verbose:
        print('> df_raw dim:', df_raw.shape)

    return df_raw, MS


def keep_latest_batch_per_compound(df_raw, compound_col='compound',
                                   batch_col='batch', date_col='date',
                                   verbose=True):
    """
    Collapse a per-(compound, gene) raw table to a single screen per compound.

    Two rules, applied in priority order **within each compound**:

      1. **Latest batch wins** — if a compound was screened under more than one
         batch number (e.g. ``001`` and ``002``), keep only the rows of the
         highest batch number.
      2. **Latest date breaks ties** — if the surviving (highest) batch was
         screened on more than one date (the "same batch measured twice" case),
         keep only the rows from the most recent ``date_col``.

    All rows of the single winning ``(batch, date)`` screen are kept — every
    gene row and every plate replicate of that screen survives; replicate
    aggregation happens downstream, not here. Batch is coerced to a number for
    ranking (non-numeric batches rank below numeric ones).

    :param df df_raw: per-(compound, gene) table; needs ``compound_col``,
        ``batch_col`` and ``date_col``.
    :param str compound_col: compound id column.
    :param str batch_col: batch column (``'001'``, ``'002'``, …); coerced to
        numeric for ranking.
    :param str date_col: screen-date column (datetime-like / parseable).
    :param bool verbose: print aggregate before/after counts — no per-compound
        rows are printed.
    :return: row subset of ``df_raw`` (original columns, index reset).
    """
    d = df_raw.copy()
    # Rank keys (non-numeric batch -> -1 so a real batch always wins).
    d['_batch_n'] = pd.to_numeric(d[batch_col], errors='coerce').fillna(-1)
    d['_date'] = pd.to_datetime(d[date_col], errors='coerce')

    # Rule 1: highest batch number per compound.
    d['_win_batch'] = d.groupby(compound_col)['_batch_n'].transform('max')
    d = d[d['_batch_n'] == d['_win_batch']]

    # Rule 2: among the surviving batch, the latest date per compound. If a compound has
    # NO valid date (all-NaT — e.g. a date-less source), _win_date is NaT and NaT==NaT is
    # False, so keep those rows explicitly rather than silently dropping the whole compound.
    d['_win_date'] = d.groupby(compound_col)['_date'].transform('max')
    d = d[(d['_date'] == d['_win_date']) | d['_win_date'].isna()]

    out = (d.drop(columns=['_batch_n', '_date', '_win_batch', '_win_date'])
             .reset_index(drop=True))
    if verbose:
        print(f'> latest-batch/date filter: {len(df_raw):,} -> {len(out):,} rows '
              f'| {df_raw[compound_col].nunique():,} -> {out[compound_col].nunique():,} '
              f'compounds')
    return out


def collapse_ms_latest_measurement(MS, compound_col='compound', date_col='date',
                                   verbose=True):
    """
    Collapse the MS metadata table to one row per compound, keeping the **latest
    measurement** but stamping it with the compound's **earliest** screen date.

    For a compound screened across several tranches, the most recent screen is
    the one we trust (``ndown`` / ``activity`` from the latest ``date_col`` row),
    but it is attributed to the date the compound was *first* screened — so
    tranche/cohort grouping counts the compound when it first appeared.

    Example — ``SRB1`` with ``(ndown=3, 2026-06-01)`` and ``(ndown=5, 2026-06-16)``
    collapses to a single row ``(ndown=5, date=2026-06-01)``.

    All other columns (``origin``, ``activity``, …) come from the latest-dated
    row; only ``date_col`` is overwritten with the earliest date.

    :param df MS: MS metadata, one row per (compound, tranche).
    :param str compound_col: compound id column.
    :param str date_col: screen-date column (datetime-like / parseable).
    :param bool verbose: print aggregate before/after counts.
    :return: one row per compound (original columns, index reset).
    """
    d = MS.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors='coerce')
    earliest = d.groupby(compound_col)[date_col].min()                 # first-seen date
    out = (d.sort_values(date_col)                                     # latest measurement
             .drop_duplicates(compound_col, keep='last')
             .reset_index(drop=True))
    out[date_col] = out[compound_col].map(earliest)                    # stamp earliest date
    if verbose:
        print(f'> MS collapse (latest measurement, earliest date): '
              f'{len(MS):,} -> {len(out):,} rows '
              f'| {MS[compound_col].nunique():,} compounds')
    return out


def rds_query(query, host, database='postgres', cred_file='~/.px_db_password',
              ca_bundle='global-bundle.pem'):
    """
    Read the result of one SQL query on the Px database into a DataFrame, in a read-only session
    with a verified TLS certificate (the session cannot write). COPY streams the result as CSV,
    and pandas parses it as it parses the Dropbox exports. Port of the Px_interface helper.

    The p-values are plain decimals with no exponent, so the parse is ``round_trip``: the default
    parser cuts a decimal after about 17 digits and reads every p below about 1e-17 as 0.

    :param query: SQL text (a trailing ';' is dropped) or a ``psycopg2.sql.Composable``.
    :param str host: RDS endpoint.
    :param str database: database name.
    :param str cred_file: file holding one line ``user:password``.
    :param str ca_bundle: Amazon RDS CA bundle (``verify-full``).
    :return: the query result.
    """
    import io, psycopg2
    from psycopg2 import sql
    if not isinstance(query, sql.Composable):
        query = sql.SQL(query.strip().rstrip(';'))
    with open(os.path.expanduser(cred_file)) as fh:
        user, password = fh.read().strip().split(':', 1)
    conn = psycopg2.connect(host=host, port=5432, dbname=database, user=user, password=password,
                            sslmode='verify-full', sslrootcert=os.path.expanduser(ca_bundle),
                            connect_timeout=10)
    try:
        conn.set_session(readonly=True)
        buf = io.BytesIO()
        with conn.cursor() as cur:
            cur.copy_expert(sql.SQL('COPY ({}) TO STDOUT WITH CSV HEADER').format(query), buf)
    finally:
        conn.close()
    buf.seek(0)
    return pd.read_csv(buf, float_precision='round_trip')


def rds_table(table, host, database='postgres', cred_file='~/.px_db_password',
              ca_bundle='global-bundle.pem'):
    """
    Read one table of the Px database: :func:`rds_query` of ``SELECT *`` on the quoted name.
    COPY streams at about 34 MB/s over the VPN, so ``px_fbx_measure`` takes about 3.4 min.

    :param str table: table name in schema ``public``.
    :param str host: RDS endpoint.
    :param str database: database name.
    :param str cred_file: file holding one line ``user:password``.
    :param str ca_bundle: Amazon RDS CA bundle.
    :return: the whole table.
    """
    from psycopg2 import sql
    return rds_query(sql.SQL('SELECT * FROM public.{}').format(sql.Identifier(table)),
                     host, database, cred_file, ca_bundle)


# Target schemas the FBX frames are coerced to (so a plain concat with the
# existing df_raw / MS frames lines up).
FBX_DFRAW_COLS = ['MoleculeBatchID', 'MSPlate', 'genes', 'pg', 'logfc', 'pvalue',
                  'adjpval', 'significant', 'uniquecontrast', 'compound', 'batch']
FBX_MS_COLS = ['compound', 'ndown', 'origin', 'activity', 'date']

# The delivered 'Cmpd Activity' / FBX 'activity' label as a function of ndown. Verified against
# the delivered pair on 7,218 of 7,219 compounds (2026-10-26).
ACTIVITY_EDGES  = [-1, 0, 1, 10, 25, np.inf]
ACTIVITY_LABELS = ['Silent', 'Single (1)', 'Low (2-10)', 'Medium (11-25)', 'High (>25)']


def ensure_fbx_plate(df):
    """
    Give an FBX frame a ``plate`` column, rebuilt from the ``uniquecontrast`` suffix when the
    export omits it (the 20260817 schema and the validation tables). Verified exact on the
    20260814 tranche, 240 of 240 pairs.

    :param df df: an FBX MEASURE / REPORT / MSSCORE frame with ``uniquecontrast``.
    :return: the frame, with ``plate`` present.
    """
    if 'plate' in df.columns:
        return df
    return df.assign(plate=df['uniquecontrast'].astype(str).str.split('_complement_').str[-1])


def fbx_glues_report(df):
    """
    Give ``px_fbx_glues_report`` the columns of the other REPORT tables. Since 2026-12, the table holds the
    validation report sheet. It keeps the batch id in ``molecule_batch_id``, not in ``srbnumber``. It keeps the
    genes in ``target_`` when ``target`` is empty. Port of ``Px_interface._glues_report`` (2026-12-01).

    :param df df: a ``px_fbx_glues_report`` frame.
    :return: the frame, with ``srbnumber``, and with ``target`` filled from ``target_``.
    """
    if 'target_' in df:
        df = df.assign(target=df['target'].fillna(df['target_'])).drop(columns='target_')
    return df if 'srbnumber' in df else df.rename(columns={'molecule_batch_id': 'srbnumber'})


def format_fbx_frames(measure, report, *, control_compounds=(), contaminants=(),
                      drop_plate_substr=('MLN', 'KO', 'Eval'),
                      dfraw_cols=FBX_DFRAW_COLS, label='', verbose=True):
    """
    Crosswalk one FBX MEASURE + REPORT pair into the ``df_raw`` schema plus a per-compound
    activity summary. Shared by :func:`load_fbx_tranche` (the Dropbox folders) and
    :func:`load_fbx_rds` (the Px database), so both paths apply the same rules.

    MEASURE carries the per-(gene x experiment) signal keyed by ``uniquecontrast``; REPORT maps
    ``uniquecontrast`` -> ``srbnumber`` (the full ``MoleculeBatchID``), which splits into
    ``compound`` (``SRB-XXXXXXX``) + ``batch`` (``NNN``). The MS side keeps the experiment with
    the highest ``nr_down`` per compound.

    :param df measure: FBX MEASURE rows (``uniquecontrast``, ``genes``, ``pg``, ``logfc``, ...).
    :param df report: FBX REPORT rows (``uniquecontrast``, ``srbnumber``, ``nr_down``, ``activity``).
    :param control_compounds: control compound ids to drop entirely.
    :param contaminants: contaminant compound ids to drop entirely.
    :param drop_plate_substr: drop any plate whose name holds one of these substrings
        (case-insensitive — the MLN / KO / Eval conditions).
    :param list dfraw_cols: target df_raw column order.
    :param str label: name used in the printed counts (a tranche folder or a date).
    :param bool verbose: print aggregate counts — no per-compound rows.
    :return: ``(df_raw_fbx, MS_fbx)``. ``MS_fbx`` holds ``compound | ndown | activity``; the
        caller stamps ``origin`` and ``date``, because a folder carries one date while the
        database carries one per experiment.
    """
    measure, report = ensure_fbx_plate(measure), ensure_fbx_plate(report)

    # drop unwanted plates (substring match on the plate name, case-insensitive)
    _pat = '|'.join(drop_plate_substr)
    _mpl = measure['plate'].astype(str)
    _dropped = sorted(set(_mpl[_mpl.str.contains(_pat, case=False, na=False)]))
    measure = measure[~_mpl.str.contains(_pat, case=False, na=False)]
    report  = report[~report['plate'].astype(str).str.contains(_pat, case=False, na=False)]
    if verbose and _dropped:
        print(f'> {label}: dropped {len(_dropped)} plates matching {drop_plate_substr}: {_dropped}')

    # control + contaminant compounds to drop entirely
    _remove = set(map(str, control_compounds)) | set(map(str, contaminants))

    # uniquecontrast -> srbnumber (MoleculeBatchID) -> compound + batch
    rep = (report[['uniquecontrast', 'srbnumber']]
           .dropna(subset=['srbnumber']).drop_duplicates('uniquecontrast'))
    sp  = rep['srbnumber'].astype(str).str.split('-', n=2, expand=True)
    rep = rep.assign(MoleculeBatchID=rep['srbnumber'], compound=sp[0] + '-' + sp[1], batch=sp[2])

    # --- df_raw schema (per gene x experiment) ---
    df_raw_fbx = (measure.merge(rep[['uniquecontrast', 'MoleculeBatchID', 'compound', 'batch']],
                                on='uniquecontrast', how='left')
                  .rename(columns={'plate': 'MSPlate'}))
    n_qc = int(df_raw_fbx['MoleculeBatchID'].isna().sum())           # control/QC contrasts: no compound
    df_raw_fbx = df_raw_fbx.dropna(subset=['MoleculeBatchID'])[dfraw_cols]
    n_ctrl = int(df_raw_fbx['compound'].isin(_remove).sum())         # control + contaminant rows
    df_raw_fbx = df_raw_fbx[~df_raw_fbx['compound'].isin(_remove)]

    # --- MS schema (per-compound activity summary; representative = max nr_down) ---
    rms = report.dropna(subset=['srbnumber']).copy()
    s2  = rms['srbnumber'].astype(str).str.split('-', n=2, expand=True)
    rms['compound'] = s2[0] + '-' + s2[1]
    rms = rms[~rms['compound'].isin(_remove)]                        # drop controls + contaminants
    MS_fbx = (rms.sort_values('nr_down', ascending=False).drop_duplicates('compound', keep='first')
              .rename(columns={'nr_down': 'ndown'})[['compound', 'ndown', 'activity']])

    if verbose:
        print(f'> {label}: df_raw_fbx {len(df_raw_fbx):,} rows '
              f'({df_raw_fbx["compound"].nunique():,} compounds, '
              f'{df_raw_fbx["uniquecontrast"].nunique():,} experiments; '
              f'{n_qc:,} QC rows w/o compound + {n_ctrl:,} control/contaminant rows dropped) '
              f'| MS_fbx {len(MS_fbx):,} compounds')
    return df_raw_fbx, MS_fbx


def load_fbx_tranche(tranche_dir, *, control_compounds=(), contaminants=(),
                     drop_plate_substr=('MLN', 'KO', 'Eval'),
                     dfraw_cols=FBX_DFRAW_COLS, ms_cols=FBX_MS_COLS,
                     opener=None, lister=None, verbose=True):
    """
    Format one AdvantEdge / FBX export folder into the ``df_raw`` / ``MS`` schemas
    so it can be ``pd.concat``-ed with the existing datasets. Returns
    ``(df_raw_fbx, MS_fbx)``.

    A tranche folder is named by its export date and holds three CSVs
    (``*_FBX_MEASURE``, ``*_FBX_MSSCORE``, ``*_FBX_REPORT``); only MEASURE and
    REPORT are used. :func:`format_fbx_frames` does the crosswalk.

    The glob tolerates a re-export suffix (``*_FBX_MEASURE_02.csv``); the date is
    taken from the folder name's leading ``YYYYMMDD`` (so ``20260616_2`` parses to
    2026-06-16) while ``origin`` keeps the full folder name to stay distinct.

    :param str tranche_dir: one FBX export folder (named by export date).
    :param control_compounds: control compound ids to drop entirely.
    :param contaminants: contaminant compound ids to drop entirely.
    :param drop_plate_substr: drop any plate whose name contains one of these
        substrings (case-insensitive — e.g. MLN / KO / Eval conditions).
    :param list dfraw_cols: target df_raw column order.
    :param list ms_cols: target MS column order.
    :param opener: optional ``path -> path|file-like`` hook (default: identity, reads local
        paths). Pass ``fn.open_dropbox`` to stream the tranche CSVs over ssh instead.
    :param lister: optional ``(dir, glob) -> [paths]`` hook (default: local ``glob``). Pass
        ``fn.glob_dropbox`` to enumerate the tranche's CSVs on the ssh host.
    :param bool verbose: print aggregate diagnostics (counts) — no per-compound rows.
    :return: ``(df_raw_fbx, MS_fbx)`` in the df_raw / MS schemas.
    """
    import glob as _glob
    date = os.path.basename(tranche_dir.rstrip('/'))                 # folder, e.g. '20260616' or '20260616_2'
    _list = lister or (lambda d, pat: _glob.glob(os.path.join(d, pat)))   # (dir, glob) -> paths
    _open = opener or (lambda p: p)                                  # path -> path or file-like (ssh stream)
    pick = lambda kind: _open(_list(tranche_dir, f'*FBX_{kind}*.csv')[0])
    _cols = ['pg', 'genes', 'uniquecontrast', 'logfc', 'pvalue', 'adjpval', 'significant', 'plate']
    measure = pd.read_csv(pick('MEASURE'),                           # drop the unused 'id' col
                          usecols=lambda c: c in _cols, float_precision='round_trip')
    report  = pd.read_csv(pick('REPORT'))

    _need = [c for c in ('nr_down', 'activity') if c not in report.columns]
    if _need:                                                        # no activity summary -> no MS rows
        print(f'> {date}: SKIPPED — REPORT has no {_need}; '
              f'{report["uniquecontrast"].nunique():,} experiments not loaded')
        return pd.DataFrame(columns=dfraw_cols), pd.DataFrame(columns=ms_cols)

    df_raw_fbx, MS_fbx = format_fbx_frames(
        measure, report, control_compounds=control_compounds, contaminants=contaminants,
        drop_plate_substr=drop_plate_substr, dfraw_cols=dfraw_cols, label=date, verbose=verbose)
    MS_fbx = MS_fbx.assign(origin='MS' + date, date=pd.to_datetime(date[:8]))[ms_cols]
    return df_raw_fbx, MS_fbx


def fbx_dates(px_dates, report=None, cdd=None, verbose=True):
    """
    Date each FBX experiment for :func:`load_fbx_rds`. The Px database has no date, and ``PX_DATES``
    (Px_interface ``build_px_archive``, 2026-10-21) dates only the experiments of the last Dropbox build,
    by their tranche day (the Dropbox export day). With ``cdd``, an experiment that ``PX_DATES`` does not
    date takes the CDD ``Date`` of its (batch, plate) pair (:func:`cdd_pair_value`; the latest day when the
    pair has several). The CDD ``Date`` is a batch date: the CDD upload files give one value to a group of
    plates, so it is neither the screen day nor the export day (2026-05-19 covers the plates of the
    tranches 2026-06-16 to 2026-07-14).

    :param str px_dates: ``PX_DATES`` csv (``uniquecontrast``, ``date``, ``source``); its FBX rows with a date count.
    :param df report: REPORT rows (``uniquecontrast``, ``srbnumber``, ``plate``) of the experiments to date.
    :param df cdd: :func:`cdd_px_sources` frame (``molecule_batch_identifier``, ``plate``, ``date``);
                   None = ``PX_DATES`` only.
    :param bool verbose: print the counts.
    :return: dict ``uniquecontrast`` -> ``'YYYY-MM-DD'``.
    """
    d = pd.read_csv(px_dates, dtype=str)
    d = d[d['source'] == 'FBX'].dropna(subset=['date']).drop_duplicates('uniquecontrast')
    uc2date = dict(zip(d['uniquecontrast'], d['date']))
    if cdd is None:
        return uc2date
    rep = report[~report['uniquecontrast'].isin(uc2date)].drop_duplicates('uniquecontrast')
    found = pd.to_datetime(cdd_pair_value(rep, cdd, 'date', 'max', batch_col='srbnumber', plate_col='plate')).dropna()
    if verbose:
        print(f'> FBX dates: {len(uc2date):,} experiments from PX_DATES + {len(found):,} from the CDD Date readout')
    return uc2date | dict(zip(rep.loc[found.index, 'uniquecontrast'], found.dt.strftime('%Y-%m-%d')))


def load_fbx_rds(host, *, database='postgres', cred_file='~/.px_db_password',
                 ca_bundle='global-bundle.pem', px_dates=None, archive_dir=None, cdd_dates=None,
                 control_compounds=(), contaminants=(),
                 drop_plate_substr=('MLN', 'KO', 'Eval'),
                 dfraw_cols=FBX_DFRAW_COLS, ms_cols=FBX_MS_COLS, verbose=True):
    """
    Read the FBX side from the Px database instead of the Dropbox tranche folders, and return the
    same mapping the folders produce: ``{tranche: (df_raw_fbx, MS_fbx)}``, one entry per
    experiment date. Port of ``Px_interface.DATA.load_rds_fbx`` (2026-10-21), with the MS_ML
    plate-drop and control-removal rules applied by :func:`format_fbx_frames`.

    Rules, as in Px_interface:

    1. A contrast uploaded two times keeps its newest insert (highest ``id``).
    2. On a contrast in both a main and a glues table, the **glues copy wins** — a validation
       export counts as the newer one, as in the tranche folders.
    3. The database has no datestamp, so ``px_dates`` (``PX_DATES``) carries it. MS_ML only: with
       ``cdd_dates``, an experiment that ``px_dates`` does not date takes the CDD batch date of its
       (batch, plate) pair (:func:`fbx_dates`). A contrast with no date is skipped. Each date becomes
       one tranche, named ``YYYYMMDD``.
    4. ``archive_dir`` (``PX_ARCHIVE_DIR``) fills the experiments the database lacks. On a
       contrast in both, the database wins.
    5. Since 2026-12, ``px_fbx_glues_report`` keeps its batch ids in ``molecule_batch_id`` and its genes in
       ``target_``. :func:`fbx_glues_report` gives it the columns of the other REPORT tables, as in Px_interface.

    :param str host: RDS endpoint (config ``RDS_HOST``).
    :param str database: database name (config ``RDS_DATABASE``).
    :param str cred_file: one line ``user:password`` (config ``RDS_CRED_FILE``).
    :param str ca_bundle: Amazon RDS CA bundle (config ``RDS_CA_BUNDLE``).
    :param str px_dates: ``PX_DATES`` csv — ``uniquecontrast``, ``date``, ``source``.
    :param str archive_dir: ``PX_ARCHIVE_DIR`` holding ``fbx_measure.parquet`` / ``fbx_report.parquet``.
    :param df cdd_dates: :func:`cdd_px_sources` frame, to date the experiments that ``px_dates`` does not
                         (config ``PX_DATES_FROM_CDD``). None = ``px_dates`` only, as in Px_interface.
    :param control_compounds: control compound ids to drop entirely.
    :param contaminants: contaminant compound ids to drop entirely.
    :param drop_plate_substr: plate-name substrings to drop (MLN / KO / Eval).
    :param list dfraw_cols: target df_raw column order.
    :param list ms_cols: target MS column order.
    :param bool verbose: print aggregate counts.
    :return: ``{tranche: (df_raw_fbx, MS_fbx)}``, keyed by ``YYYYMMDD``.
    """
    read = functools.partial(rds_table, host=host, database=database,
                             cred_file=cred_file, ca_bundle=ca_bundle)
    # the date of each experiment: PX_DATES, else the CDD batch date of its (batch, plate) pair
    report = None if cdd_dates is None else pd.concat(
        [ensure_fbx_plate(d) for d in (read(table='px_fbx_report'), fbx_glues_report(read(table='px_fbx_glues_report')),
                                       pd.read_parquet(os.path.join(archive_dir, 'fbx_report.parquet')))], ignore_index=True)
    uc2date = fbx_dates(px_dates, report, cdd_dates, verbose=verbose)

    frames = {}
    for kind, key, main, val in (('measure', ['uniquecontrast', 'genes', 'pg'], 'px_fbx_measure', 'px_fbx_glues'),
                                 ('report', ['uniquecontrast'], 'px_fbx_report', 'px_fbx_glues_report')):
        # newest insert per row, inside the dated scope
        m, v = (read(table=t).sort_values('id').drop_duplicates(key, keep='last') for t in (main, val))
        v = fbx_glues_report(v) if kind == 'report' else v
        n_out = len((set(m['uniquecontrast']) | set(v['uniquecontrast'])) - set(uc2date))
        m, v = (d[d['uniquecontrast'].isin(uc2date)] for d in (m, v))

        # the glues copy of a contrast over its main copy; the archive fills what the database lacks
        db = pd.concat([v, m[~m['uniquecontrast'].isin(set(v['uniquecontrast']))]], ignore_index=True)
        arc = pd.read_parquet(os.path.join(archive_dir, f'fbx_{kind}.parquet'))
        arc = arc[arc['uniquecontrast'].isin(uc2date) & ~arc['uniquecontrast'].isin(set(db['uniquecontrast']))]
        frames[kind] = ensure_fbx_plate(pd.concat([db, arc], ignore_index=True))
        if verbose:
            print(f'> RDS {kind}: {db["uniquecontrast"].nunique():,} experiments from the database + '
                  f'{arc["uniquecontrast"].nunique():,} from the archive '
                  f'| {n_out:,} database experiments without a date skipped')

    # one tranche per experiment date, so the caller stacks them as it stacks the folders
    out = {}
    for kind in ('measure', 'report'):
        frames[kind]['_date'] = frames[kind]['uniquecontrast'].map(uc2date)
    for date in sorted(set(frames['measure']['_date'].dropna())):
        tranche = pd.to_datetime(date).strftime('%Y%m%d')
        measure = frames['measure'][frames['measure']['_date'] == date].drop(columns='_date')
        report  = frames['report'][frames['report']['_date'] == date].drop(columns='_date')
        df_raw_fbx, MS_fbx = format_fbx_frames(
            measure, report, control_compounds=control_compounds, contaminants=contaminants,
            drop_plate_substr=drop_plate_substr, dfraw_cols=dfraw_cols,
            label=f'RDS {tranche}', verbose=verbose)
        out[tranche] = (df_raw_fbx,
                        MS_fbx.assign(origin='MS' + tranche, date=pd.to_datetime(tranche))[ms_cols])
    return out


def cdd_vault_df(columns, vault=7108, token_file='~/.cdd_token', page_size=1000):
    """
    Read every molecule of a CDD vault in one walk of ``/vaults/{v}/molecules``. CDD has no server-side
    collection filter, so ``get_library.get_df`` makes this same walk one time per collection; one walk for
    everything is faster and also gives the molecules that are in no collection. One row per (molecule,
    batch); a molecule with no batch gives one row. The columns resolve as in ``get_df``
    (``get_library.ColumnResolver``: top level, batch, ``molecule_fields``, ``batch_fields``; cells are str,
    empty = no value). The name ``collection`` gives the molecule's collection names, joined by ``;`` (empty
    = in no collection). GET requests only; the token stays in the session.

    :param list columns: field names, as in config ``CHEMLIB_COLUMNS``.
    :param int vault: CDD vault id.
    :param str token_file: one-line CDD token file.
    :param int page_size: molecules per request.
    :return: df with ``columns``, one row per batch.
    """
    from get_library import API_BASE, ColumnResolver, load_token, make_session
    from get_protocol_data import _paginate
    s, res = make_session(load_token(token_file)), ColumnResolver(columns)
    mols = tqdm(_paginate(s, f'{API_BASE}/vaults/{vault}/molecules', page_size=page_size), desc='CDD molecules', unit='mol')
    rows = [res.resolve_row(m, b, ';'.join(c['name'] for c in (m.get('collections') or []) if isinstance(c, dict) and c.get('name')))
            for m in mols for b in (m.get('batches') or [None])]
    res.warn_unmatched()   # a name that matches no CDD field gives an empty column and a WARN line, as in get_df
    return pd.DataFrame(rows, columns=columns)


def cdd_px_sources(protocol, vault=7108, token_file='~/.cdd_token'):
    """
    Read the readouts that MS_ML uses from a CDD proteomics protocol (config ``CDD_PX_PROTOCOL``:
    'MSData - Proteomics activities'), one row per protocol row, with the batch and the plate that the row
    describes. GET requests only, through the ``~/CDD_Vault_API`` helpers (``MS_build_ML`` puts them on
    sys.path). The token stays in the session and is never printed.

    :param int protocol: CDD protocol id.
    :param int vault: CDD vault id.
    :param str token_file: one-line CDD token file.
    :return: df with ``molecule_batch_identifier``, ``plate``, ``source`` (upper-cased: SERAC / BMS / EVOTEC),
             ``date`` (a batch date that the upload file gives a group of plates, read from the text
             ``dd.mm.yyyy``; NaT when it is missing), ``ligase`` (upper-cased: FBXO31 / UBR), ``ndown``
             (``Nr. Down``, a number) and ``activity`` (``Cmpd Activity``, the ndown bin label).
    """
    from get_library import load_token, make_session
    from get_protocol_data import protocol_rows, readout_names
    s = make_session(load_token(token_file))
    rid = {name: str(i) for i, name in readout_names(s, vault, protocol).items()}
    cols = {'molecule_batch_identifier': 'Molecule-Batch ID', 'plate': 'MSPlate', 'source': 'Source', 'date': 'Date',
            'ligase': 'Ligase', 'ndown': 'Nr. Down', 'activity': 'Cmpd Activity'}
    out = pd.DataFrame([{k: ((r.get('readouts') or {}).get(rid[n]) or {}).get('value') for k, n in cols.items()}
                        for r in protocol_rows(s, vault, protocol)], columns=list(cols))
    return out.assign(source=out['source'].astype('string').str.strip().str.upper(),
                      date=pd.to_datetime(out['date'], format='%d.%m.%Y', errors='coerce'),
                      ligase=out['ligase'].astype('string').str.strip().str.upper(),
                      ndown=pd.to_numeric(out['ndown'], errors='coerce'))


def cdd_pair_value(exp, cdd, col, agg, batch_col='MoleculeBatchID', plate_col='MSPlate'):
    """
    Give each experiment the CDD ``col`` value of its (batch, plate) pair, as ``agg`` of the CDD rows of
    the pair (:func:`join_sources` for the source, ``'max'`` for the date). When the plate name differs
    from the CDD one, use the Pw plate that the name holds (``DGN_A1_Pw150`` -> ``Pw150``, ``Pw45WT`` ->
    ``Pw45``). An experiment with no pair gets NaN. There is no batch-only fallback: a batch that Evotec
    screened can come back on a Serac plate that CDD does not list yet, and the batch would then give it
    the wrong value.

    :param df exp: one row per experiment, with ``batch_col`` and ``plate_col``.
    :param df cdd: :func:`cdd_px_sources` output.
    :param str col: the CDD column to give: ``source`` or ``date``.
    :param agg: how the CDD rows of one pair combine (a function or a pandas aggregation name).
    :param str batch_col: batch id column (``SRB-XXXXXXX-NNN``).
    :param str plate_col: plate name column.
    :return: Series of values, on the index of ``exp``.
    """
    pair = cdd.groupby(['molecule_batch_identifier', 'plate'])[col].agg(agg)
    find = lambda plates: pd.Series(list(zip(exp[batch_col], plates)), index=exp.index, dtype=object).map(pair)
    return find(exp[plate_col]).fillna(find(exp[plate_col].astype(str).str.extract(r'(Pw\d+)', expand=False)))


def tag_fbx_sources(df_raw, MS, sources, exclude=()):
    """
    Tag one FBX tranche with the CDD source of each experiment (:func:`cdd_pair_value`), and drop the
    ``exclude`` sources (config ``EXCLUDE_SOURCES``) before any per-compound collapse. The exclusion matches
    a whole tag: a joined tag (``BMS+SERAC``) stays, because its experiment is not known to be the excluded
    one. An MS row goes only when every experiment of its compound goes. Its ``source`` joins the sources of
    the experiments that stay, and is NaN when the compound has no experiment in ``df_raw``.

    :param df df_raw: the tranche's rows (``uniquecontrast``, ``compound``, ``MoleculeBatchID``, ``MSPlate``).
    :param df MS: the tranche's per-compound rows (``compound``).
    :param df sources: :func:`cdd_px_sources` output.
    :param exclude: sources to drop, upper-case.
    :return: ``(df_raw, MS)``, both with a ``source`` column.
    """
    exp = df_raw.drop_duplicates('uniquecontrast')
    exp = exp[['uniquecontrast', 'compound']].assign(source=cdd_pair_value(exp, sources, 'source', join_sources))
    keep = exp[~exp['source'].isin(list(exclude))]
    df_raw = df_raw[df_raw['uniquecontrast'].isin(keep['uniquecontrast'])]
    df_raw = df_raw.assign(source=df_raw['uniquecontrast'].map(keep.set_index('uniquecontrast')['source']))
    MS = MS[~MS['compound'].isin(set(exp['compound']) - set(keep['compound']))]
    return df_raw, MS.assign(source=MS['compound'].map(keep.groupby('compound')['source'].agg(join_sources)))


def cdd_ms_rows(cdd, exclude=(), ligases=None, drop_plates=(), drop_plate_substr=()):
    """
    One activity row per compound from the CDD proteomics rows (:func:`cdd_px_sources`), in the MS schema.
    It gives MS the compounds that no FBX tranche holds (config ``MS_FROM_CDD``), and the library its
    ``Nr. Down`` / ``Cmpd Activity`` columns.

    First the rows of the ``exclude`` sources, of a ligase not in ``ligases``, and of the dropped plates go
    (``drop_plates`` by name; ``drop_plate_substr`` by substring, case-insensitive, as
    :func:`format_fbx_frames`). Then each compound keeps one row, by the rules that give a df_raw compound its
    values: its latest batch (:func:`keep_latest_batch_per_compound`), the latest CDD date of that batch, then
    the row with the most proteins down (:func:`ms_from_df_raw`). A missing batch, date or count sorts first,
    so it never wins. ``date`` is the compound's earliest CDD date over the rows that stay (the MS rule: the
    first screen), ``source`` joins their sources (:func:`join_sources`), and ``origin`` is ``'CDD'``.

    :param df cdd: :func:`cdd_px_sources` output.
    :param exclude: sources to drop, upper-case (config ``EXCLUDE_SOURCES``).
    :param ligases: ligases to keep, upper-case (config ``CDD_PX_LIGASES``); None keeps every ligase.
    :param drop_plates: plate names to drop (the noisy plates of the old tranches).
    :param drop_plate_substr: plate-name substrings to drop (config ``DROP_PLATE_SUBSTR``).
    :return: one row per compound, columns ``FBX_MS_COLS`` + ``source``.
    """
    ids = cdd['molecule_batch_identifier'].astype(str).str.strip().str.extract(r'^(SRB-\d+)-?(\d+)?$')
    d, plate = cdd.assign(compound=ids[0], batch=ids[1]), cdd['plate'].astype(str)
    keep = d['compound'].notna() & ~d['source'].isin(list(exclude)) & ~plate.isin(list(drop_plates))
    if ligases is not None:
        keep &= d['ligase'].isin(list(ligases))
    if len(drop_plate_substr):
        keep &= ~plate.str.contains('|'.join(drop_plate_substr), case=False, na=False)
    d = d[keep]
    # latest batch, then its latest CDD date, then the most proteins down
    pick = (d.sort_values(['batch', 'date', 'ndown'], na_position='first')
             .drop_duplicates('compound', keep='last').set_index('compound'))
    g = d.groupby('compound')
    return (pick.assign(origin='CDD', date=g['date'].min(), source=g['source'].agg(join_sources))
            .reset_index()[FBX_MS_COLS + ['source']])


def read_validated_cmp(path):
    """
    Read the curated glue list of Px_interface (config ``VALIDATED_TARGET_FILE``): one row per
    validated gene and compound batch, with the columns ``genes`` and ``Batch Molecule-Batch ID``.
    Strip every cell, upper-case the genes, and add ``compound``, the molecule id of the batch
    (``SRB-XXXXXXX-002`` -> ``SRB-XXXXXXX``; a molecule id stays as it is).

    :param str path: the csv (``~`` allowed).
    :return: df with the file columns + ``compound``, one row per file row.
    """
    return (pd.read_csv(os.path.expanduser(path), dtype=str).apply(lambda s: s.str.strip())
            .assign(genes=lambda x: x['genes'].str.upper(),
                    compound=lambda x: x['Batch Molecule-Batch ID'].str.extract(r'^(\w+-\d+)', expand=False)))


def ms_from_df_raw(MS, df_raw, edges=ACTIVITY_EDGES, labels=ACTIVITY_LABELS, verbose=True):
    """
    Recompute the per-compound activity summary from ``df_raw`` itself, so ``MS`` and ``df_raw``
    always describe the same rows. The delivered values are kept beside the derived ones.

    Per compound, the representative experiment is the ``uniquecontrast`` with the most
    significant-down protein groups (the rule the FBX REPORT uses), ties broken by the contrast
    name so a re-run is deterministic. From that experiment:

    ======================  ====================================================================
    ``ndown``               protein groups with ``significant == 1`` and ``logfc < 0``
    ``activity``            the ``ndown`` bin — reproduces the delivered label for 7,218 of 7,219
    ``ms_score``            ``max(-log10(pvalue) * -logfc)`` over those rows, the canonical formula
    ``uniquecontrast``      the experiment the three numbers come from
    ``MSPlate``             its plate
    ======================  ====================================================================

    The delivered pair moves to ``ndown_src`` / ``activity_src``. A compound with no ``df_raw``
    row keeps its delivered values — 2 compounds of 7,219 on the 2026-10-19 build. A compound
    that ``df_raw`` covers but that has no significant-down row is ``Silent`` with ``ndown`` 0.
    Both get no ``uniquecontrast``, because neither has a representative experiment.

    CAUTION: call this AFTER every row filter (``drop_excluded_dates``, ``drop_cm2rm``), or the
    numbers describe rows the analysis no longer sees.

    A ``pvalue == 0`` is a parse underflow, not a real zero, so it is floored to the smallest
    positive p in ``df_raw`` — the convention the volcano code already uses. CAUTION: the floor
    is a repair, not a fix. Read the exports with ``float_precision='round_trip'`` and rebuild
    with ``DFRAW_OVERWRITE: true`` to get the true values.

    :param df MS: the per-compound table (``compound``, ``ndown``, ``activity``, ...).
    :param df df_raw: the per-(gene, compound, experiment) table, already filtered.
    :param edges: ndown bin edges for ``pd.cut``.
    :param labels: bin labels, in the same order.
    :param bool verbose: print how many compounds changed bin.
    :return: ``MS`` with the derived columns added and the delivered pair renamed.
    """
    hit = df_raw[(df_raw['significant'] == 1) & (df_raw['logfc'] < 0)]
    # floor the underflowed p-values, so -log10 stays finite
    pmin = df_raw.loc[df_raw['pvalue'] > 0, 'pvalue'].min()
    pfix = hit['pvalue'].clip(lower=pmin)
    if verbose and (hit['pvalue'] <= 0).any():
        print(f'> {int((hit["pvalue"] <= 0).sum()):,} significant-down rows have pvalue == 0 '
              f'(parse underflow) — floored at {pmin:.3g}; rebuild with DFRAW_OVERWRITE to repair')
    per = (hit.assign(ms_score=-np.log10(pfix) * -hit['logfc'])
              .groupby(['compound', 'uniquecontrast', 'MSPlate'], dropna=False)
              .agg(ndown=('pg', 'nunique'), ms_score=('ms_score', 'max')).reset_index())
    # the loudest experiment per compound; the contrast name breaks a tie deterministically
    per = (per.sort_values(['ndown', 'uniquecontrast'], ascending=[False, True])
              .drop_duplicates('compound', keep='first'))

    out = MS.rename(columns={'ndown': 'ndown_src', 'activity': 'activity_src'}).merge(per, on='compound', how='left')
    # a compound with no significant-down row is silent, not missing; one with no df_raw row at all keeps its value
    seen = set(df_raw['compound'])
    out['ndown'] = out['ndown'].fillna(out['compound'].isin(seen).map({True: 0.0, False: np.nan}))
    out['ndown'] = out['ndown'].fillna(out['ndown_src'])
    out['activity'] = pd.cut(out['ndown'], edges, labels=labels).astype(str)

    if verbose:
        moved = int((out['activity'] != out['activity_src']).sum())
        gone  = int((~out['compound'].isin(seen)).sum())
        print(f'> MS derived from df_raw: {len(out):,} compounds | {moved:,} change activity bin '
              f'| {gone:,} keep the delivered value (no df_raw row)')
    return out


def plot_activity_rate_by_tranche(MS, date_col='date', activity_col='activity',
                                  silent_label='Silent', colors=None,
                                  annotate=True, ax=None, dpi=150):
    """
    Bar plot of per-tranche MS activity rate = fraction of compounds that are
    ACTIVE (``activity != silent_label``), one bar per screening tranche, ordered
    chronologically by date.

    Expects the unified MS table, one row per compound-tranche, e.g.::

        compound      ndown  origin       activity      date
        SRB-0000385   3.0    MS20260429   Low (2-10)    2026-04-29

    Tranches are grouped by ``date`` (parsed to datetime, sorted ascending). Each
    bar shows the activity rate (%) inside and the compound count ``n`` on top.

    :param df MS: unified MS metadata (compound | ndown | origin | activity | date).
    :param str date_col: tranche-date column (parsed with ``pd.to_datetime``).
    :param str activity_col: categorical activity column; auto-falls back to the
        first column containing 'activity' if ``activity_col`` is absent.
    :param str silent_label: the inactive label (everything else counts as active).
    :param list colors: per-bar colours (extended/truncated to the #tranches).
    :param bool annotate: draw rate-inside + n-on-top labels.
    :param ax: optional matplotlib axes; created if None.
    :param int dpi: figure resolution (only used when ``ax`` is None; default 150).
    :return: ``(ax, summary)`` — axes and a per-tranche DataFrame
        (``date, n, n_active, activity_rate``).
    """
    import matplotlib.pyplot as plt

    df = MS.copy()
    if activity_col not in df.columns:
        activity_col = next((c for c in df.columns if 'activity' in c.lower()),
                            activity_col)
    df[date_col] = pd.to_datetime(df[date_col])

    summary = (df.groupby(date_col)
                 .agg(n=(activity_col, 'size'),
                      n_active=(activity_col, lambda s: int((s != silent_label).sum())))
                 .reset_index()
                 .sort_values(date_col))
    summary['activity_rate'] = summary['n_active'] / summary['n']

    labels = [d.strftime('%Y-%m-%d') for d in summary[date_col]]
    rates  = summary['activity_rate'].values
    ns     = summary['n'].values

    if colors is None:
        colors = ['#ff0051', 'pink', 'lightblue', '#0003fb', 'purple']
    colors = (list(colors) * (len(rates) // len(colors) + 1))[:len(rates)]

    if ax is None:
        _, ax = plt.subplots(dpi=dpi, figsize=(1.6 * len(rates) + 1, 5))
    bars = ax.bar(labels, rates, width=0.8, color=colors, edgecolor='black')

    # clean "nice barplot" aesthetics (despine + light horizontal grid)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('grey')
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color='#EEEEEE')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('activity rate (fraction active)')
    ax.set_title('MS activity rate by tranche')

    if annotate:
        for bar, r, n in zip(bars, rates, ns):
            x = bar.get_x() + bar.get_width() / 2
            ax.text(x, r / 2, f'{r:.1%}', ha='center', va='center', fontsize=9,
                    weight='bold', color='black',
                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
            ax.text(x, r + 0.015, f'n={n:,}', ha='center', va='bottom',
                    fontsize=8, color='#333')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    return ax, summary


def plot_activity_composition_over_time(
        MS, date_col='date', activity_col='activity',
        cats=('Silent', 'Single (1)', 'Low (2-10)', 'Medium (11-25)', 'High (>25)'),
        colors=None,
        silent_label='Silent', show_rate_line=True, show_silent_line=False,
        show_count_line=False, count_color='#2b2b2b', cumulative=False,
        date_format='%Y-%m-%d', figsize=None, dpi=150, ax=None):
    """
    100%-stacked area of MS activity-category composition across screening tranches
    (x = tranche date) — the "shift toward signal" view. Right-axis labels = the
    categories; each x-tick shows the date with the compound count ``n=`` beneath;
    an optional bold line tracks the activity rate (non-silent share).

    With ``cumulative=True`` each column is the composition of **everything screened
    up to** that date (running counts, then normalised) rather than that tranche
    alone — the library-to-date view, matching
    :func:`plot_activity_area_absolute`'s cumulative stack but normalised to 100%.
    The rate line then tracks the cumulative non-silent share, which moves far more
    slowly than the per-tranche rate once the library is large.

    Expects the unified MS table, one row per compound-tranche::

        compound      ndown  origin       activity      date
        SRB-0000385   3.0    MS20260429   Low (2-10)    2026-04-29

    :param df MS: unified MS metadata.
    :param str date_col: tranche-date column (parsed with ``pd.to_datetime``).
    :param str activity_col: categorical activity column; auto-falls back to the
        first column containing 'activity'.
    :param cats: category order, BOTTOM → TOP of the stack.
    :param colors: per-category fill colours — a list (positional, same order as
        ``cats``, recycled if shorter) OR a dict ``{category: colour}``. ``None``
        (default) keeps the built-in earth-tone palette.
    :param str silent_label: inactive label (used for the activity-rate line).
    :param bool show_rate_line: overlay the non-silent activity-rate line.
    :param bool show_silent_line: trace a discreet white line along the **top of
        the silent band** and label each point with the silent share — the same
        information as the activity-rate line, read off the stack itself
        (mirrors :func:`plot_activity_area_absolute`).
    :param bool show_count_line: overlay the compound count (cumulative if
        ``cumulative``) on a right-hand count axis, labelled at each point. The
        right axis then carries the counts instead of the category names — those
        are already in the legend.
    :param str count_color: colour of the compound-count line / right axis.
    :param bool cumulative: compose from the running totals up to each date
        (library-to-date) instead of per-tranche counts.
    :param str date_format: strftime format for the x-tick dates (e.g. ``'%Y-%m'``
        when the tranches have been grouped by month).
    :param tuple figsize: ``(width, height)`` in inches; ``None`` (default) scales
        the width with the number of tranches. Only used when ``ax`` is None.
    :param int dpi: figure resolution (only used when ``ax`` is None; default 150).
    :param ax: optional matplotlib axes.
    :return: ``(ax, summary)`` — axes and a per-tranche DataFrame indexed by date
        with an ``n`` column (cumulative if set) and one share column per category.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    _DEFAULT_COLORS = ('#d8cdbf', '#c9b79a', '#88a06a', '#d99a3a', '#b8412f')
    cats = list(cats)
    if colors is None:
        colors = list(_DEFAULT_COLORS)
    elif isinstance(colors, dict):
        colors = [colors.get(c, '#cccccc') for c in cats]      # map by category; grey fallback
    else:
        colors = list(colors)
    colors = [colors[i % len(colors)] for i in range(len(cats))]   # match length / recycle

    df = MS.copy()
    if activity_col not in df.columns:
        activity_col = next((c for c in df.columns if 'activity' in c.lower()),
                            activity_col)
    df[date_col] = pd.to_datetime(df[date_col])

    grp    = df.groupby(date_col)
    dates  = sorted(grp.groups)
    counts = np.zeros((len(cats), len(dates)))
    for j, d in enumerate(dates):
        vc = grp.get_group(d)[activity_col].value_counts()
        counts[:, j] = [vc.get(c, 0) for c in cats]
    if cumulative:
        counts = counts.cumsum(axis=1)          # composition of everything screened up to each date
    ns = counts.sum(axis=0)                     # per-column total (cumulative if set)
    shares = np.divide(counts, ns, out=np.zeros_like(counts), where=ns > 0)
    x = np.arange(len(dates))                   # even spacing, as in plot_activity_area_absolute

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (1.8 * len(dates) + 3, 5.5), dpi=dpi)
    ax.stackplot(x, shares, colors=colors, labels=cats,
                 edgecolor='white', linewidth=0.6)

    if show_rate_line:
        rate = 1 - shares[cats.index(silent_label)]
        ax.plot(x, rate, color='#5b2a86', lw=3.5, marker='o', ms=5,
                label='activity rate (non-silent)')
        for j in range(len(dates)):                             # label each dot, below it
            # nudge the end labels inward so they don't spill past the axes
            _ha, _dx = ('left', 4) if j == 0 else ('right', -4) if j == len(dates) - 1 else ('center', 0)
            ax.annotate(f'{rate[j]:.0%}', (x[j], rate[j]),
                        textcoords='offset points', xytext=(_dx, -9), va='top',
                        ha=_ha, fontsize=9, fontweight='bold',
                        color='#5b2a86', zorder=8,
                        path_effects=[pe.withStroke(linewidth=3, foreground='white')])

    # discreet white boundary on top of the silent band, labelled with the silent share
    if show_silent_line:
        silent_top = shares[:cats.index(silent_label) + 1].sum(axis=0)
        ax.plot(x, silent_top, color='white', lw=1.5, alpha=0.9, zorder=6)
        for j in range(len(dates)):
            # nudge the end labels inward so they don't spill past the axes
            _ha, _dx = ('left', 4) if j == 0 else ('right', -4) if j == len(dates) - 1 else ('center', 0)
            ax.annotate(f'{silent_top[j]:.0%} silent', (x[j], silent_top[j]),
                        textcoords='offset points', xytext=(_dx, 5), va='bottom', ha=_ha,
                        fontsize=8, color='white', zorder=7,
                        path_effects=[pe.withStroke(linewidth=2, foreground=(0, 0, 0, 0.35))])

    ax.set_ylim(0, 1); ax.set_xlim(x[0], x[-1])
    ax.set_yticks(np.arange(0, 1.001, .2))
    ax.set_yticklabels([f'{v:.0%}' for v in np.arange(0, 1.001, .2)])
    ax.set_ylabel('share'); ax.set_xlabel('MS tranche')
    ax.set_xticks(x)
    # the count line already carries n at each point — don't repeat it under the date
    ax.set_xticklabels([f'{pd.Timestamp(d):{date_format}}' if show_count_line
                        else f'{pd.Timestamp(d):{date_format}}\nn={int(n):,}'
                        for d, n in zip(dates, ns)])
    ax.set_title('MS activity composition of the library screened to date' if cumulative
                 else 'A shift toward signal — MS activity composition over tranches',
                 fontsize=13)

    if show_count_line:
        # compound count on the right axis — shares stay 100%-normalised on the left
        axc = ax.twinx()
        axc.plot(x, ns, color=count_color, lw=2, marker='o', ms=4, zorder=7,
                 label='compounds (n)')
        axc.set_ylim(0, ns.max() * 1.15); axc.set_xlim(ax.get_xlim())
        for j in range(len(dates)):
            # nudge the end labels inward so they don't spill past the axes
            _ha, _dx = ('left', 4) if j == 0 else ('right', -4) if j == len(dates) - 1 else ('center', 0)
            # below the curve: above collides with the silent-line labels early on
            axc.annotate(f'{int(ns[j]):,}', (x[j], ns[j]),
                         textcoords='offset points', xytext=(_dx, -8), va='top', ha=_ha,
                         fontsize=9, fontweight='bold', color=count_color, zorder=8,
                         path_effects=[pe.withStroke(linewidth=3, foreground='white')])
        axc.set_ylabel('compounds (cumulative n)' if cumulative else 'compounds (n)',
                       color=count_color)
        axc.tick_params(axis='y', colors=count_color, length=0)
    else:
        # right-axis category labels at each band's mid-height in the LAST tranche
        last = shares[:, -1]; mids = np.cumsum(last) - last / 2
        axr = ax.twinx(); axr.set_ylim(0, 1); axr.set_yticks(mids)
        axr.set_yticklabels([c.upper() for c in cats]); axr.tick_params(length=0)

    handles, labels = ax.get_legend_handles_labels()
    if show_count_line:   # lives on the twin axis, so add it to the legend by hand
        from matplotlib.lines import Line2D
        handles.append(Line2D([0], [0], color=count_color, lw=2, marker='o', ms=4))
        labels.append('compounds (cumulative n)' if cumulative else 'compounds (n)')
    ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.28, 1.0),
              frameon=False, fontsize=8)

    summary = pd.DataFrame(shares.T, index=[pd.Timestamp(d) for d in dates], columns=cats)
    summary.insert(0, 'n', ns); summary.index.name = date_col
    return ax, summary


def plot_activity_composition_bars(
        MS, date_col='date', activity_col='activity',
        cats=('Silent', 'Single (1)', 'Low (2-10)', 'Medium (11-25)', 'High (>25)'),
        colors=None, silent_label='Silent', group_col=None, order=None, normalize=False,
        show_silent=True, log_size=False, bracket=None,
        annotate=True, min_pct_label=3.0, min_label_h_frac=0.03,
        show_n=True, width=0.8, dpi=150, ax=None):
    """
    Stacked **vertical bars** of MS activity composition, one bar per screening
    tranche. Unlike :func:`plot_activity_composition_over_time` (which normalises
    every tranche to 100 % and hides how many compounds each holds), here the
    **bar height is the compound count** ``n`` — so the absolute scale is visible
    — while each activity segment is annotated with its **within-tranche
    proportion** (per-segment counts live in the returned ``summary``). Same
    categories / colour palette as the area view.

    With ``group_col`` the bars are one per value of that column (library flavour,
    cohort, ...) instead of one per tranche date, in ``order`` if given. With
    ``normalize=True`` every bar is scaled to 100 %, so the y-axis carries the
    within-bar share and the silent/active split compares across bars of very
    different size; the count then moves to the ``n=`` label above each bar.
    ``show_silent=False`` leaves the silent band out of the stack but keeps the
    shares over **all** compounds, so the bar height becomes the activity rate
    itself and the segments add up to it.

    Expects the unified MS table, one row per compound-tranche::

        compound      ndown  origin       activity      date
        SRB-0000385   3.0    MS20260429   Low (2-10)    2026-04-29

    :param df MS: unified MS metadata.
    :param str date_col: tranche-date column (parsed with ``pd.to_datetime``).
    :param str activity_col: categorical activity column; auto-falls back to the
        first column containing 'activity'.
    :param cats: category order, BOTTOM → TOP of each bar.
    :param colors: per-category colours — a positional list (same order as
        ``cats``, recycled if shorter) OR a dict ``{category: colour}``. ``None``
        keeps the built-in palette (shared with the area view).
    :param str silent_label: inactive label (only used to label the activity rate).
    :param str group_col: group the bars on this column instead of ``date_col``.
    :param list order: bar order, as values of the grouping column; ``None`` sorts them.
    :param bool normalize: scale every bar to 100 % (y-axis = share) instead of count.
    :param bool show_silent: draw the silent band. ``False`` makes the bar height the
        non-silent share (or count); the shares still divide by every compound.
    :param bool annotate: write each segment's proportion (%) inside it.
    :param float min_pct_label: skip the in-segment label below this share (%) to
        avoid clutter on thin slices.
    :param float min_label_h_frac: also skip a label when its segment is shorter
        than this fraction of the y-axis — i.e. too thin to fit text without
        overlapping (small tranches); those counts stay in ``summary``.
    :param bool show_n: print the non-silent activity rate + ``n=`` atop each bar.
    :param bool log_size: bar height = log10 of the bar's compound count, on a **linear**
        axis whose ticks read as sizes (1, 10, 100, ...), and the segments split that height
        by their share — so library size compares across bars while every segment keeps its
        within-bar proportion. A true log axis is not used because it distorts stacked
        segments. Takes precedence over ``normalize``; meant with ``show_silent=True``,
        so the segments add up to the full bar.
    :param tuple bracket: adjacent categories to group beside each bar, e.g.
        ``('Single (1)', 'Low (2-10)')``. A bracket spans their segments and points to their
        combined share of the bar, so it reads as the sum of their in-bar labels. The
        categories must sit next to each other in ``cats``. None draws no bracket.
    :param float width: bar width in x units, where 1.0 = bars touching (default 0.8).
        Lower it for thin bars with wide gaps.
    :param int dpi: figure resolution (only used when ``ax`` is None; default 150).
    :param ax: optional matplotlib axes.
    :return: ``(ax, summary)`` — axes and a per-bar DataFrame indexed by the group
        value with an ``n`` column and one **count** column per category.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    _DEFAULT_COLORS = ('#d8cdbf', '#c9b79a', '#88a06a', '#d99a3a', '#b8412f')
    cats = list(cats)
    if colors is None:
        colors = list(_DEFAULT_COLORS)
    elif isinstance(colors, dict):
        colors = [colors.get(c, '#cccccc') for c in cats]      # map by category; grey fallback
    else:
        colors = list(colors)
    colors = [colors[i % len(colors)] for i in range(len(cats))]   # match length / recycle

    df = MS.copy()
    if activity_col not in df.columns:
        activity_col = next((c for c in df.columns if 'activity' in c.lower()),
                            activity_col)
    if group_col is None:
        group_col = date_col
        df[group_col] = pd.to_datetime(df[group_col])

    grp  = df.groupby(group_col)
    keys = [k for k in order if k in grp.groups] if order else sorted(grp.groups)
    ns   = np.array([len(grp.get_group(k)) for k in keys])
    counts = np.zeros((len(cats), len(keys)))
    for j, k in enumerate(keys):
        vc = grp.get_group(k)[activity_col].value_counts()
        counts[:, j] = [vc.get(c, 0) for c in cats]
    # within-bar shares (column-normalised counts) — for the in-bar labels
    col_tot = counts.sum(axis=0)
    shares  = np.divide(counts, col_tot, out=np.zeros_like(counts),
                        where=col_tot > 0)
    heights = (shares * np.log10(ns) if log_size else          # bar height: log10 n, % of the bar, or n
               shares * 100 if normalize else counts)

    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 * len(keys) + 3, 5.5), dpi=dpi)
    x = np.arange(len(keys))
    drawn = [i for i, c in enumerate(cats) if show_silent or c != silent_label]
    y_top = heights[drawn].sum(axis=0).max() * 1.12            # axis top; sets the fit threshold
    bottom = np.zeros(len(keys))
    seg = {}                                                   # category -> (bottom, top) of its segment
    for i, c in enumerate(cats):
        if not show_silent and c == silent_label:
            continue
        seg[c] = (bottom.copy(), bottom + heights[i])
        ax.bar(x, heights[i], bottom=bottom, color=colors[i], label=c,
               edgecolor='white', linewidth=0.6, width=width)
        if annotate:
            for j in range(len(keys)):
                # label only slices that clear the share floor AND are tall enough to fit text
                if (shares[i, j] * 100 >= min_pct_label
                        and heights[i, j] >= min_label_h_frac * y_top):
                    ax.text(x[j], bottom[j] + heights[i, j] / 2,
                            f'{shares[i, j]:.0%}',
                            ha='center', va='center', fontsize=8, color='black',
                            path_effects=[pe.withStroke(linewidth=2, foreground='white')])
        bottom += heights[i]

    if show_n:
        rate = 1 - shares[cats.index(silent_label)]            # non-silent share per bar
        for j in range(len(keys)):
            ax.text(x[j], bottom[j], f'{rate[j]:.0%} active\nn={ns[j]:,}',
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    if bracket:
        lo, hi = seg[bracket[0]][0], seg[bracket[-1]][1]
        share = shares[[cats.index(c) for c in bracket]].sum(axis=0)
        e = x + width / 2                                      # right edge of each bar
        for j in range(len(keys)):
            mid = (lo[j] + hi[j]) / 2
            ax.plot([e[j] + 0.02, e[j] + 0.06, e[j] + 0.06, e[j] + 0.02], [hi[j], hi[j], lo[j], lo[j]],
                    color='#2F2F2F', lw=0.9)
            ax.plot([e[j] + 0.06, e[j] + 0.10], [mid, mid], color='#2F2F2F', lw=0.9)
            ax.text(e[j] + 0.11, mid, f'{share[j]:.0%}', ha='left', va='center', fontsize=8)
        ax.set_xlim(x[0] - width / 2 - 0.3, x[-1] + width / 2 + 0.45)

    is_date  = group_col == date_col
    y_name   = ('% active (non-silent)' if not show_silent else '% of compounds') if normalize else \
               ('active compounds (n)' if not show_silent else 'compounds (n)')
    bar_name = ('active share' if not show_silent else 'share of compounds') if normalize else \
               ('active count' if not show_silent else 'compound count')
    if log_size:
        y_name, bar_name = 'compounds (log scale)', 'log10 library size'
        top = int(np.ceil(y_top))
        ax.set_yticks(range(top + 1), [f'{10 ** k:,}' for k in range(top + 1)])
        ax.set_yticks([np.log10(m * 10 ** k) for k in range(top) for m in range(2, 10)], minor=True)
    ax.set_ylim(0, y_top)
    ax.set_ylabel(y_name)
    ax.set_xlabel('MS tranche' if is_date else group_col)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{pd.Timestamp(k):%Y-%m-%d}' if is_date else str(k) for k in keys])
    ax.set_title(f'MS activity composition by {"tranche" if is_date else group_col}'
                 f' — bar height = {bar_name}', fontsize=13)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    # legend top→bottom = stack top→bottom (High first), so it reads like the bars
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc='upper left', bbox_to_anchor=(1.02, 1.0),
              frameon=False, fontsize=8)

    summary = pd.DataFrame(counts.T.astype(int), index=keys, columns=cats)
    summary.insert(0, 'n', ns); summary.index.name = group_col
    return ax, summary

def tanimoto_distance_matrix(bits, dtype=np.float32):
    """
    Pairwise Tanimoto (Jaccard) distance between binary rows, by matrix product.

    Vectorised sibling of ``Rdkit_tools.get_RDKiTTanimoto_distance_matrix``, which
    calls a Python function once per pair: measured 2026-10-28, that one needs about
    55 minutes on 5,200 x 11,050 bits where this needs under a minute, for the same
    numbers. Use it on Morgan bits, on a binary protein profile, on any 0/1 matrix.

    An all-zero row shares nothing with anything, so it lands at distance 1 from every
    other row. Drop those rows before an embedding — they carry no information and they
    pull the layout.

    :param bits: compounds x features, 0/1, as an array or a DataFrame.
    :param dtype: accumulation dtype. float32 halves the memory; float64 is exact.
    :return: ``(n, n)`` ndarray of distances in [0, 1], zero on the diagonal.
    """
    b = np.asarray(bits, dtype=dtype)
    inter = b @ b.T
    rs = b.sum(1)
    d = np.clip(1.0 - inter / np.maximum(rs[:, None] + rs[None, :] - inter, 1e-9), 0.0, 1.0)
    np.fill_diagonal(d, 0.0)
    return d


def binary_svd_embedding(bits, n_components=30, random_state=0):
    """
    Dense, graded features for sparse 0/1 profiles: TF-IDF weighting, truncated SVD,
    then L2 normalisation — the latent-semantic recipe from text mining, applied to
    compound x protein hit matrices.

    Why: on sparse bits, Tanimoto is degenerate — most pairs share nothing and sit at
    exactly 1 — so a t-SNE on it keeps the input neighbourhoods poorly. Measured
    2026-10-29 on 692 Single+Low compounds x 8,324 proteins: trustworthiness 0.71 on
    Tanimoto against 0.97 here, at the same flavour kNN purity. TF-IDF also stops a
    protein that every compound hits from dominating every similarity, and SVD lets two
    compounds hitting *different* proteins that are often co-hit end up close.

    A row whose proteins nobody else hits projects to almost nothing and lands far from
    everything; drop those rows first (see :func:`tanimoto_distance_matrix`).

    :param bits: compounds x features, 0/1, as an array or a DataFrame.
    :param int n_components: SVD dimensions kept.
    :param int random_state: SVD seed, so the features are reproducible.
    :return: ``(n, n_components)`` ndarray with unit-length rows, for a cosine metric.
    """
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    tfidf = TfidfTransformer().fit_transform(np.asarray(bits, dtype=np.float32))
    return normalize(TruncatedSVD(n_components, random_state=random_state).fit_transform(tfidf))


def label_points_vertical(ax, x, y, labels, curve_x=None, curve_y=None, avoid=(), first=0.08, rows=20,
                          gap=0.3, slides=(0, -0.25, -0.45), min_room=0.25, text_kw=None, line_kw=None):
    """
    Name points with labels joined by vertical lines, as on a timeline: each label sits above or
    below its point and the line from the point to the label stays vertical.

    The labels are placed in x order. Each label takes the shortest line that gives a free slot.
    At each line length it tries both sides. The first side alternates from one label to the next,
    unless one side has less than `min_room` of the axes height: then the other side goes first.
    It also tries
    each offset in `slides`: the label centred on its line, or slid left so the line meets it
    off-centre. A slot is free when the label stays inside the axes, covers no placed label, no
    curve point and no `avoid` artist, its line crosses no placed label, and no placed line crosses
    it. Among the free slots of that length, it takes the one whose box covers the fewest x of the
    points still to place, because their lines will need that column. When no length gives a free
    slot, the label takes the slot with the fewest conflicts. A label near the left or right edge
    moves sideways to stay inside the axes; its line stays at the x of the point.

    Call it last, after everything that sets the axis limits: it fixes the limits as they are.

    :param ax: the Axes.
    :param x: x of the points to name, data units (numbers, or dates on a date axis).
    :param y: y of the points to name, data units.
    :param labels: one string per point.
    :param curve_x: x of the points the labels must not cover (e.g. a curve), data units.
    :param curve_y: y of those points.
    :param avoid: artists (e.g. a Text) whose boxes the labels must not cover.
    :param float first: the shortest line, as a fraction of the axes height.
    :param int rows: how many line lengths to try on each side.
    :param float gap: free space between stacked labels, as a fraction of the label height.
    :param float min_room: below this fraction of the axes height, a side is never tried first.
    :param tuple slides: label offsets to try, as fractions of the label width (0 = centred,
                         -0.45 = the line meets the label near its right end).
    :param dict text_kw: ``ax.text`` keywords (fontsize, color, fontweight, ...).
    :param dict line_kw: ``ax.vlines`` keywords (color, lw, ...).
    :return: (texts, lines): the Text artists in x order and the LineCollection.
    """
    ax.set(xlim=ax.get_xlim(), ylim=ax.get_ylim())
    r = ax.figure.canvas.get_renderer()
    to_px, to_data = ax.transData, ax.transData.inverted()
    A = ax.get_window_extent(r)
    xy = lambda a, b: np.c_[np.asarray(ax.convert_xunits(np.asarray(a)), float), np.asarray(ax.convert_yunits(np.asarray(b)), float)]
    P = to_px.transform(xy(x, y))
    C = to_px.transform(xy(curve_x, curve_y)) if curve_x is not None else np.empty((0, 2))
    obst = [(b.x0, b.x1, b.y0, b.y1) for b in (a.get_window_extent(r) for a in avoid)]
    texts = [ax.text(0, 0, str(s), ha='center', va='center', **(text_kw or {})) for s in labels]
    size = [(b.width, b.height) for b in (t.get_window_extent(r) for t in texts)]
    placed, segs = [], []   # label boxes (x0, x1, y0, y1) and lines (x, ya, yb), display px

    def conflicts(box, seg):
        x0, x1, y0, y1 = box
        n = 10 * (x0 < A.x0 + 2 or x1 > A.x1 - 2 or y0 < A.y0 + 2 or y1 > A.y1 - 2)
        n += sum(x0 < b1 and x1 > b0 and y0 < c1 and y1 > c0 for b0, b1, c0, c1 in placed + obst)
        n += int(((C[:, 0] > x0) & (C[:, 0] < x1) & (C[:, 1] > y0) & (C[:, 1] < y1)).any())
        n += sum(b0 < seg[0] < b1 and min(seg[1:]) < c1 and max(seg[1:]) > c0 for b0, b1, c0, c1 in placed)
        n += sum(x0 < sx < x1 and min(sa, sb) < y1 and max(sa, sb) > y0 for sx, sa, sb in segs)
        return n

    order = np.argsort(P[:, 0], kind='stable')
    for i, k in enumerate(order):
        (px, py), (w, h) = P[k], size[k]
        later, best = P[order[i + 1:], 0], None
        up, down = A.y1 - py > min_room * A.height, py - A.y0 > min_room * A.height
        sides = (1, -1) if (up and (i % 2 or not down)) else (-1, 1)
        for j in range(rows):
            for s in sides:
                for f in slides:
                    cx = min(max(px + f * w, A.x0 + w / 2 + 3), A.x1 - w / 2 - 3)
                    edge = py + s * (first * A.height + j * h * (1 + gap))
                    box = (cx - w / 2, cx + w / 2) + ((edge, edge + h) if s > 0 else (edge - h, edge))
                    n = 10 * conflicts(box, (px, py, edge)) + ((later > box[0]) & (later < box[1])).sum()
                    best = (n, s, edge, box, cx) if best is None or n < best[0] else best
                    if n == 0:
                        break
                if best[0] == 0:
                    break
            if best[0] == 0:
                break
        _, s, edge, box, cx = best
        placed.append(box)
        segs.append((px, py, edge))
        texts[k].set_position(to_data.transform((cx, edge)))
        texts[k].set_verticalalignment('bottom' if s > 0 else 'top')
    seg_data = [to_data.transform([(sx, sa), (sx, sb)]) for sx, sa, sb in segs]
    lines = ax.vlines([a[0, 0] for a in seg_data], [a[0, 1] for a in seg_data], [a[1, 1] for a in seg_data],
                      **(line_kw or {}))
    return [texts[k] for k in order], lines


def plot_set_intersections(sets, order=None, min_size=1, max_patterns=25, sort='size',
                           names=0, rank=None, highlight=(), highlight_color='#E65D32',
                           bar_color='#0EA5CE', total_color='#A6C8E4', dot_color='#2F2F2F',
                           empty_color='#E3E0DA', dpi=150):
    """
    UpSet view of how several sets overlap — the readable replacement for a Venn
    diagram once there are more than three sets. A 4-set Venn needs ellipses and a
    5-set one has 31 regions; here every combination is one column, so the plot
    stays legible for any number of sets.

    Three panels share their axes:

    * **top right** — one bar per membership *pattern*, its height the number of
      members carrying exactly that pattern. A degree-1 pattern is "unique to this
      set"; the full-degree pattern is "shared by all". With ``names`` the bar gives
      way to the member names themselves, best ranked first, the pattern size printed
      above them.
    * **bottom right** — the dot matrix naming each pattern: a filled dot for every
      set in it, joined by a line.
    * **bottom left** — one horizontal bar per set, its total size.

    Patterns nobody carries are never drawn, which is what keeps the figure small:
    5 sets allow 31 patterns, but real data usually fills far fewer.

    :param dict sets: ``{set name: iterable of members}``.
    :param list order: set order, top to bottom; default the order of ``sets``.
    :param int min_size: drop a pattern carried by fewer members than this.
    :param int max_patterns: keep at most this many patterns after the sort.
    :param str sort: ``'size'`` — biggest pattern first; ``'degree'`` — the unique-to-one
        patterns first, then the pairs, and so on.
    :param int names: print this many member names per pattern instead of drawing a
        bar. 0 keeps the bars. The pattern size still prints above each column, so a
        pattern of 641 members shows its top ``names`` and the figure 641.
    :param rank: members in priority order, best first — it orders the names inside
        every pattern and the ``members`` column. Members it omits come last,
        alphabetically. None ranks alphabetically.
    :param highlight: members drawn in ``highlight_color`` and in bold, e.g. a hot-target list.
    :param str highlight_color: colour of a highlighted name.
    :param str bar_color: intersection bar colour.
    :param str total_color: per-set total bar colour.
    :param str dot_color: colour of a dot inside the pattern.
    :param str empty_color: colour of a dot outside it.
    :param int dpi: figure resolution.
    :return: ``(fig, summary)`` — the figure and a DataFrame with one row per drawn
        pattern: ``pattern``, ``degree``, ``size``, and the ``members`` themselves
        as a ``;``-joined string in ``rank`` order. Rows the ``min_size`` / ``max_patterns`` cut
        removed are absent, so ``summary['size'].sum()`` can fall short of the union.
    """
    import matplotlib.pyplot as plt
    keys = list(order) if order is not None else list(sets)
    memb = {k: set(sets[k]) for k in keys}

    # membership pattern of every member of the union
    pat = {}
    for m in sorted(set().union(*memb.values()) if memb else []):
        pat.setdefault(tuple(k for k in keys if m in memb[k]), []).append(m)
    pos = {m: i for i, m in enumerate(rank if rank is not None else [])}
    items = [(p, sorted(g, key=lambda m: (pos.get(m, len(pos)), m)))
             for p, g in pat.items() if len(g) >= min_size]
    items.sort(key=(lambda x: (-len(x[1]), len(x[0]))) if sort == 'size' else
                   (lambda x: (len(x[0]), -len(x[1]))))
    items = items[:max_patterns]
    summary = pd.DataFrame([{'pattern': ' & '.join(p), 'degree': len(p),
                             'size': len(g), 'members': ';'.join(g)} for p, g in items])

    n_pat, n_set = len(items), len(keys)
    h_top, h_bot = (0.17 * names + 0.9) if names else 3.0, 0.34 * n_set + 1.2
    fig = plt.figure(figsize=(max(6.0, (0.58 if names else 0.46) * n_pat + 3.2), h_top + h_bot),
                     dpi=dpi, layout='constrained')
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0.01)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 3.4], height_ratios=[h_top, h_bot])
    ax_bar = fig.add_subplot(gs[0, 1])
    ax_dot = fig.add_subplot(gs[1, 1], sharex=ax_bar)
    ax_tot = fig.add_subplot(gs[1, 0], sharey=ax_dot)
    fig.add_subplot(gs[0, 0]).axis('off')

    # top right — the members of each pattern, or how many carry it
    x, sizes = np.arange(n_pat), summary['size'].to_numpy()
    if names:
        hi = set(highlight)
        for j, (_, g) in enumerate(items):
            ax_bar.text(j, names + 0.5, f'{len(g):,}', ha='center', va='bottom',
                        fontsize=8, color=bar_color, fontweight='bold')
            for r, m in enumerate(g[:names]):
                ax_bar.text(j, names - 1 - r, m, ha='center', va='center', fontsize=7,
                            color=highlight_color if m in hi else dot_color,
                            fontweight='bold' if m in hi else 'normal')
        ax_bar.set_ylabel(f'top {names} members')
        ax_bar.set_ylim(-0.6, names + 1.6)
        ax_bar.set_yticks([])
    else:
        ax_bar.bar(x, sizes, color=bar_color, width=0.62)
        for xi, v in zip(x, sizes):
            ax_bar.text(xi, v + sizes.max() * 0.02, f'{v:,}', ha='center', va='bottom', fontsize=8)
        ax_bar.set_ylabel('members in the pattern')
        ax_bar.set_ylim(0, sizes.max() * 1.16 if n_pat else 1)
        ax_bar.grid(axis='y', color=empty_color, lw=0.6)
        ax_bar.set_axisbelow(True)
    ax_bar.set_xlim(-0.6, n_pat - 0.4)
    ax_bar.tick_params(bottom=False, labelbottom=False)

    # bottom right — which sets each pattern is made of
    y = np.arange(n_set)[::-1]
    sel = np.array([[k in p for p, _ in items] for k in keys], dtype=bool).reshape(n_set, n_pat)
    for i in range(n_set):
        ax_dot.scatter(x, np.full(n_pat, y[i]), s=78, zorder=2,
                       color=np.where(sel[i], dot_color, empty_color))
    for j in range(n_pat):
        on = y[sel[:, j]]
        if len(on) > 1:
            ax_dot.plot([j, j], [on.min(), on.max()], color=dot_color, lw=1.8, zorder=1)
    ax_dot.set_yticks(y, keys, fontsize=9)
    ax_dot.set_ylim(-0.6, n_set - 0.4)
    ax_dot.set_xlim(-0.6, n_pat - 0.4)
    ax_dot.tick_params(bottom=False, labelbottom=False, left=False)

    # bottom left — how big each set is on its own
    ax_tot.barh(y, [len(memb[k]) for k in keys], color=total_color, height=0.5)
    ax_tot.set_xlabel('set size')
    ax_tot.invert_xaxis()
    ax_tot.tick_params(left=False, labelleft=False)
    ax_tot.grid(axis='x', color=empty_color, lw=0.6)
    ax_tot.set_axisbelow(True)

    for a in (ax_bar, ax_dot, ax_tot):
        for s in a.spines.values():
            s.set_visible(False)
    return fig, summary


def plot_activity_area_absolute(
        MS, date_col='date', activity_col='activity',
        cats=('Silent', 'Single (1)', 'Low (2-10)', 'Medium (11-25)', 'High (>25)'),
        colors=None, cumulative=True, annotate_total=True,
        show_rate_line=True, show_silent_line=False,
        silent_label='Silent', rate_color='#1d3557',
        date_format='%Y-%m-%d', figsize=None, dpi=150, ax=None):
    """
    **Absolute** (count, not 100%-normalised) stacked area of MS activity
    composition across tranches — the "growing library" view. With
    ``cumulative=True`` (default) each band is the running count of compounds
    screened up to a tranche, so the stack grows monotonically; a dotted
    **TOTAL** boundary with a marker per tranche traces the height and the total
    is annotated at the first and last tranche. Each x-tick shows the date with
    that tranche's compound count ``n=`` beneath. Styled after the editorial
    template (cream ground, earth palette, horizontal gridlines, bottom legend
    with a dotted TOTAL swatch).

    Expects the unified MS table, one row per compound-tranche (see
    :func:`plot_activity_composition_over_time`). With the upstream
    ``collapse_ms_latest_measurement`` each compound sits in its first-seen
    tranche, so the cumulative curve is the library size over time.

    :param df MS: unified MS metadata.
    :param str date_col: tranche-date column (parsed with ``pd.to_datetime``).
    :param str activity_col: categorical activity column; auto-falls back to the
        first column containing 'activity'.
    :param cats: category order, BOTTOM → TOP of the stack.
    :param colors: per-category colours — positional list OR ``{category: colour}``
        dict OR ``None`` for the built-in earth-tone template palette.
    :param bool cumulative: stack the running total across tranches (template
        look); ``False`` plots each tranche's own counts.
    :param bool annotate_total: label the total at the first/last tranche.
    :param bool show_rate_line: overlay the per-tranche non-silent activity rate
        on a right-hand 0–100% axis (same definition as the area view; computed
        per tranche, not cumulatively, so the trend isn't flattened by the first
        large tranche).
    :param bool show_silent_line: trace a discreet white line along the **top of
        the silent band** (= cumulative silent count) and label each point with
        the silent share of the library to date. Reads the composition off the
        same count axis, so no second y-scale is needed.
    :param str silent_label: inactive label (the rate is the non-silent share).
    :param str rate_color: colour of the activity-rate line / right axis.
    :param str date_format: strftime format for the x-tick dates (e.g. ``'%Y-%m'``
        when the tranches have been grouped by month).
    :param tuple figsize: ``(width, height)`` in inches; ``None`` (default) scales
        the width with the number of tranches. Only used when ``ax`` is None.
    :param int dpi: figure resolution (only used when ``ax`` is None; default 150).
    :param ax: optional matplotlib axes.
    :return: ``(ax, summary)`` — axes and a per-tranche DataFrame indexed by date
        with an ``n`` (= column total, cumulative if set) column and one count
        column per category.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    _TEMPLATE_COLORS = ('#b0492f', '#7f9b6b', '#5c5147', '#c9bca0', '#d99a3a')
    _BG, _TOTAL_C, _GRID = 'white', '#2b2b2b', '#e6e6e6'
    cats = list(cats)
    if colors is None:
        colors = list(_TEMPLATE_COLORS)
    elif isinstance(colors, dict):
        colors = [colors.get(c, '#cccccc') for c in cats]
    else:
        colors = list(colors)
    colors = [colors[i % len(colors)] for i in range(len(cats))]

    df = MS.copy()
    if activity_col not in df.columns:
        activity_col = next((c for c in df.columns if 'activity' in c.lower()),
                            activity_col)
    df[date_col] = pd.to_datetime(df[date_col])

    grp   = df.groupby(date_col)
    dates = sorted(grp.groups)
    counts = np.zeros((len(cats), len(dates)))
    for j, d in enumerate(dates):
        vc = grp.get_group(d)[activity_col].value_counts()
        counts[:, j] = [vc.get(c, 0) for c in cats]
    per_tranche = counts.copy()                                # raw per-tranche, for the rate line
    if cumulative:
        counts = counts.cumsum(axis=1)                         # running library size per band
    totals = counts.sum(axis=0)
    x = np.arange(len(dates))

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (1.3 * len(dates) + 4, 5.5), dpi=dpi)
    fig = ax.get_figure()
    fig.patch.set_facecolor(_BG); ax.set_facecolor(_BG)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=_GRID, linewidth=1.0)

    ax.stackplot(x, counts, colors=colors, labels=cats,
                 edgecolor='white', linewidth=0.7)
    # dotted TOTAL boundary + a marker per tranche
    ax.plot(x, totals, color=_TOTAL_C, lw=1.4, linestyle=(0, (1, 1)),
            marker='o', ms=4, mfc=_TOTAL_C, mec=_TOTAL_C, zorder=5)
    if annotate_total:
        # tuck totals just below their markers so they clear the rate-line labels
        for j in (0, len(dates) - 1):
            # nudge the end labels inward so they don't spill past the axes
            _ha, _dx = ('left', 4) if j == 0 else ('right', -4)
            ax.annotate(f'{int(totals[j]):,}', (x[j], totals[j]),
                        textcoords='offset points', xytext=(_dx, -13), va='top',
                        ha=_ha, fontsize=11, fontweight='bold', color=_TOTAL_C,
                        path_effects=[pe.withStroke(linewidth=3, foreground=_BG)])

    # discreet white boundary on top of the silent band, labelled with the silent share
    if show_silent_line:
        silent_top = counts[:cats.index(silent_label) + 1].sum(axis=0)
        ax.plot(x, silent_top, color='white', lw=1.5, alpha=0.9, zorder=6)
        for j in range(len(dates)):
            # nudge the end labels inward so they don't spill past the axes
            _ha, _dx = ('left', 4) if j == 0 else ('right', -4) if j == len(dates) - 1 else ('center', 0)
            ax.annotate(f'{silent_top[j] / totals[j]:.0%} silent', (x[j], silent_top[j]),
                        textcoords='offset points', xytext=(_dx, 5), va='bottom', ha=_ha,
                        fontsize=8, color='white', zorder=7,
                        path_effects=[pe.withStroke(linewidth=2, foreground=(0, 0, 0, 0.35))])

    ax.set_xlim(x[0], x[-1]); ax.set_ylim(0, totals.max() * 1.12)
    ax.set_xticks(x)
    _n_tranche = per_tranche.sum(axis=0)                        # compounds screened per tranche
    ax.set_xticklabels([f'{pd.Timestamp(d):{date_format}}\nn={int(n):,}'
                        for d, n in zip(dates, _n_tranche)])
    ax.set_ylabel('compounds (cumulative n)' if cumulative else 'compounds (n)')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.plot([0, 1], [1, 1], transform=ax.transAxes, color='black', lw=0.8,
            clip_on=False, zorder=6)                            # editorial top rule

    # per-tranche non-silent activity rate on a right-hand 0–100% axis
    if show_rate_line:
        pt_tot = per_tranche.sum(axis=0)
        rate = 1 - np.divide(per_tranche[cats.index(silent_label)], pt_tot,
                             out=np.zeros_like(pt_tot), where=pt_tot > 0)
        axr = ax.twinx()
        axr.set_ylim(0, 1); axr.set_xlim(ax.get_xlim())
        axr.plot(x, rate, color=rate_color, lw=3, marker='o', ms=5, zorder=7)
        for j in range(len(dates)):                            # label each dot with its rate
            axr.annotate(f'{rate[j]:.0%}', (x[j], rate[j]),
                         textcoords='offset points', xytext=(0, -9), va='top',
                         ha='center', fontsize=9, fontweight='bold',
                         color=rate_color, zorder=8,
                         path_effects=[pe.withStroke(linewidth=3, foreground=_BG)])
        axr.set_yticks([0, .25, .5, .75, 1])
        axr.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
        axr.set_ylabel('per tranche activity rate (non-silent)', color=rate_color)
        axr.tick_params(axis='y', colors=rate_color, length=0)
        for s in axr.spines.values():
            s.set_visible(False)

    # bottom legend: category swatches + dotted TOTAL box + the rate line
    handles = [Patch(facecolor=colors[i], label=c.upper()) for i, c in enumerate(cats)]
    handles.append(Line2D([0], [0], marker='s', markersize=10, linestyle='none',
                          markerfacecolor='none', markeredgecolor=_TOTAL_C,
                          label='TOTAL'))
    if show_rate_line:
        handles.append(Line2D([0], [0], color=rate_color, lw=3, marker='o', ms=5,
                              label='activity rate (non-silent)'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.1),
              ncol=len(cats) + 2, frameon=False, fontsize=8, handlelength=1.4)

    summary = pd.DataFrame(counts.T, index=[pd.Timestamp(d) for d in dates], columns=cats)
    summary.insert(0, 'n', totals.astype(int)); summary.index.name = date_col
    return ax, summary


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 3D target-prioritisation scatter (R² × overall_score × MCS fold-enrichment)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

_HOVER_INJECT = '''
<style>
  /* fill the viewport on the standalone HTML so the plot isn't a small
     top-left box. Plotly writes inline width/height on the graph div, so
     we override with !important. */
  html, body { height: 100%; margin: 0; padding: 0; background: white; }
  body { display: flex; align-items: center; justify-content: center; }
  .plotly-graph-div, .js-plotly-plot {
    width: 96vw !important; height: 94vh !important; margin: 0 auto !important;
  }
  #hover-img { position: fixed; top: 12px; right: 12px; z-index: 9999;
               background: white; border: 1px solid #bbb; padding: 6px;
               border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.15);
               display: none; font: 11px sans-serif; color: #333;
               max-height: 92vh; overflow-y: auto; max-width: 96vw;
               user-select: text; }
  /* Pinned state — slightly bolder border so you can tell it's "stuck" */
  #hover-img.pinned { border-color: #1D3557; border-width: 2px; padding: 5px;
                      box-shadow: 0 4px 14px rgba(0,0,0,0.25); }
  #hover-img .row { display: flex; flex-direction: row; gap: 6px;
                    align-items: flex-start; flex-wrap: wrap; }
  #hover-img .cell { display: flex; flex-direction: column; align-items: center;
                     border: 1px solid #eee; border-radius: 4px; padding: 3px; }
  #hover-img .cell img { display: block; width: 170px; height: 110px;
                         object-fit: contain;
                         user-select: none; -webkit-user-drag: none; pointer-events: none; }
  #hover-img .cell .cap { padding-top: 2px; max-width: 170px; word-wrap: break-word;
                          text-align: center; line-height: 1.25;
                          user-select: text; cursor: text; }
  /* Triple-click selects just the compound id, easy copy/paste */
  #hover-img .cell .cap b { user-select: all; }
  #hover-img .header { display: flex; align-items: center; gap: 8px;
                       padding-bottom: 4px; }
  #hover-img .gene { font-weight: 600; text-align: left; user-select: text; }
  #hover-img .meta { color: #555; font-size: 10px; font-family: ui-monospace, monospace;
                     user-select: text; flex: 1; }
  #hover-img .hint { color: #999; font-size: 10px; font-style: italic; }
  #hover-img.pinned .hint { display: none; }
  #hover-img .close { display: none; cursor: pointer; font-size: 16px;
                      color: #888; padding: 0 6px; border-radius: 3px;
                      user-select: none; line-height: 1; }
  #hover-img.pinned .close { display: inline-block; }
  #hover-img .close:hover { background: #eee; color: #333; }
  /* Volcano panel — only when pinned, shown on cell-hover via JS. */
  #hover-img .volcano { display: none; margin-top: 6px; text-align: center; }
  #hover-img .volcano .vlabel { font-size: 10px; color: #555; margin-bottom: 2px; }
  #hover-img .volcano img { max-width: 100%; height: auto;
                            border: 1px solid #eee; border-radius: 4px; }

  /* Per-gene patents panel — pinned immediately to the LEFT of the compound
     panel (#hover-img) with an 8px gap. The exact horizontal position is set
     by JS after each render so it tracks the compound panel's actual width.
     Top/right here are fallbacks before JS runs. Populated from the global
     `window.__GENE_PATENTS__` lookup built by plot_target_3d. */
  #hover-patents {
    position: fixed; top: 12px; right: 660px; z-index: 9999;
    background: white; border: 1px solid #bbb; border-radius: 6px;
    padding: 6px 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.15);
    font: 11px sans-serif; color: #333; max-width: 320px;
    max-height: 92vh; overflow-y: auto; user-select: text;
    display: none;
  }
  #hover-patents.pinned { border-color: #1D3557; border-width: 2px; padding: 5px 7px;
                          box-shadow: 0 4px 14px rgba(0,0,0,0.25); }
  #hover-patents .pat-header { display: flex; align-items: baseline; gap: 6px;
                                font-weight: 700; padding-bottom: 4px;
                                border-bottom: 1px solid #eee; margin-bottom: 4px; }
  #hover-patents .pat-gene   { font-size: 12px; }
  #hover-patents .pat-depmap { font-size: 10px; color: #1D3557;
                                text-decoration: none; }
  #hover-patents .pat-depmap:hover { text-decoration: underline; }
  #hover-patents .pat-table  { border-collapse: collapse; width: 100%;
                                font-size: 11px; }
  #hover-patents .pat-table td { padding: 2px 4px; vertical-align: top; }
  #hover-patents .pat-table tr:nth-child(even) td { background: #f8f8f8; }
  #hover-patents .pat-empty  { color: #999; font-style: italic; padding: 4px 0; }

  /* Axis-legend panel — fixed bottom-left, short labels with `title=` tooltips
     for the full per-axis explanation. (Plotly 3D axis titles live inside the
     WebGL canvas and don't support native HTML tooltips.) */
  #axis-legend {
    position: fixed; bottom: 12px; left: 12px; z-index: 9998;
    background: white; border: 1px solid #bbb; padding: 6px 8px;
    border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    font: 11px sans-serif; color: #333; max-width: 360px;
    user-select: text;
  }
  #axis-legend .title { font-weight: 700; padding-bottom: 3px; }
  #axis-legend .ax { display: block; padding: 1px 0; cursor: help; }
  #axis-legend .ax b  { display: inline-block; min-width: 1.2em; color: #555; }
  #axis-legend .ax .lab { font-weight: 600; }
  #axis-legend .ax:hover { background: #f3f3f3; border-radius: 3px; }
</style>
<div id="hover-img">
  <div class="header">
    <span class="gene" id="hover-img-gene"></span>
    <span class="meta" id="hover-img-meta"></span>
    <span class="hint">hover → click dot to pin → hover a compound for its volcano</span>
    <span class="close" id="hover-img-close" title="Close (Esc)">×</span>
  </div>
  <div class="row" id="hover-img-row"></div>
  <div class="volcano" id="hover-img-volcano">
    <div class="vlabel" id="hover-img-volcano-label"></div>
    <img id="hover-img-volcano-img" alt="volcano"/>
  </div>
</div>
<div id="hover-patents"></div>
<div id="axis-legend">
  <div class="title">ⓘ Axis legend</div>
  <span class="ax" title="5-fold cross-validated squared Pearson correlation between predicted and observed per-compound logfc. Higher = chemistry features (Morgan FP + physchem + MACCS + AtomPair) explain more of the activity variance for this gene. Computed by python/compute_R2_for_all_genes.py with the H236 production RF (n=200, depth=20).">
    <b>X</b> <span class="lab">SAR predictability (R²)</span>
  </span>
  <span class="ax" title="OpenTargets target–disease association score (max across the priority disease franchises listed in cell d3fe884f). Higher = more clinical/literature support for the gene as a therapeutic target.">
    <b>Y</b> <span class="lab">OpenTargets overall_score</span>
  </span>
  <span class="ax" title="MCS scaffold enrichment: Fisher odds ratio for the consensus scaffold of the top-K most-active compounds vs the rest. Z is log-scaled. High fold = a clear chemotype dominates the actives — actionable for chemistry expansion.">
    <b>Z</b> <span class="lab">MCS fold-enrichment</span>
  </span>
</div>
<script>
  document.addEventListener("DOMContentLoaded", function() {
    var box  = document.getElementById("hover-img");
    var row  = document.getElementById("hover-img-row");
    var gn   = document.getElementById("hover-img-gene");
    var meta = document.getElementById("hover-img-meta");
    var clo  = document.getElementById("hover-img-close");
    var volBox = document.getElementById("hover-img-volcano");
    var volImg = document.getElementById("hover-img-volcano-img");
    var volLab = document.getElementById("hover-img-volcano-label");
    var patBox = document.getElementById("hover-patents");
    var patents = window.__GENE_PATENTS__ || {};
    var depmapTpl = window.__DEPMAP_URL__ || "https://depmap.org/portal/gene/{gene}";
    var gd   = document.querySelector(".plotly-graph-div") || document.querySelector(".js-plotly-plot");
    if (!gd) return;
    var pinned = false;
    var currentGene = "";
    function positionPatBox() {
      // Anchor the patents panel immediately to the LEFT of the compound panel
      // (#hover-img), with an 8px gap. Recomputed after every render because
      // the compound panel resizes with the number of compounds + volcano.
      if (!patBox || !box) return;
      var gap = 8;
      // Read compound-panel geometry. Force display to measure offsetWidth/Left
      // accurately (a hidden box has 0 width).
      var prevDisp = box.style.display;
      if (prevDisp === "none" || !prevDisp) box.style.display = "block";
      var boxRect = box.getBoundingClientRect();
      box.style.display = prevDisp;
      var rightPx = Math.max(8, window.innerWidth - boxRect.left + gap);
      patBox.style.left = "auto";
      patBox.style.right = rightPx + "px";
    }
    function renderPatents(gene) {
      if (!patBox) return;
      var html = patents[gene];
      if (!html) {
        // No patents for this gene — still show a slim card with the DepMap link.
        var depmap = depmapTpl.replace("{gene}", encodeURIComponent(gene));
        html = '<div class="pat-header">'
             +   '<span class="pat-gene">' + gene + '</span>'
             +   ' <a class="pat-depmap" href="' + depmap + '" target="_blank" '
             +     'rel="noopener" title="open in DepMap">DepMap ↗</a>'
             + '</div>'
             + '<div class="pat-empty">no patent entries for this gene</div>';
      }
      patBox.innerHTML = html;
      patBox.style.display = "block";
      positionPatBox();
    }
    window.addEventListener("resize", positionPatBox);
    function render(p) {
      if (!p || !p.customdata) return false;
      var arr = p.customdata;
      if (!arr || !arr.length) return false;
      var metaTxt = "";
      var html = "";
      var cellIdx = 0;            // running compound-slot index for volcano lookup
      for (var i = 0; i < arr.length; i++) {
        var t = arr[i];
        if (!t) continue;
        // Gene-level meta row: ['__META__', '', '<key>=<val>']
        if (t[0] === "__META__") { metaTxt = t[2] || ""; continue; }
        if (!t[1]) continue;
        html += '<div class="cell" data-idx="' + cellIdx + '" data-cmp="' + (t[0] || '') + '">'
              + '<img src="data:image/png;base64,' + t[1] + '" draggable="false"/>'
              + '<div class="cap"><b>' + (t[0] || '') + '</b>'
              + (t[4] ? ' ' + t[4] : '')                      // compound meta icons (Daniela CSV, etc.)
              + (t[2] ? '<br>logfc ' + t[2] : '') + '</div>'
              + '</div>';
        cellIdx++;
      }
      if (!html) return false;
      var gene = (p.data && p.data.text && p.data.text[p.pointNumber]) || '';
      currentGene = gene;
      gn.textContent = gene;
      meta.textContent = metaTxt;
      row.innerHTML = html;
      // Stash the customdata array on the row so per-cell hover handlers can read it.
      row._arr = arr;
      // Reset volcano panel on each fresh render.
      volBox.style.display = "none";
      volImg.src = "";
      // Render the sibling patents panel.
      renderPatents(gene);
      return true;
    }
    function unpin() {
      pinned = false;
      box.classList.remove("pinned");
      box.style.display = "none";
      volBox.style.display = "none";
      if (patBox) { patBox.classList.remove("pinned"); patBox.style.display = "none"; }
    }
    // Event delegation: any compound cell, when the panel is pinned, shows
    // its associated volcano (customdata column index 3) on hover.
    row.addEventListener("mouseover", function(e) {
      if (!pinned) return;
      var cell = e.target.closest(".cell");
      if (!cell) return;
      var arr = row._arr;
      if (!arr) return;
      // Skip __META__ row when locating the cell's source entry.
      var skip = (arr[0] && arr[0][0] === "__META__") ? 1 : 0;
      var idx = parseInt(cell.getAttribute("data-idx"), 10) + skip;
      var t = arr[idx];
      if (!t || !t[3]) return;
      volImg.src = "data:image/png;base64," + t[3];
      volLab.textContent = currentGene + " · " + (cell.getAttribute("data-cmp") || "");
      volBox.style.display = "block";
    });
    row.addEventListener("mouseout", function(e) {
      if (!pinned) return;
      // Only hide when the cursor truly leaves the row (not when moving between cells).
      if (e.relatedTarget && row.contains(e.relatedTarget)) return;
      volBox.style.display = "none";
    });
    gd.on("plotly_hover", function(e) {
      if (pinned) return;
      if (render(e.points && e.points[0])) box.style.display = "block";
      else box.style.display = "none";
    });
    gd.on("plotly_unhover", function() {
      if (pinned) return;
      box.style.display = "none";
      if (patBox) patBox.style.display = "none";
    });
    gd.on("plotly_click", function(e) {
      if (render(e.points && e.points[0])) {
        pinned = true;
        box.classList.add("pinned");
        box.style.display = "block";
        if (patBox) patBox.classList.add("pinned");
      }
    });
    clo.addEventListener("click", unpin);
    document.addEventListener("keydown", function(e) {
      if (e.key === "Escape" && pinned) unpin();
    });
  });
</script>
'''




def plot_target_3d(
    target_final,
    *,
    must_include=(),
    exclude_genes=(),
    max_fold_plot=500,
    top_n_highlight=50,
    min_r2_highlight=0.10,
    min_os_auto=0.60,
    top_n_hover=5,
    png_dir='data/srb_png',
    df_raw=None,
    volcano_size_px=350,
    volcano_xlim=(-5.0, 5.0),
    volcano_n_jobs=1,
    compound_meta_df=None,
    compound_meta_icons=None,
    gene_patents_df=None,
    gene_patents_top_n=5,
    depmap_url_template='https://depmap.org/portal/gene/{gene}',
    disease_area_colors=None,
    na_area_color='#bbbbbb',
    title='SAR predictability × disease relevance × MCS fold-enrichment',
    html_path=None,
    height=900,
    width=1500,
    nb_display=True,
):
    """
    3D scatter of (R², overall_score, fold) for the ``target_final`` shortlist.

    Highlights:
      * the top ``top_n_highlight`` genes closest to the (↑, ↑, ↑) corner,
      * all genes with overall_score > ``min_os_auto``,
      * everything in ``must_include`` (bypasses every filter, fold clipped for plotting).

    Genes below the R² noise floor (``min_r2_highlight``) are NOT auto-highlighted
    but still appear in the lightgrey backdrop. Highlighted points are coloured
    by ``disease_area``; genes outside the priority dict get ``na_area_color``.

    If ``html_path`` is set, also writes a standalone HTML with on-hover
    structure previews (top-N down-modulators per gene from ``top1_smiles``
    … ``topN_smiles``, embedded as base64 PNGs).

    :param df target_final: must contain at least ``gene``, ``R2``, ``overall_score``,
        ``fold``, ``disease_area``, and ``top1_compound``/``top1_logfc``/``top1_smiles``
        … ``topN_*`` columns (produced by the cell that adds top down-modulators).
    :return: ``(fig, highlighted)`` — the Plotly figure and the highlighted-set DataFrame.
    """
    import io, base64
    import plotly.graph_objects as go
    from rdkit import Chem
    from rdkit.Chem import Draw

    if disease_area_colors is None:
        disease_area_colors = {}

    # 1) filter target_final → plot_df, with must_include bypassing both filters
    required_cols = ['R2', 'overall_score', 'fold']
    missing = [c for c in required_cols if c not in target_final.columns]
    assert not missing, f'target_final is missing {missing}'

    plot_df = target_final.dropna(subset=required_cols).copy()
    n0 = len(plot_df)
    must_set = set(must_include)
    is_must = plot_df['gene'].isin(must_set)
    dropped_named = plot_df[plot_df['gene'].isin(exclude_genes) & ~is_must]
    dropped_fold  = plot_df[(plot_df['fold'] > max_fold_plot)
                              & ~plot_df['gene'].isin(exclude_genes)
                              & ~is_must]
    plot_df = plot_df[
        is_must
        | (~plot_df['gene'].isin(exclude_genes) & (plot_df['fold'] <= max_fold_plot))
    ]

    plot_df['fold_plot'] = plot_df['fold'].clip(upper=max_fold_plot)
    clipped = plot_df.loc[plot_df['fold'] > max_fold_plot, ['gene', 'fold']]

    print(f'> {len(plot_df):,} / {n0:,} genes after excluding outliers')
    if len(dropped_named):
        print(f'  [excluded by name]  {list(dropped_named["gene"])}')
    if len(dropped_fold):
        print(f'  [excluded fold>{max_fold_plot}]  '
              f'{dropped_fold[["gene", "fold"]].head(10).to_dict("records")}')
    if len(clipped):
        print(f'  [clipped fold>{max_fold_plot} for plotting (still shown)]  '
              f'{clipped.to_dict("records")}')

    # 2) corner-distance ranking (uses log10 of fold so the linear span doesn't dominate)
    plot_df['log_fold'] = np.log10(plot_df['fold'].clip(lower=0.01))
    def _norm01(s):
        return (s - s.min()) / (s.max() - s.min())
    xn = _norm01(plot_df['R2'])
    yn = _norm01(plot_df['overall_score'])
    zn = _norm01(plot_df['log_fold'])
    plot_df['_dist'] = np.sqrt((1 - xn) ** 2 + (1 - yn) ** 2 + (1 - zn) ** 2)

    candidates = plot_df[plot_df['R2'] >= min_r2_highlight]
    top_n   = candidates.nsmallest(top_n_highlight, '_dist')
    auto_os = candidates[candidates['overall_score'] > min_os_auto]
    must    = plot_df[plot_df['gene'].isin(must_set)]
    miss = [g for g in must_include if g not in plot_df['gene'].values]
    if miss:
        print(f'  [warn] must_include not found: {miss}')
    highlighted = pd.concat([top_n, auto_os, must]).drop_duplicates('gene')
    print(f'  [highlight] corner-top-{top_n_highlight}={len(top_n)}, '
          f'OS>{min_os_auto}: {len(auto_os)}, must={len(must)}, '
          f'union={len(highlighted)} (R² floor = {min_r2_highlight})')

    # 3) per-gene structure thumbnails -> customdata
    needed = [f'top{k}_{n}' for k in range(1, top_n_hover + 1)
                            for n in ('compound', 'logfc', 'smiles')]
    assert set(needed).issubset(highlighted.columns), (
        f'highlighted is missing top1..top{top_n_hover} columns'
    )

    # source-of-image preference: data/srb_png/<compound>.png  →  RDKit-from-SMILES
    _stats = {'png': 0, 'rdkit': 0, 'miss': 0}

    def _compound_b64(compound, smi, size=(170, 110)):
        if isinstance(compound, str) and compound and png_dir:
            p = os.path.join(png_dir, f'{compound}.png')
            if os.path.isfile(p):
                with open(p, 'rb') as fh:
                    _stats['png'] += 1
                    return base64.b64encode(fh.read()).decode()
        if isinstance(smi, str) and smi:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                img = Draw.MolToImage(m, size=size)
                buf = io.BytesIO()
                img.save(buf, format='PNG')
                _stats['rdkit'] += 1
                return base64.b64encode(buf.getvalue()).decode()
        _stats['miss'] += 1
        return ''

    # Pre-index compound metadata for fast O(1) lookup during the per-gene loop.
    # `compound_meta_icons` shape:
    #   { 'col_name': {
    #         'icon':    str,                  # emoji / character to render
    #         'color':   str,                  # css color
    #         'tooltip': str,                  # html title attr (optional)
    #         'show_if': callable(v)->bool,    # default: pd.notna(v) and bool(v)
    #         'label':   callable(v)->str,     # optional text after the icon
    #     }, ... }
    meta_index = None
    if compound_meta_df is not None and compound_meta_icons:
        # set_index('compound').to_dict('index') requires a unique index, so
        # dedup defensively. Take the first row per compound — caller can
        # pre-aggregate (groupby + agg) if smarter merging is needed.
        n0 = len(compound_meta_df)
        cm = compound_meta_df.drop_duplicates('compound', keep='first')
        if len(cm) < n0:
            print(f'  [warn] compound_meta_df: deduped {n0 - len(cm):,} duplicate compound rows '
                  f'(keeping first); pre-aggregate yourself for different semantics')
        meta_index = cm.set_index('compound').to_dict('index')

    def _meta_html(compound_id):
        if not meta_index or not compound_id:
            return ''
        row = meta_index.get(compound_id, {}) or {}
        parts = []
        for col, cfg in compound_meta_icons.items():
            v = row.get(col)
            tooltip = cfg.get('tooltip', col)

            # --- Mode A: state_map (always-show: render a fixed icon per value)
            #   {'state_map': {'yes': {'icon':'✅', 'color':'#2A9D8F'},
            #                  'no':  {'icon':'❌', 'color':'#E63946'},
            #                  '/':   {'icon':'❓', 'color':'#999'}}}
            # Useful when you want a consistent N-slot row regardless of value.
            state_map = cfg.get('state_map')
            if state_map is not None:
                key = (str(v).strip().lower() if pd.notna(v) else None)
                state = (state_map.get(key) or state_map.get(v)
                         or state_map.get('__default__', {'icon': '❓', 'color': '#bbb'}))
                icon  = state.get('icon', '❓')
                color = state.get('color', '#bbb')
                parts.append(
                    f'<span title="{tooltip}: {v}" '
                    f'style="color:{color};font-weight:600;margin-left:3px;">'
                    f'{icon}</span>'
                )
                continue

            # --- Mode B: show_if (legacy: show/hide a single icon)
            show_if = cfg.get('show_if', lambda x: pd.notna(x) and bool(x))
            try:
                ok = show_if(v)
            except Exception:
                ok = False
            if not ok:
                continue
            icon    = cfg.get('icon', '•')
            color   = cfg.get('color', '#666')
            label   = cfg.get('label', lambda _v: '')(v) if callable(cfg.get('label')) else cfg.get('label', '')
            parts.append(
                f'<span title="{tooltip}: {v}" '
                f'style="color:{color};font-weight:600;margin-left:3px;">'
                f'{icon}{label}</span>'
            )
        return ''.join(parts)

    custom = {}
    for _, row in highlighted.iterrows():
        triples = []
        # Index 0 is a per-gene META row: ['__META__', '', '<fisher_p str>', '', ''].
        # The hover JS detects '__META__' to populate the panel header; the
        # existing compound-render loop skips it because t[1] (b64) is empty.
        # Pad to 5 elements so all rows in customdata have a consistent shape.
        fp_val = row.get('fisher_p') if 'fisher_p' in highlighted.columns else None
        if fp_val is None or pd.isna(fp_val):
            fp_str = '—'
        else:
            fp_str = '< 0.0001' if fp_val < 0.0001 else f'{fp_val:.4f}'
        triples.append(['__META__', '', f'fisher_p={fp_str}', '', ''])
        for k in range(1, top_n_hover + 1):
            c = row.get(f'top{k}_compound')
            s = row.get(f'top{k}_smiles')
            l = row.get(f'top{k}_logfc')
            c_str = str(c) if pd.notna(c) else ''
            triples.append([
                c_str,
                _compound_b64(c if pd.notna(c) else None,
                              s if pd.notna(s) else None),
                f'{l:.2f}' if pd.notna(l) else '',
                # index 3 reserved for volcano b64 (filled in 3b below);
                # index 4 is the compound-meta HTML snippet
                '',
                _meta_html(c_str),
            ])
        custom[row['gene']] = triples

    n_thumbs = _stats['png'] + _stats['rdkit']
    print(f'> built {n_thumbs:,} structure thumbnails across {len(custom)} highlighted genes '
          f'(png={_stats["png"]}, rdkit-fallback={_stats["rdkit"]}, missing={_stats["miss"]}; '
          f'png_dir={png_dir!r})')

    # 3b) optional per-(gene, compound) volcano thumbnails. Each compound row
    #     already has index 3 reserved (set to '' during the build above). This
    #     step *fills in* that slot; padding is unnecessary since the slot
    #     exists. JS reads t[3] for the volcano payload.
    if df_raw is not None:
        # Build the task list once; rows without a compound id keep '' at idx 3.
        tasks = [
            (g, triples[i][0], i)
            for g, triples in custom.items()
            for i in range(1, len(triples)) if triples[i][0]
        ]
        n_expected = len(tasks)

        if n_expected == 0:
            pass
        elif volcano_n_jobs == 1:
            # ----- serial path -----
            import matplotlib.pyplot as plt
            pbar = tqdm(total=n_expected, desc='volcanoes',
                        unit='cmp', mininterval=0.5)
            for g, compound, i in tasks:
                fig_v, ax_v = plt.subplots(
                    figsize=(volcano_size_px / 100, volcano_size_px / 100),
                    dpi=100)
                try:
                    plot_volcano(df_raw, compound, g,
                                 xmin=volcano_xlim[0], xmax=volcano_xlim[1],
                                 ax=ax_v, title='')
                    buf = io.BytesIO()
                    fig_v.savefig(buf, format='PNG', bbox_inches='tight')
                    b64 = base64.b64encode(buf.getvalue()).decode()
                except Exception as e:
                    tqdm.write(f'  [warn] volcano render failed for {g}/{compound}: {e}')
                    b64 = ''
                finally:
                    plt.close(fig_v)
                custom[g][i][3] = b64               # fill the reserved slot
                pbar.update(1)
            pbar.close()
        else:
            # ----- parallel path -----
            import contextlib
            import joblib as _joblib
            from joblib import Parallel, delayed
            unique_cmps = sorted({c for _, c, _ in tasks})
            print(f'> pre-slicing df_raw for {len(unique_cmps):,} compounds '
                  f'(one groupby pass, was 300x boolean filters)...', flush=True)
            # single O(n) pass instead of one boolean filter per compound — the
            # old loop was the dominant cost when df_raw has millions of rows.
            _cols = ['compound', 'genes', 'logfc', 'pvalue']
            _filt = df_raw.loc[df_raw['compound'].isin(unique_cmps), _cols].dropna()
            sub_cache = {c: g for c, g in _filt.groupby('compound', sort=False)}
            print(f'> rendering {n_expected:,} volcanoes on {volcano_n_jobs} workers...',
                  flush=True)

            @contextlib.contextmanager
            def _tqdm_joblib(pbar):
                class _Cb(_joblib.parallel.BatchCompletionCallBack):
                    def __call__(self, *a, **kw):
                        pbar.update(n=self.batch_size)
                        return super().__call__(*a, **kw)
                prev = _joblib.parallel.BatchCompletionCallBack
                _joblib.parallel.BatchCompletionCallBack = _Cb
                try:
                    yield pbar
                finally:
                    _joblib.parallel.BatchCompletionCallBack = prev
                    pbar.close()

            pbar = tqdm(total=n_expected, desc='volcanoes',
                        unit='cmp', mininterval=0.5)
            with _tqdm_joblib(pbar):
                results = Parallel(n_jobs=volcano_n_jobs, backend='loky')(
                    delayed(_volcano_render_worker)(
                        (g, c, sub_cache[c], volcano_size_px,
                         volcano_xlim[0], volcano_xlim[1])
                    )
                    for g, c, _ in tasks
                )
            for (g, c, i), b64 in zip(tasks, results):
                custom[g][i][3] = b64               # fill the reserved slot
        print(f'> rendered {n_expected:,} volcanoes')
    # else: index 3 is already '' for every compound row — nothing to do.

    # 4) build figure
    def _hover_text(df):
        areas = (df['disease_area'].fillna('—') if 'disease_area' in df.columns
                 else pd.Series(['—'] * len(df), index=df.index))
        # Fisher's-exact p from per-gene MCS enrichment (cell 49e1bc56). Falls
        # back to '—' if the MCS_CSV merge step hasn't run yet.
        def _fmt_p(v):
            if v is None or pd.isna(v):
                return '—'
            return '< 0.0001' if v < 0.0001 else f'{v:.4f}'
        if 'fisher_p' in df.columns:
            fp = df['fisher_p'].apply(_fmt_p)
        else:
            fp = pd.Series(['—'] * len(df), index=df.index)
        return [
            f'<b>{g}</b><br>R²={r:.3f}<br>overall_score={s:.3f}<br>'
            f'fold={f}<br>fisher_p={p}<br>n={n}<br>area={a}'
            for g, r, s, f, p, n, a in zip(
                df['gene'], df['R2'], df['overall_score'],
                df['fold'].apply(lambda x: '∞' if not np.isfinite(x) else f'{x:.1f}'),
                fp,
                df.get('n', [None] * len(df)),
                areas)
        ]

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=plot_df['R2'], y=plot_df['overall_score'], z=plot_df['fold_plot'],
        mode='markers',
        marker=dict(size=3, color='lightgrey', opacity=0.5, line=dict(width=0)),
        name=f'all ({len(plot_df):,})',
        text=_hover_text(plot_df), hoverinfo='text',
    ))

    assert 'disease_area' in highlighted.columns, 'expected disease_area column on highlighted'
    NA_LABEL = '— no priority area —'
    hl = highlighted.copy()
    hl['_area'] = hl['disease_area'].fillna(NA_LABEL)

    area_order = [a for a in disease_area_colors if a in hl['_area'].values]
    if NA_LABEL in hl['_area'].values:
        area_order.append(NA_LABEL)

    for area in area_order:
        grp = hl[hl['_area'] == area]
        color = disease_area_colors.get(area, na_area_color)
        fig.add_trace(go.Scatter3d(
            x=grp['R2'], y=grp['overall_score'], z=grp['fold_plot'],
            mode='markers+text',
            marker=dict(size=6, color=color, opacity=0.95,
                        line=dict(color='#333', width=1)),
            text=grp['gene'],
            textposition='top center',
            textfont=dict(size=10, color='black'),
            hovertext=_hover_text(grp), hoverinfo='text',
            customdata=[custom[g] for g in grp['gene']],
            name=f'{area} ({len(grp)})',
        ))

    fig.update_layout(
        height=height, width=width,
        title=title,
        scene=dict(
            xaxis=dict(title='SAR predictability (R²)', showbackground=False,
                       gridcolor='lightgrey', zeroline=False),
            yaxis=dict(title='OpenTargets overall_score', showbackground=False,
                       gridcolor='lightgrey', zeroline=False),
            zaxis=dict(title='MCS fold-enrichment (log scale)', type='log',
                       showbackground=False, gridcolor='lightgrey', zeroline=False),
            bgcolor='white',
        ),
        legend=dict(itemsizing='constant'),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    # 5) optional standalone HTML with on-hover structure thumbnails
    if html_path:
        os.makedirs(os.path.dirname(html_path), exist_ok=True)
        # 'directory' writes plotly.py's BUNDLED (offline) plotly.min.js next to the
        # HTML and references it relatively — no CDN fetch on every open (measured the
        # dominant real-world load cost) and fully offline. Keep plotly.min.js
        # alongside the HTML, like the _data.js / volcanoes_px / srb_png sidecars.
        fig.write_html(html_path, include_plotlyjs='directory')

        # Pre-build a per-gene patents-HTML lookup. Injected as a global JS
        # dict so the panel JS can render the table on hover/click without
        # bloating customdata.
        gene_patents_map = _build_gene_patents_html_map(
            gene_patents_df, gene_patents_top_n, depmap_url_template,
        )
        import json as _json
        inject_data = (
            '<script>window.__GENE_PATENTS__ = '
            + _json.dumps(gene_patents_map) + ';\n'
            'window.__DEPMAP_URL__ = '
            + _json.dumps(depmap_url_template) + ';</script>'
        )

        with open(html_path) as fh:
            html = fh.read()
        with open(html_path, 'w') as fh:
            fh.write(html.replace('</body>', inject_data + _HOVER_INJECT + '</body>'))
        print(f'wrote {html_path}  ({os.path.getsize(html_path) / 1e6:.1f} MB)')

    if nb_display:
        fig.show()

    return fig, highlighted


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Interactive 3D target browser (generalised axes)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Per-compound volcano plot (one gene highlighted)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def plot_volcano(df, compound, gene,
                 *,
                 fc_thresh=1.0, p_thresh=0.05,
                 xmin=-5.0, xmax=5.0,
                 figsize=(6, 6), dpi=100,
                 up_color='#008bfb', down_color='#ff0051',
                 top_n=10, save_path=None,
                 ax=None, title=None):
    """
    Volcano plot for a single compound, with one target gene highlighted.

    For the given ``compound``, collapse multi-batch/plate replicates per gene
    using mean ``logfc`` and min ``pvalue``. Genes are coloured by significance
    bucket (up / down / ns) at the supplied thresholds, and ``gene`` is ringed
    + annotated so you can see where the target of interest lands relative to
    the rest of the proteome.

    With ``gene=None`` the ``top_n`` down genes are labelled instead, the highest
    ``-logfc * -log10(p)`` first (the ``ms_score`` of :func:`ms_from_df_raw`).
    When ``df`` has a ``significant`` column, a label also needs a significant row
    with ``logfc < 0`` (the ``ndown`` rule), so a Silent compound gets no label.

    :param df df: must contain columns ``compound``, ``genes``, ``logfc``, ``pvalue``;
        an optional 0/1 ``significant`` column gates the ``gene=None`` labels.
    :param str compound: e.g. ``'SRB-0000615'``.
    :param str gene: gene symbol to highlight (e.g. ``'KDM1B'``); silently
        ignored if not measured for that compound; ``None`` labels the top down genes.
    :param float fc_thresh, p_thresh: logfc / p-value thresholds for the
        significance buckets and the dashed reference lines.
    :param float xmin, xmax: x-axis limits (logfc range).
    :param tuple figsize: figure size in inches, used only when ``ax is None``.
    :param int dpi: DPI for the new figure, used only when ``ax is None``.
    :param str up_color, down_color: hex strings for significantly up/down dots.
    :param int top_n: number of down genes labelled when ``gene is None``.
    :param str save_path: file to write the figure to, at the figure's DPI; the
        extension sets the format and a missing folder is created. ``None`` -> no file.
    :param Axes ax: existing matplotlib Axes to draw into; if ``None`` a new
        figure is created.
    :param str title: optional custom title; default = ``f'{compound}  (N genes)'``.
    :return df: the per-gene aggregate frame
        (``genes``, ``logfc``, ``pvalue``, ``nlog10p``), useful for downstream
        filtering of the volcano data without recomputing the aggregation.
    """
    import matplotlib.pyplot as plt

    has_sig = 'significant' in df.columns
    cols = ['genes', 'logfc', 'pvalue'] + (['significant'] if has_sig else [])
    sub = df[df['compound'] == compound][cols].dropna(subset=['genes', 'logfc', 'pvalue'])
    if sub.empty:
        print(f'> {compound}: no rows in df_raw')
        return None
    # collapse multi-batch/plate replicates per gene: mean logfc, min p
    agg = (sub.groupby('genes')
              .agg(logfc=('logfc', 'mean'), pvalue=('pvalue', 'min'))
              .reset_index())
    agg['nlog10p'] = -np.log10(agg['pvalue'].clip(lower=1e-300))

    # classify
    up   = (agg['logfc'] >=  fc_thresh) & (agg['pvalue'] <= p_thresh)
    down = (agg['logfc'] <= -fc_thresh) & (agg['pvalue'] <= p_thresh)
    ns   = ~(up | down)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.scatter(agg.loc[ns,   'logfc'], agg.loc[ns,   'nlog10p'],
               s=8,  c='lightgrey', edgecolor='none', alpha=0.6,
               label=f'ns ({ns.sum()})')
    ax.scatter(agg.loc[up,   'logfc'], agg.loc[up,   'nlog10p'],
               s=10, c=up_color,    edgecolor='none', alpha=0.85,
               label=f'up ({up.sum()})')
    ax.scatter(agg.loc[down, 'logfc'], agg.loc[down, 'nlog10p'],
               s=10, c=down_color,  edgecolor='none', alpha=0.85,
               label=f'down ({down.sum()})')

    # threshold guides
    ax.axhline(-np.log10(p_thresh), ls='--', lw=0.7, c='#888')
    ax.axvline(+fc_thresh,          ls='--', lw=0.7, c='#888')
    ax.axvline(-fc_thresh,          ls='--', lw=0.7, c='#888')

    # highlight target gene
    tg = agg[agg['genes'] == gene]
    if gene is not None and tg.empty:
        print(f'> {gene} not measured for {compound}')
    elif not tg.empty:
        ax.scatter(tg['logfc'], tg['nlog10p'],
                   s=70, facecolor='none', edgecolor='black', lw=1.5, zorder=5)
        ax.annotate(gene,
                    xy=(tg['logfc'].iat[0], tg['nlog10p'].iat[0]),
                    xytext=(8, 6), textcoords='offset points',
                    fontsize=11, fontweight='bold',
                    arrowprops=dict(arrowstyle='-', lw=0.7))

    ax.set_xlim(xmin, xmax)
    ax.set_xlabel('logfc')
    ax.set_ylabel('-log10(p-value)')
    # title=None -> default caption; title='' -> no title (the interface labels
    # the volcano in its HTML panel instead); any other string -> used verbatim.
    ax.set_title(f'{compound}  ({len(agg):,} genes)' if title is None else title)
    ax.legend(loc='best', fontsize=8, frameon=False)
    plt.tight_layout()

    # gene=None: label the top_n down genes, placed after the layout is final
    if gene is None:
        from adjustText import adjust_text
        sig_down = sub.loc[(sub['significant'] == 1) & (sub['logfc'] < 0), 'genes'] if has_sig else agg['genes']
        pool = agg[down & agg['genes'].isin(sig_down)].assign(score=lambda d: d['logfc'] * d['nlog10p'])
        top = pool[pool['logfc'] >= xmin].nsmallest(top_n, 'score')
        if (pool['logfc'] < xmin).any():
            print(f'> {(pool["logfc"] < xmin).sum()} down gene(s) left of xmin={xmin} get no label: lower xmin to show them')
        adjust_text([ax.text(x, y, g, fontsize=8) for g, x, y in zip(top['genes'], top['logfc'], top['nlog10p'])],
                    x=agg['logfc'].to_numpy(), y=agg['nlog10p'].to_numpy(), ax=ax,
                    arrowprops=dict(arrowstyle='-', lw=0.5, color='#555'))

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        ax.figure.savefig(save_path, dpi='figure', bbox_inches='tight')
    return agg


# Coarse functional categories for colouring volcanoes "by function" instead of
# by up/down direction. Priority-ordered: the FIRST category whose any keyword is
# a substring of a gene's concatenated GO/Reactome term names wins (so specific
# processes beat generic ones). Keywords match term_name from gene2term.parquet.
CATEGORY_KEYWORDS = [
    ('DNA replication',           ['dna replication', 'pre-replicative', 'replication fork',
                                    'replication origin', 'origin of replication', 'dna-dependent dna']),
    ('DNA repair / HR',           ['dna repair', 'homologous recombination', 'double-strand break',
                                   'mismatch repair', 'excision repair', 'dna damage', 'brca', 'atr ']),
    ('Cell cycle / mitosis',      ['cell cycle', 'mitotic', 'mitosis', 'chromosome segregation',
                                   'spindle', 'cytokinesis', 'kinetochore', 'checkpoint']),
    ('Chromatin / transcription', ['chromatin', 'histone', 'nucleosome', 'transcription',
                                   'rna polymerase', 'methylation', 'demethyl', 'acetylation']),
    ('RNA processing / splicing', ['splic', 'mrna processing', 'rna processing', 'spliceosom',
                                   'rna export', 'mrna stability']),
    ('Translation / ribosome',    ['translation', 'ribosom', 'trna', 'rrna']),
    ('Proteostasis / UPR',        ['unfolded protein', 'proteasom', 'ubiquitin', 'protein folding',
                                   'endoplasmic reticulum stress', 'erad', 'autophag', 'chaperone']),
    ('Lipid / cholesterol',       ['lipid metabolic', 'lipid biosynthe', 'lipid catabolic',
                                   'cholesterol', 'sterol', 'fatty acid', 'lipoprotein',
                                   'ppar', 'triglyceride']),
    ('Xenobiotic / oxidation',    ['cytochrome', 'xenobiotic metabolic', 'drug metab', 'p450',
                                   'biological oxidation', 'phase i -', 'phase ii', 'glutathione']),
    ('ECM / adhesion',            ['extracellular matrix', 'collagen', 'elastic fib', 'elastin',
                                   'cell adhesion', 'cell-matrix', 'integrin', 'laminin',
                                   'basement membrane']),
    ('Cytoskeleton',              ['cytoskeleton', 'actin', 'microtubule', 'intermediate filament',
                                   'tubulin']),
    ('Transport / vesicle',       ['transmembrane transport', 'ion transport', 'vesicle',
                                   'trafficking', 'endocytosis', 'exocytosis', 'slc-mediated',
                                   'solute', 'golgi']),
    ('Signaling',                 ['signal transduction', 'signaling pathway', 'signaling by',
                                   'mapk cascade', 'kinase cascade']),
    ('Immune / inflammation',     ['immune', 'interferon', 'inflammat', 'cytokine', 'antigen',
                                   'complement', 'interleukin']),
    ('Metabolism (other)',        ['metabolic process', 'biosynthetic process', 'catabolic process',
                                   'tca cycle', 'glycolysis', 'oxidative phosphoryl', 'nucleotide']),
]

CATEGORY_COLORS = {
    'DNA replication':           '#1f77b4',
    'DNA repair / HR':           '#0b3d91',
    'Cell cycle / mitosis':      '#17becf',
    'Chromatin / transcription': '#9467bd',
    'RNA processing / splicing': '#c5b0d5',
    'Translation / ribosome':    '#8c564b',
    'Proteostasis / UPR':        '#e377c2',
    'Lipid / cholesterol':       '#bcbd22',
    'Xenobiotic / oxidation':    '#ff7f0e',
    'ECM / adhesion':            '#2ca02c',
    'Cytoskeleton':              '#98df8a',
    'Transport / vesicle':       '#7f7f7f',
    'Signaling':                 '#d62728',
    'Immune / inflammation':     '#e7969c',
    'Metabolism (other)':        '#ffbb78',
    'Other':                     '#cfcfcf',
}


def _term_category(term_name_lower, keywords):
    """Category for a single term name (first keyword match by priority), or None."""
    for cat, kws in keywords:
        if any(k in term_name_lower for k in kws):
            return cat
    return None


def categorize_genes(gene2term, genes=None, keywords=CATEGORY_KEYWORDS, default='Other'):
    """Map each gene to ONE coarse functional category from its GO/Reactome
    annotations, for colouring volcanoes / labelling proteins by function.

    Assignment is **specificity-weighted consensus**, not first-keyword-wins:
    every term is mapped to a category (via the priority-ordered ``keywords``
    table), and each category accumulates a score of ``1/sqrt(term_size)`` over
    the gene's terms (``term_size`` = #genes annotated, so specific terms count
    far more than broad GO ancestors). The gene takes the highest-scoring
    category. This way many supporting specific terms (RAD51's dozen HR/DSB-repair
    terms) beat a single tiny incidental one (an actin term), and broad ancestors
    ("DNA replication", "response to stimulus") barely contribute. Category
    priority breaks ties; genes with no categorised term map to ``default``.

    :param df gene2term: long table from build_cell_signature_annotations
        (``output/cell_signature/gene2term.parquet``) with columns ``gene``,
        ``term_id``, ``term_name``.
    :param genes: optional iterable to restrict to (and guarantee a key for);
        ``None`` categorises every gene present in ``gene2term``.
    :return dict: ``{gene: category}``.
    """
    # term specificity = number of distinct genes annotated (smaller = more specific)
    term_size = gene2term.groupby('term_id')['gene'].nunique()
    g2t = gene2term
    if genes is not None:
        genes = set(genes)
        g2t = g2t[g2t['gene'].isin(genes)]
    prio = {cat: i for i, (cat, _) in enumerate(keywords)}

    # map each unique term -> (category, size, priority); skip uncategorised terms
    terms = g2t[['term_id', 'term_name']].drop_duplicates('term_id')
    tcat = {}
    for tid, tname in terms.itertuples(index=False):
        c = _term_category(str(tname).lower(), keywords)
        if c is not None:
            tcat[tid] = (c, int(term_size.get(tid, 10 ** 9)), prio[c])

    # per gene: specificity-weighted vote (sum 1/sqrt(size)); tie -> priority
    import math
    from collections import defaultdict
    out = {}
    cats_only = g2t[g2t['term_id'].isin(tcat)]
    for gene, grp in cats_only.groupby('gene'):
        scores = defaultdict(float)
        for tid in grp['term_id'].values:
            c, sz, _ = tcat[tid]
            scores[c] += 1.0 / math.sqrt(sz)
        out[gene] = max(scores, key=lambda c: (scores[c], -prio[c]))

    pool = genes if genes is not None else set(g2t['gene'].unique())
    for g in pool:
        out.setdefault(g, default)
    return out


def gene_category_long(gene_category, collection='Function'):
    """Reshape a ``{gene: category}`` map (from :func:`categorize_genes`) into a
    ``gene2term``-shaped long frame so the coarse functional **categories** can
    be fed to :func:`ora_enrichment` / :func:`gsea_preranked` as gene sets —
    giving one enrichment score per function rather than per GO/Reactome term.

    Pass the result with ``collections=('Function',)``; remember categories are
    large sets, so relax the size caps (``max_term_size`` for ORA, ``max_size``
    for GSEA). The ``'Other'`` bucket is kept so the background ``N`` stays the
    full measured proteome — just ignore its row in the output.

    :param dict gene_category: ``{gene: category}``.
    :param str collection: value for the ``collection`` column.
    :return df: columns ``gene``, ``collection``, ``term_id``, ``term_name``
        (``term_id`` == ``term_name`` == the category).
    """
    items = list(gene_category.items())
    cats = [c for _, c in items]
    return pd.DataFrame({
        'gene':       [g for g, _ in items],
        'collection': collection,
        'term_id':    cats,
        'term_name':  cats,
    })


def _bh_fdr(pvals):
    """Benjamini-Hochberg FDR (q-values) for a 1-D array of p-values."""
    p = np.asarray(pvals, float)
    m = p.size
    order = np.argsort(p)
    q = np.empty(m)
    q[order] = (p[order] * m / np.arange(1, m + 1))
    # enforce monotonicity from the largest p downward
    q[order] = np.minimum.accumulate(q[order][::-1])[::-1]
    return np.clip(q, 0, 1)


def load_gmt(gmt_paths, *, gene_upper=True):
    """Parse MSigDB-style ``.gmt`` files into a ``gene2term`` long table for
    :func:`gsea_preranked` / :func:`ora_enrichment` — so cluster signatures can be
    qualified against curated gene sets (Hallmark, Reactome, ...) fully locally.

    Each ``.gmt`` line is ``term_name <tab> description <tab> gene1 <tab> gene2 ...``.

    :param dict gmt_paths: ``{collection: path | glob | [paths]}``; ``collection``
        (e.g. ``'Hallmark'``) becomes the ``collection`` column. Globs are expanded
        so version-stamped filenames need not be hard-coded.
    :param bool gene_upper: upper-case gene symbols (match HGNC / MSigDB symbols).
    :raises FileNotFoundError: if a collection's pattern matches no file.
    :return df: columns ``gene``, ``collection``, ``term_id``, ``term_name``
        (one row per gene-in-term; ``term_id`` == ``term_name`` == the set name).
    """
    import glob
    rows = []
    for collection, spec in gmt_paths.items():
        paths = list(spec) if isinstance(spec, (list, tuple)) else glob.glob(str(spec))
        if not paths:
            raise FileNotFoundError(f'no .gmt for collection {collection!r} matching {spec!r}')
        for path in paths:
            with open(path) as fh:
                for line in fh:
                    parts = line.rstrip('\n').split('\t')
                    if len(parts) < 3:
                        continue
                    term, _desc, *genes = parts
                    for g in genes:
                        if g:
                            rows.append((g.upper() if gene_upper else g, collection, term, term))
    return pd.DataFrame(rows, columns=['gene', 'collection', 'term_id', 'term_name'])


def mean_logfc_rank(df_raw, compounds, *, compound_col='compound', gene_col='genes',
                    logfc_col='logfc', gene_upper=True):
    """Mean per-gene logFC across a set of compounds — the 'mean proteome change'
    of a signature cluster, as a signed ranking for :func:`gsea_preranked`.

    :param df df_raw: per-(compound, gene) differential table.
    :param iterable compounds: compound ids defining the cluster.
    :param bool gene_upper: upper-case gene symbols (match the gene-set table).
    :return Series: index = gene, value = mean logFC across the cluster.
    """
    sub = df_raw[df_raw[compound_col].isin(set(compounds))]
    r = sub.groupby(gene_col)[logfc_col].mean()
    if gene_upper:
        r.index = r.index.astype(str).str.upper()
        r = r.groupby(level=0).mean()
    return r.dropna()


def _term_members(gene2term, collections, universe):
    """{(collection, term_id, term_name): frozenset(genes ∩ universe)} restricted
    to ``collections`` and the gene ``universe`` (set)."""
    g = gene2term[gene2term['collection'].isin(collections) & gene2term['gene'].isin(universe)]
    out = {}
    for key, sub in g.groupby(['collection', 'term_id', 'term_name'], sort=False):
        out[key] = frozenset(sub['gene'])
    return out


def ora_enrichment(gene_set, background, gene2term, *,
                   collections=('GO_BP', 'Reactome'),
                   min_overlap=3, max_term_size=500, fdr=None, top_n=None):
    """Over-representation analysis via the **hypergeometric test** (one-tailed
    Fisher's exact): is each GO/Reactome term over-represented in ``gene_set``
    vs ``background``?

    Operates on a *thresholded* set (e.g. the significant-down genes of a
    volcano). The background should be the **measured proteome** — using the
    whole genome inflates membrane/secreted terms. Per collection the universe
    ``N`` is the background genes carrying ≥1 annotation in that collection, and
    ``n`` the gene_set genes within it; ``K``/``k`` are the term's hits in
    background / gene_set. p = ``hypergeom.sf(k-1, N, K, n)``; BH-FDR is pooled
    across all tested terms.

    :param gene_set: iterable of query genes (one direction at a time).
    :param background: iterable of measured genes (the universe).
    :param df gene2term: long table (gene, collection, term_id, term_name).
    :param collections: which annotation collections to test.
    :param int min_overlap: drop terms with < this many query hits (k).
    :param int max_term_size: drop terms broader than this (K) — generic noise.
    :param float fdr: if given, keep only rows with q <= fdr.
    :param int top_n: if given, return only the top_n by p-value.
    :return df: columns collection, term_id, term_name, k, K, n, N, p, fdr,
        overlap_genes — sorted by p-value.
    """
    from scipy.stats import hypergeom
    bg = set(background)
    gs = set(gene_set) & bg
    rows = []
    for coll in collections:
        members = _term_members(gene2term, [coll], bg)
        annot_bg = set().union(*members.values()) if members else set()
        N = len(annot_bg)
        n = len(gs & annot_bg)
        if N == 0 or n == 0:
            continue
        for (c, tid, tname), genes in members.items():
            K = len(genes)
            if K > max_term_size:
                continue
            k = len(genes & gs)
            if k < min_overlap:
                continue
            p = float(hypergeom.sf(k - 1, N, K, n))
            rows.append((c, tid, tname, k, K, n, N, p, sorted(genes & gs)))
    if not rows:
        return pd.DataFrame(columns=['collection', 'term_id', 'term_name',
                                     'k', 'K', 'n', 'N', 'p', 'fdr', 'overlap_genes'])
    out = pd.DataFrame(rows, columns=['collection', 'term_id', 'term_name',
                                      'k', 'K', 'n', 'N', 'p', 'overlap_genes'])
    out['fdr'] = _bh_fdr(out['p'].values)
    out = out.sort_values('p').reset_index(drop=True)
    out = out[['collection', 'term_id', 'term_name', 'k', 'K', 'n', 'N', 'p', 'fdr', 'overlap_genes']]
    if fdr is not None:
        out = out[out['fdr'] <= fdr].reset_index(drop=True)
    if top_n is not None:
        out = out.head(top_n).reset_index(drop=True)
    return out


def _running_es(pos, w, N):
    """Weighted GSEA running enrichment score. ``pos`` = ascending member
    positions in the ranked list, ``w`` = |stat| weights (len N). Returns
    (ES, peak_index)."""
    k = pos.size
    inc = np.zeros(N)
    inc[pos] = w[pos]
    s = inc.sum()
    if s == 0:
        return 0.0, 0
    inc /= s
    dec = np.full(N, 1.0 / (N - k))
    dec[pos] = 0.0
    run = np.cumsum(inc - dec)
    peak = int(np.argmax(np.abs(run)))
    return float(run[peak]), peak


def _null_es_for_size(k, n_perm, w, rng):
    """Vectorised null ES for random gene sets of size ``k`` against weights
    ``w`` — the null depends only on size, so callers cache by ``k``."""
    N = w.size
    rand = rng.random((n_perm, N))
    sel = np.argpartition(rand, k - 1, axis=1)[:, :k]          # n_perm random size-k sets
    rows = np.repeat(np.arange(n_perm), k)
    cols = sel.ravel()
    inc = np.zeros((n_perm, N))
    inc[rows, cols] = w[cols]
    inc /= inc.sum(axis=1, keepdims=True)
    dec = np.full((n_perm, N), 1.0 / (N - k))
    dec[rows, cols] = 0.0
    run = np.cumsum(inc - dec, axis=1)
    idx = np.argmax(np.abs(run), axis=1)
    return run[np.arange(n_perm), idx]


def gsea_preranked(ranks, gene2term, *,
                   collections=('GO_BP', 'Reactome'),
                   min_size=10, max_size=300, n_perm=1000,
                   weight=1.0, seed=0, fdr=None, top_n=None):
    """**GSEA-preranked** (Subramanian 2005), threshold-free: rank *all* measured
    genes by a signed statistic and test whether each term is concentrated at
    the top (induced) or bottom (suppressed) of the ranking. Catches coordinated
    subtle shifts (a whole complex nudged down) that no single gene clears the
    significance cutoff for — the complement to :func:`ora_enrichment`.

    Weighted running ES (``weight``=1). Significance from a **size-matched
    permutation null** (random gene sets of equal size; the null depends only on
    size, so it is computed once per size and reused). NES = ES / mean(|same-sign
    null|); nominal p = fraction of same-sign null with |ES| ≥ |observed|;
    BH-FDR across tested terms.

    :param Series ranks: index = gene, value = signed statistic (e.g.
        ``sign(logfc) * -log10(pvalue)``) over the measured proteome.
    :param df gene2term: long table (gene, collection, term_id, term_name).
    :param int min_size, max_size: term size bounds (genes present in ranking).
    :param int n_perm: permutations for the null (1000 default).
    :param float weight: ES weighting exponent on |stat| (GSEA default 1).
    :param int seed: RNG seed (reproducible).
    :param float fdr: if given, keep only rows with q <= fdr.
    :param int top_n: if given, return only the top_n by |NES|.
    :return df: collection, term_id, term_name, size, ES, NES, p, fdr,
        direction ('up'/'down'), leading_edge — sorted by p then |NES|.
    """
    ranks = pd.Series(ranks).dropna().sort_values(ascending=False)
    genes_sorted = list(ranks.index)
    pos_of = {g: i for i, g in enumerate(genes_sorted)}
    w = np.abs(ranks.values.astype(float)) ** weight
    N = len(genes_sorted)
    universe = set(genes_sorted)
    members = _term_members(gene2term, collections, universe)

    rng = np.random.default_rng(seed)
    null_cache = {}
    rows = []
    for (coll, tid, tname), genes in members.items():
        size = len(genes)
        if size < min_size or size > max_size:
            continue
        pos = np.sort(np.fromiter((pos_of[g] for g in genes), dtype=int, count=size))
        es, peak = _running_es(pos, w, N)
        if size not in null_cache:
            null_cache[size] = _null_es_for_size(size, n_perm, w, rng)
        null = null_cache[size]
        same = null[null > 0] if es >= 0 else null[null < 0]
        if same.size == 0:
            nes, p = np.nan, 1.0
        else:
            nes = es / np.abs(same).mean()
            p = (np.sum(np.abs(same) >= abs(es)) + 1) / (same.size + 1)
        # leading edge = members driving the peak
        if es >= 0:
            le = [genes_sorted[i] for i in pos if i <= peak]
        else:
            le = [genes_sorted[i] for i in pos if i >= peak]
        rows.append((coll, tid, tname, size, es, nes, p,
                     'up' if es >= 0 else 'down', le))
    if not rows:
        return pd.DataFrame(columns=['collection', 'term_id', 'term_name', 'size',
                                     'ES', 'NES', 'p', 'fdr', 'direction', 'leading_edge'])
    out = pd.DataFrame(rows, columns=['collection', 'term_id', 'term_name', 'size',
                                      'ES', 'NES', 'p', 'direction', 'leading_edge'])
    out['fdr'] = _bh_fdr(out['p'].values)
    out = out.sort_values(['p', 'NES'], key=lambda s: s if s.name != 'NES' else -s.abs())
    out = out.reset_index(drop=True)
    out = out[['collection', 'term_id', 'term_name', 'size', 'ES', 'NES', 'p',
               'fdr', 'direction', 'leading_edge']]
    if fdr is not None:
        out = out[out['fdr'] <= fdr].reset_index(drop=True)
    if top_n is not None:
        out = out.head(top_n).reset_index(drop=True)
    return out


def _function_enrich_one(cmpd, sub, g2cat, categories, *,
                         gene_col, logfc_col, p_col, sig_col,
                         n_perm, seed, min_overlap, run_ora, run_gsea):
    """Per-compound function-level enrichment (module-level so joblib pickles it
    cleanly). Collapses plate replicates per gene, then scores each functional
    category with ORA (on the significant down/up sets) and GSEA-preranked
    (signed -log10 p). Returns one row per category for this compound, or None."""
    sub = sub.dropna(subset=[gene_col, logfc_col, p_col])
    if sub.empty:
        return None
    a = (sub.groupby(gene_col)
            .agg(logfc=(logfc_col, 'mean'), pvalue=(p_col, 'min'), sig=(sig_col, 'max'))
            .reset_index())
    bg = set(a[gene_col])
    down = set(a.loc[(a['sig'] > 0) & (a['logfc'] < 0), gene_col])
    up = set(a.loc[(a['sig'] > 0) & (a['logfc'] > 0), gene_col])
    rec = {c: {'compound': cmpd, 'function': c, 'n_down': 0, 'n_up': 0,
               'ora_down_fdr': np.nan, 'ora_up_fdr': np.nan, 'gsea_NES': np.nan,
               'gsea_fdr': np.nan, 'gsea_direction': None, 'n_measured': len(bg)}
           for c in categories}

    g2c = dict(zip(g2cat['gene'], g2cat['term_name']))
    for g in down:
        c = g2c.get(g)
        if c in rec:
            rec[c]['n_down'] += 1
    for g in up:
        c = g2c.get(g)
        if c in rec:
            rec[c]['n_up'] += 1

    if run_ora:
        if down:
            od = ora_enrichment(down, bg, g2cat, collections=('Function',),
                                min_overlap=min_overlap, max_term_size=10 ** 9)
            for _, r in od.iterrows():
                if r['term_name'] in rec:
                    rec[r['term_name']]['ora_down_fdr'] = r['fdr']
        if up:
            ou = ora_enrichment(up, bg, g2cat, collections=('Function',),
                                min_overlap=min_overlap, max_term_size=10 ** 9)
            for _, r in ou.iterrows():
                if r['term_name'] in rec:
                    rec[r['term_name']]['ora_up_fdr'] = r['fdr']
    if run_gsea:
        ranks = pd.Series((np.sign(a['logfc']) * -np.log10(a['pvalue'].clip(lower=1e-300))).values,
                          index=a[gene_col])
        gs = gsea_preranked(ranks, g2cat, collections=('Function',),
                            min_size=5, max_size=10 ** 9, n_perm=n_perm, seed=seed)
        for _, r in gs.iterrows():
            if r['term_name'] in rec:
                rec[r['term_name']]['gsea_NES'] = r['NES']
                rec[r['term_name']]['gsea_fdr'] = r['fdr']
                rec[r['term_name']]['gsea_direction'] = r['direction']
    return pd.DataFrame(list(rec.values()))


def function_enrichment_all(df_raw, gene_category, *,
                            compound_col='compound', gene_col='genes',
                            logfc_col='logfc', p_col='pvalue', sig_col='significant',
                            n_perm=1000, n_jobs=8, run_ora=True, run_gsea=True,
                            min_overlap=3, seed=0, drop_other=True, verbose=True):
    """Per-compound enrichment of the coarse **functional categories**, for every
    compound in ``df_raw`` — parallelised across compounds with joblib.

    For each compound: collapse plate replicates per gene (mean logfc / min
    pvalue / significant-if-any), then score every function with ORA
    (hypergeometric on the significant down/up sets, measured proteome as
    background) and GSEA-preranked (signed -log10 p, threshold-free). Both FDRs
    are BH-corrected across the ~15 functions within each compound.

    :param df df_raw: per-(compound, gene[, plate]) table with ``compound_col``,
        ``gene_col``, ``logfc_col``, ``p_col``, ``sig_col``.
    :param dict gene_category: ``{gene: function}`` from :func:`categorize_genes`.
    :param int n_perm: GSEA permutations per compound (1000 default; 500 ~2x faster).
    :param int n_jobs: parallel workers (joblib loky).
    :param bool run_ora, run_gsea: toggle either test.
    :param bool drop_other: drop the ``'Other'`` category rows from the output.
    :return df: tidy ``compound × function`` table — columns ``compound``,
        ``function``, ``n_down``, ``n_up``, ``ora_down_fdr``, ``ora_up_fdr``,
        ``gsea_NES``, ``gsea_fdr``, ``gsea_direction``, ``n_measured``.
    """
    from joblib import Parallel, delayed
    import contextlib
    import joblib

    g2cat = gene_category_long(gene_category)
    categories = sorted(g2cat['term_name'].unique())
    groups = [(c, g[[gene_col, logfc_col, p_col, sig_col]])
              for c, g in df_raw[[compound_col, gene_col, logfc_col, p_col, sig_col]]
              .groupby(compound_col)]

    @contextlib.contextmanager
    def _tqdm_joblib(pbar):
        class _Cb(joblib.parallel.BatchCompletionCallBack):
            def __call__(self, *a, **k):
                pbar.update(n=self.batch_size)
                return super().__call__(*a, **k)
        old = joblib.parallel.BatchCompletionCallBack
        joblib.parallel.BatchCompletionCallBack = _Cb
        try:
            yield pbar
        finally:
            joblib.parallel.BatchCompletionCallBack = old
            pbar.close()

    def _run():
        return Parallel(n_jobs=n_jobs)(
            delayed(_function_enrich_one)(
                c, sub, g2cat, categories,
                gene_col=gene_col, logfc_col=logfc_col, p_col=p_col, sig_col=sig_col,
                n_perm=n_perm, seed=seed, min_overlap=min_overlap,
                run_ora=run_ora, run_gsea=run_gsea)
            for c, sub in groups)

    if verbose:
        with _tqdm_joblib(tqdm(total=len(groups), desc='function enrichment', unit='cmp')):
            results = _run()
    else:
        results = _run()

    out = pd.concat([r for r in results if r is not None], ignore_index=True)
    if drop_other:
        out = out[out['function'] != 'Other'].reset_index(drop=True)
    return out


def plot_function_enrichment(df, *, nes_col='gsea_NES', fdr_col='gsea_fdr',
                             label_col='function', sig=0.05,
                             show_counts=False, down_count_col='n_down',
                             up_count_col='n_up',
                             down_color='#1f77b4', up_color='#d62728',
                             ns_color='#cfcfcf', ax=None, title=None,
                             width=7, height=None):
    """Diverging **lollipop** of per-function enrichment for ONE compound — a
    readable replacement for the flat enrichment table.

    Each function is a stem from 0 to its GSEA NES, sorted so the most
    suppressed sit at the bottom and the most induced at the top. Colour encodes
    direction (suppressed = ``down_color``, induced = ``up_color``); bars are
    full-colour + dotted ``*`` when significant (``fdr_col < sig``) and faded
    grey otherwise, so the eye goes straight to the real signal.

    :param df df: one compound's rows from :func:`function_enrichment_all`
        (or the ``func_enrich`` table) — needs ``label_col``, ``nes_col``,
        ``fdr_col``.
    :param float sig: FDR threshold for the "significant" styling.
    :param bool show_counts: annotate each bar with ``n_down↓ n_up↑`` (the
        significant-gene counts) just above the stem; bars with both zero are
        left unlabelled to reduce clutter. Needs ``down_count_col`` /
        ``up_count_col`` on ``df``.
    :param Axes ax: draw into an existing Axes; new figure if ``None``.
    :return Axes: the axis drawn into.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    has_counts = show_counts and {down_count_col, up_count_col}.issubset(df.columns)
    keep = [label_col, nes_col, fdr_col] + ([down_count_col, up_count_col] if has_counts else [])
    d = df[keep].dropna(subset=[nes_col]).copy()
    d = d.sort_values(nes_col).reset_index(drop=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(width, height or max(3.0, 0.4 * len(d))), dpi=110)

    for yi, r in d.iterrows():
        nes, fdr = r[nes_col], r[fdr_col]
        signif = pd.notna(fdr) and fdr < sig
        base = up_color if nes >= 0 else down_color
        col = base if signif else ns_color
        ax.plot([0, nes], [yi, yi], color=col, lw=2, alpha=0.9 if signif else 0.55, zorder=1)
        ax.scatter([nes], [yi], s=95 if signif else 40, color=col,
                   edgecolor='black' if signif else 'none', lw=0.8, zorder=2)
        if signif:
            ax.text(nes + (0.05 if nes >= 0 else -0.05), yi, '*', fontsize=14,
                    fontweight='bold', va='center', ha='left' if nes >= 0 else 'right')
        if has_counts:
            nd = 0 if pd.isna(r[down_count_col]) else int(r[down_count_col])
            nu = 0 if pd.isna(r[up_count_col]) else int(r[up_count_col])
            if nd or nu:
                ax.text(nes / 2, yi + 0.30, f'{nd}↓ {nu}↑', ha='center',
                        va='bottom', fontsize=6.5, color='#333')

    ax.axvline(0, color='#444', lw=0.8)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d[label_col])
    ax.set_xlabel('GSEA NES   (← suppressed     induced →)')
    m = max(abs(d[nes_col].min()), abs(d[nes_col].max())) * 1.18
    ax.set_xlim(-m, m)
    ax.grid(axis='x', ls=':', alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title or 'Per-function enrichment')
    ax.legend(handles=[
        Line2D([0], [0], marker='o', color='w', markerfacecolor=down_color,
               markeredgecolor='black', markersize=8, label=f'suppressed (FDR<{sig:g})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=up_color,
               markeredgecolor='black', markersize=8, label=f'induced (FDR<{sig:g})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=ns_color,
               markersize=7, label='n.s.'),
    ], loc='lower right', fontsize=8, frameon=False)
    plt.tight_layout()
    return ax


def select_strong_signature_compounds(
        func_enrich_all, MS, *,
        activity_bins=('Low (2-10)', 'Medium (11-25)', 'High (>25)'),
        max_abs_nes=2.0, nes_col='gsea_NES', compound_col='compound',
        activity_col='activity', verbose=True):
    """
    Restrict the per-(compound, function) enrichment table to compounds with a
    **strong, well-defined cell signature** — the cohort for the
    structure↔cell-state analysis (signature clustering + chemistry→class ML).
    Weak/diffuse compounds otherwise contribute near-noise NES vectors that blur
    the very association being tested.

    A compound qualifies only if BOTH hold:

      1. **Response-magnitude floor** — its MS ``activity_col`` is in
         ``activity_bins`` (``ndown ≥ 2`` by default), dropping Silent / Single.
      2. **Dominant signature axis** — its peak ``|NES|`` across functions is
         ``≥ max_abs_nes``, i.e. the signature has a clear leading direction.

    Deliberately **not** gated on ``gsea_fdr``: GSEA-preranked flags a
    "significant" function for ~all compounds (including Silent), so the FDR
    can't separate signal from noise here; magnitude + peak NES can.

    :param df func_enrich_all: tidy output of :func:`function_enrichment_all`.
    :param df MS: unified MS metadata (``compound`` | ``activity`` | …).
    :param activity_bins: MS activity labels to keep.
    :param float max_abs_nes: minimum peak ``|NES|`` for a compound to qualify.
    :param str nes_col: GSEA NES column in ``func_enrich_all``.
    :param str compound_col: compound id column (in both frames).
    :param str activity_col: activity column in ``MS``.
    :param bool verbose: print aggregate before/after counts (no compound IDs).
    :return: row subset of ``func_enrich_all`` for the qualifying compounds.
    """
    active = set(MS.loc[MS[activity_col].isin(list(activity_bins)), compound_col])
    peak = func_enrich_all.groupby(compound_col)[nes_col].apply(
        lambda s: np.nanmax(np.abs(s.to_numpy())) if s.notna().any() else np.nan)
    strong = set(peak.index[peak >= max_abs_nes])
    keep = active & strong
    out = func_enrich_all[func_enrich_all[compound_col].isin(keep)]
    if verbose:
        n_in, n_out = func_enrich_all[compound_col].nunique(), out[compound_col].nunique()
        print(f'> strong-signature cohort: activity in {list(activity_bins)} '
              f'AND max|NES| >= {max_abs_nes}')
        print(f'  {n_in:,} -> {n_out:,} compounds '
              f'(magnitude floor: {len(active):,} | peak-NES: {len(strong):,})')
    return out


def label_signature_clusters(means, prefix='C'):
    """
    Name each signature cluster by its single most-extreme function (largest
    ``|mean NES|``) with a direction arrow — e.g. ``C0: Cell cycle ↓``.

    Replaces the older ``down {idxmin} | up {idxmax}`` two-sided label. On a
    dominant single up/down axis (small K) the clusters are mirror images, so the
    secondary pole (e.g. 'Transport / vesicle') appears as ``up`` in one cluster
    and ``down`` in the other and reads as noise; the strongest pole is the
    defining phenotype. K-agnostic: one label per row of ``means``.

    :param df means: cluster × function mean-NES table (index = cluster id), as
        produced by ``NES.groupby(labels).mean()``.
    :param str prefix: cluster-id prefix (``C`` -> ``C0``, ``C1`` …).
    :return: dict ``{cluster_id: label}`` keyed by the index of ``means``.
    """
    def _dom(row):
        f = row.abs().idxmax()                                 # strongest |NES| function
        return f"{f.split(' / ')[0]} {'↓' if row[f] < 0 else '↑'}"
    return {c: f'{prefix}{c}: {_dom(means.loc[c])}' for c in means.index}


def signature_matrix_from_enrichment(func_enrich_all, *, value_col='gsea_NES',
                                     compound_col='compound', func_col='function',
                                     fill=0.0):
    """Pivot :func:`function_enrichment_all` output into a compound × function
    **fingerprint matrix** — each compound a row, each functional category a
    column, value = ``value_col`` (GSEA NES by default). This is the per-compound
    "cell signature" used for similarity. Missing function/compound cells (e.g. a
    function dropped for a small measured set) are filled with ``fill`` (0 =
    neutral NES).

    :param df func_enrich_all: tidy output of :func:`function_enrichment_all`.
    :return df: index = compound, columns = function, values = NES.
    """
    M = func_enrich_all.pivot_table(index=compound_col, columns=func_col, values=value_col)
    return M.fillna(fill)


def compound_distance_matrix(features, *, metric='cosine', compound_col=None,
                             exclude_self=True):
    """Pairwise compound × compound **distance** matrix (smaller = more similar),
    in the same DataFrame layout as ``Rdkit_tools.get_*_distance_matrix`` so it
    feeds straight into ``Rdkit_tools.get_NN_from_dist_matrix(d, top=N)``.

    Works on any per-compound feature matrix — the functional fingerprint from
    :func:`signature_matrix_from_enrichment` (cosine on the 15-D NES vector =
    "same cell signature"), or a gene-level logfc table (use ``metric='correlation'``
    for a CMap-style connectivity distance).

    ``cosine`` distance (``1 - cosine_similarity``) is the default: it compares
    the *pattern* of up/down functions and is invariant to overall signature
    magnitude, so a strong and a mild proliferation-arrest compound still score
    as near neighbours.

    :param features: either a DataFrame indexed by compound (feature columns
        only), or one with a ``compound_col`` column + feature columns.
    :param str metric: any ``sklearn.metrics.pairwise_distances`` metric
        (``'cosine'``, ``'euclidean'``, ``'correlation'``, ...).
    :param str compound_col: name of the compound-id column if ``features`` isn't
        already indexed by compound; ``None`` -> use the index.
    :param bool exclude_self: set the diagonal to NaN so a compound's own row is
        dropped from nearest-neighbour queries (NaN sorts last in
        ``get_NN_from_dist_matrix``).
    :return df: square distance matrix, index = columns = compound ids.
    """
    from sklearn.metrics import pairwise_distances
    if compound_col is not None and compound_col in getattr(features, 'columns', []):
        idx = list(features[compound_col])
        X = features.drop(columns=[compound_col]).to_numpy(dtype=float)
    else:
        idx = list(features.index)
        X = features.to_numpy(dtype=float)
    D = pairwise_distances(X, metric=metric)
    if exclude_self:
        np.fill_diagonal(D, np.nan)          # fill on the writable ndarray
    return pd.DataFrame(D, index=idx, columns=idx)


def per_class_report(y_true, y_pred, proba, classes, names=None, sep_width=82):
    """One-vs-rest per-class metrics (Accuracy / F1 / ROC_auc / PR_auc / MCC) plus
    a MACRO average, printed in the project's standard format::

        > <label>:	 Accuracy: .., F1: .., ROC_auc: .., PR_auc: .., MCC: ..
        ----
        >> MACRO:	 Accuracy: .., F1: .., ROC_auc: .., PR_auc: .., MCC: ..

    Each class is scored as a binary one-vs-rest problem. ``proba`` columns must
    align to ``classes`` order (e.g. from ``cross_val_predict(method='predict_proba')``
    or ``clf.predict_proba``). ``names`` optionally maps class -> display label.

    :param y_true, y_pred: arrays of class labels.
    :param proba: (n_samples, n_classes) probability matrix aligned to ``classes``.
    :param classes: ordered class labels matching ``proba`` columns.
    :param dict names: optional {class: display label}.
    :return df: per-class + MACRO metrics table (also printed).
    """
    from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                                 average_precision_score, matthews_corrcoef)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sep = '-' * sep_width
    rows = []
    for i, c in enumerate(classes):
        yt = (y_true == c).astype(int)
        yp = (y_pred == c).astype(int)
        pc = proba[:, i]
        a = accuracy_score(yt, yp)
        f = f1_score(yt, yp, zero_division=0)
        r = roc_auc_score(yt, pc) if 0 < yt.sum() < len(yt) else float('nan')
        p = average_precision_score(yt, pc) if yt.sum() > 0 else float('nan')
        m = matthews_corrcoef(yt, yp) if yt.sum() > 0 else float('nan')
        lab = (names or {}).get(c, c)
        print(f'> {lab}:\t Accuracy: {a:.2f}, F1: {f:.2f}, ROC_auc: {r:.2f}, PR_auc: {p:.2f}, MCC: {m:.2f}')
        print(sep)
        rows.append({'class': lab, 'Accuracy': a, 'F1': f, 'ROC_auc': r, 'PR_auc': p, 'MCC': m})
    out = pd.DataFrame(rows)
    macro = out[['Accuracy', 'F1', 'ROC_auc', 'PR_auc', 'MCC']].mean()
    print(sep)
    print(f">> MACRO:\t Accuracy: {macro['Accuracy']:.2f}, F1: {macro['F1']:.2f}, "
          f"ROC_auc: {macro['ROC_auc']:.2f}, PR_auc: {macro['PR_auc']:.2f}, MCC: {macro['MCC']:.2f}")
    return out


def plot_volcano_significant(df, uniquecontrast, gene,
                             *,
                             key='uniquecontrast',
                             sig_col='significant',
                             fc_thresh=1.0, p_thresh=0.05,
                             xmin=-5.0, xmax=5.0,
                             figsize=(6, 6), dpi=100,
                             up_color='#008bfb', down_color='#ff0051',
                             ns_color='lightgrey',
                             gene_category=None, category_colors=None,
                             ax=None, title=None, top_n=0):
    """
    Volcano for a single experiment (``uniquecontrast``), colouring ONLY the
    targets flagged *significant* — up (logfc > 0) in ``up_color``, down
    (logfc < 0) in ``down_color`` — with every other gene left grey. ``gene``
    is ringed + annotated so you can see where the target of interest lands.

    Significance is read from the ``sig_col`` column when present (e.g.
    ``FBX_MEASURE``'s ``significant`` 0/1 flag); if that column is absent it
    falls back to ``|logfc| >= fc_thresh & pvalue <= p_thresh``. The dashed
    reference lines always reflect ``fc_thresh`` / ``p_thresh``.

    Sibling of :func:`plot_volcano`, but keyed on ``uniquecontrast`` (one
    experiment) instead of ``compound``, and gating colour on the significance
    flag rather than the thresholds.

    :param df df: long table with ``key``, ``genes``, ``logfc``, ``pvalue``
        (optionally ``sig_col``). For the FBX data this is ``FBX_MEASURE``.
    :param str uniquecontrast: the experiment id to plot (value in ``key``).
    :param str gene: gene symbol to ring/annotate; ``None`` -> no highlight
        (compound-level view); a symbol absent from the data is silently skipped.
    :param str key: column identifying the experiment (default ``'uniquecontrast'``).
    :param str sig_col: significance-flag column; threshold fallback if missing.
    :param float fc_thresh, p_thresh: thresholds for the dashed guides (and the
        significance fallback when ``sig_col`` is absent).
    :param float xmin, xmax: x-axis (logfc) limits.
    :param str up_color, down_color, ns_color: dot colours (direction mode).
    :param dict gene_category: optional ``{gene: category}`` map (e.g. from
        :func:`categorize_genes`). When given, significant points are coloured by
        functional *category* instead of red/blue up/down — direction is then
        encoded by marker shape (``^`` up, ``v`` down) and the legend lists the
        categories present (with counts). ``None`` -> classic up/down colouring.
    :param dict category_colors: ``{category: hex}`` palette (default
        ``CATEGORY_COLORS``); only used when ``gene_category`` is given.
    :param Axes ax: draw into an existing Axes; new figure if ``None``.
    :param str title: ``None`` -> default caption; ``''`` -> no title; else verbatim.
    :param int top_n: with ``gene=None``, label the ``top_n`` significant down genes, the
        highest ``-logfc * -log10 p`` first (adjustText), as :func:`plot_volcano` does. A volcano
        with no significant down gene gets no label. ``0`` -> no labels.
    :return df: per-gene aggregate (``genes``, ``logfc``, ``pvalue``,
        ``nlog10p``, ``significant``).
    """
    import matplotlib.pyplot as plt

    has_sig = sig_col in df.columns
    cols = ['genes', 'logfc', 'pvalue'] + ([sig_col] if has_sig else [])
    sub = df[df[key] == uniquecontrast][cols].dropna(subset=['genes', 'logfc', 'pvalue'])
    if sub.empty:
        print(f'> {uniquecontrast}: no rows for {key}')
        return None

    # collapse any duplicate gene rows (e.g. multiple protein groups): mean
    # logfc, min p-value, and significant-if-any across them.
    aggspec = {'logfc': ('logfc', 'mean'), 'pvalue': ('pvalue', 'min')}
    if has_sig:
        aggspec['significant'] = (sig_col, 'max')
    agg = sub.groupby('genes').agg(**aggspec).reset_index()
    agg['nlog10p'] = -np.log10(agg['pvalue'].clip(lower=1e-300))

    if 'significant' in agg.columns:
        sig = agg['significant'].astype(float) > 0
    else:
        sig = (agg['logfc'].abs() >= fc_thresh) & (agg['pvalue'] <= p_thresh)
        agg['significant'] = sig.astype(int)
    up   = sig & (agg['logfc'] > 0)
    down = sig & (agg['logfc'] < 0)
    ns   = ~sig

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    # non-significant background (both colouring modes)
    ax.scatter(agg.loc[ns, 'logfc'], agg.loc[ns, 'nlog10p'],
               s=8, c=ns_color, edgecolor='none', alpha=0.5,
               label=f'ns ({int(ns.sum())})')

    legend_handles = None
    if gene_category is not None:
        # colour-by-function: one colour per category, ^ = up / v = down
        from matplotlib.lines import Line2D
        cmap = category_colors or CATEGORY_COLORS
        cats = agg['genes'].map(lambda g: gene_category.get(g, 'Other'))
        # categories present among significant points, most-frequent first
        present = cats[sig].value_counts()
        for category in present.index:
            col = cmap.get(category, cmap.get('Other', '#cfcfcf'))
            cm = sig & (cats == category)
            ax.scatter(agg.loc[cm & (agg['logfc'] > 0), 'logfc'],
                       agg.loc[cm & (agg['logfc'] > 0), 'nlog10p'],
                       s=22, marker='^', c=col, edgecolor='none', alpha=0.9)
            ax.scatter(agg.loc[cm & (agg['logfc'] < 0), 'logfc'],
                       agg.loc[cm & (agg['logfc'] < 0), 'nlog10p'],
                       s=22, marker='v', c=col, edgecolor='none', alpha=0.9)
        legend_handles = [Line2D([0], [0], marker='o', linestyle='', markersize=6,
                                 color=cmap.get(c, '#cfcfcf'), label=f'{c} ({n})')
                          for c, n in present.items()]
        legend_handles += [
            Line2D([0], [0], marker='^', linestyle='', markersize=6,
                   color='#444', label='▲ up-modulated'),
            Line2D([0], [0], marker='v', linestyle='', markersize=6,
                   color='#444', label='▼ down-modulated'),
        ]
    else:
        ax.scatter(agg.loc[up, 'logfc'], agg.loc[up, 'nlog10p'],
                   s=12, c=up_color, edgecolor='none', alpha=0.9,
                   label=f'sig up ({int(up.sum())})')
        ax.scatter(agg.loc[down, 'logfc'], agg.loc[down, 'nlog10p'],
                   s=12, c=down_color, edgecolor='none', alpha=0.9,
                   label=f'sig down ({int(down.sum())})')

    # threshold guides
    ax.axhline(-np.log10(p_thresh), ls='--', lw=0.7, c='#888')
    ax.axvline(+fc_thresh,          ls='--', lw=0.7, c='#888')
    ax.axvline(-fc_thresh,          ls='--', lw=0.7, c='#888')

    # highlight target gene (gene=None -> no highlight, e.g. compound-level view)
    if gene is not None:
        tg = agg[agg['genes'] == gene]
        if tg.empty:
            print(f'> {gene} not measured in {uniquecontrast}')
        else:
            ax.scatter(tg['logfc'], tg['nlog10p'],
                       s=70, facecolor='none', edgecolor='black', lw=1.5, zorder=5)
            ax.annotate(gene,
                        xy=(tg['logfc'].iat[0], tg['nlog10p'].iat[0]),
                        xytext=(8, 6), textcoords='offset points',
                        fontsize=11, fontweight='bold',
                        arrowprops=dict(arrowstyle='-', lw=0.7))

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('logfc')
    ax.set_ylabel('-log10(p-value)')
    if title is None:
        title = f'{uniquecontrast}  ({len(agg):,} genes, {int(sig.sum())} significant)'
    ax.set_title(title)
    if legend_handles is not None:
        ax.legend(handles=legend_handles, loc='upper left',
                  bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False,
                  title='function', title_fontsize=8)
    else:
        ax.legend(loc='best', fontsize=8, frameon=False)
    plt.tight_layout()

    # gene=None: label the top_n significant down genes, the highest -logfc * -log10 p first
    if gene is None and top_n:
        from adjustText import adjust_text
        pool = agg[down].assign(score=lambda d: d['logfc'] * d['nlog10p'])
        top = pool[pool['logfc'] >= xmin].nsmallest(top_n, 'score')
        if (pool['logfc'] < xmin).any():
            print(f'> {(pool["logfc"] < xmin).sum()} down gene(s) left of xmin={xmin} get no label: lower xmin to show them')
        adjust_text([ax.text(x, y, g, fontsize=8) for g, x, y in zip(top['genes'], top['logfc'], top['nlog10p'])],
                    x=agg['logfc'].to_numpy(), y=agg['nlog10p'].to_numpy(), ax=ax,
                    arrowprops=dict(arrowstyle='-', lw=0.5, color='#555'))
    return agg


def _build_gene_patents_html_map(gene_patents_df, top_n, depmap_url_template):
    """Build {gene: <html>} for the per-gene patents panel.

    Expects a DataFrame with columns ``gene``, ``Company``, ``Patent Number``
    (``Year`` optional, used only for sort). Returns an empty dict if the
    input is None or missing the required columns. Caller serialises the
    dict to JSON and injects it as a global ``window.__GENE_PATENTS__``.
    """
    if gene_patents_df is None or gene_patents_df.empty:
        return {}
    required = {'gene', 'Company', 'Patent Number'}
    if not required.issubset(gene_patents_df.columns):
        return {}

    out = {}
    has_year = 'Year' in gene_patents_df.columns
    sort_cols = ['gene', 'Year'] if has_year else ['gene']
    asc       = [True, False]    if has_year else [True]
    df = (gene_patents_df.dropna(subset=['gene'])
                          .sort_values(sort_cols, ascending=asc, na_position='last'))
    for gene, grp in df.groupby('gene', sort=False):
        rows_html = []
        for _, r in grp.head(top_n).iterrows():
            comp  = str(r.get('Company', '')) or '—'
            patno = str(r.get('Patent Number', '')) or '—'
            yr    = ''
            if has_year and pd.notna(r.get('Year')):
                try:
                    yr = f' <span style="color:#999;">({int(r["Year"])})</span>'
                except Exception:
                    yr = ''
            rows_html.append(
                f'<tr><td style="padding-right:8px;font-weight:600;">{comp}</td>'
                f'<td style="font-family:ui-monospace,monospace;color:#333;">{patno}{yr}</td></tr>'
            )
        if not rows_html:
            continue
        depmap = depmap_url_template.format(gene=gene)
        out[gene] = (
            f'<div class="pat-header">'
            f'<span class="pat-gene">{gene}</span>'
            f' <a class="pat-depmap" href="{depmap}" target="_blank" '
            f'rel="noopener" title="open in DepMap">DepMap ↗</a>'
            f'</div>'
            f'<table class="pat-table"><tbody>{"".join(rows_html)}</tbody></table>'
        )
    return out


def _volcano_svg_string(df, uniquecontrast, gene,
                        *,
                        key='uniquecontrast', sig_col='significant',
                        fc_thresh=1.0, p_thresh=0.05,
                        xmin=-8.0, xmax=8.0, size_px=350,
                        up_color='#008bfb', down_color='#ff0051', ns_color='lightgrey'):
    """
    Render the significant-only volcano (one ``uniquecontrast``) to an *interactive*
    SVG string. The dense non-significant cloud is rasterised (keeps the file small),
    while each significant point is a vector marker carrying a ``<title>`` (gene
    name) so a browser shows a native hover tooltip — like the 3D dots. The target
    ``gene`` is ringed + annotated. Returns ``''`` on empty/failure.
    """
    import io
    import xml.etree.ElementTree as ET
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    has_sig = sig_col in df.columns
    cols = ['genes', 'logfc', 'pvalue'] + ([sig_col] if has_sig else [])
    sub = df[df[key] == uniquecontrast][cols].dropna(subset=['genes', 'logfc', 'pvalue'])
    if sub.empty:
        return ''
    aggspec = {'logfc': ('logfc', 'mean'), 'pvalue': ('pvalue', 'min')}
    if has_sig:
        aggspec['significant'] = (sig_col, 'max')
    agg = sub.groupby('genes').agg(**aggspec).reset_index()
    agg['nlog10p'] = -np.log10(agg['pvalue'].clip(lower=1e-300))
    if 'significant' in agg.columns:
        sig = agg['significant'].astype(float) > 0
    else:
        sig = (agg['logfc'].abs() >= fc_thresh) & (agg['pvalue'] <= p_thresh)
    up = sig & (agg['logfc'] > 0)
    down = sig & (agg['logfc'] < 0)
    ns = ~sig

    fig, ax = plt.subplots(figsize=(size_px / 100, size_px / 100), dpi=100)
    gid2gene = {}
    try:
        # rasterised grey background (one image inside the SVG, not thousands of nodes)
        ax.scatter(agg.loc[ns, 'logfc'], agg.loc[ns, 'nlog10p'], s=6, c=ns_color,
                   edgecolor='none', alpha=0.5, rasterized=True, zorder=1)
        i = 0
        for mask, color in [(down, down_color), (up, up_color)]:
            for _, r in agg.loc[mask].iterrows():
                gid = f'sig{i}'
                sc = ax.scatter([r['logfc']], [r['nlog10p']], s=14, c=color,
                                edgecolor='none', zorder=3)
                sc.set_gid(gid)
                gid2gene[gid] = str(r['genes'])
                i += 1
        ax.axhline(-np.log10(p_thresh), ls='--', lw=0.7, c='#888')
        ax.axvline(+fc_thresh, ls='--', lw=0.7, c='#888')
        ax.axvline(-fc_thresh, ls='--', lw=0.7, c='#888')
        tg = agg[agg['genes'] == gene]
        if not tg.empty:
            ax.scatter(tg['logfc'], tg['nlog10p'], s=70, facecolor='none',
                       edgecolor='black', lw=1.5, zorder=5)
            ax.annotate(gene, xy=(tg['logfc'].iat[0], tg['nlog10p'].iat[0]),
                        xytext=(8, 6), textcoords='offset points',
                        fontsize=11, fontweight='bold',
                        arrowprops=dict(arrowstyle='-', lw=0.7))
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel('logfc')
        ax.set_ylabel('-log10(p-value)')
        ax.set_title('')   # the panel labels the volcano in HTML
        buf = io.StringIO()
        fig.savefig(buf, format='svg', bbox_inches='tight')
    except Exception:
        plt.close(fig)
        return ''
    plt.close(fig)

    # inject <title>gene</title> into each significant point's <g id="sig*">
    try:
        ET.register_namespace('', 'http://www.w3.org/2000/svg')
        root = ET.fromstring(buf.getvalue())
        ns_uri = '{http://www.w3.org/2000/svg}'
        for el in root.iter():
            gid = el.get('id')
            if gid in gid2gene:
                t = ET.SubElement(el, ns_uri + 'title')
                t.text = gid2gene[gid]
                el.insert(0, t)
        return ET.tostring(root, encoding='unicode')
    except Exception:
        return buf.getvalue()


def _volcano_render_worker(args):
    """Module-level worker used by `plot_target_3d` when `n_jobs > 1`.

    At module level so loky/cloudpickle can serialise it by reference. Receives a
    small pre-sliced per-key DataFrame instead of the full source. Returns a
    base64 PNG, or — when ``significant`` is set — an interactive SVG string.
    """
    import io, base64
    import matplotlib
    matplotlib.use('Agg')  # headless backend in workers
    import matplotlib.pyplot as plt
    gene, compound, sub, size_px, xmin, xmax = args[:6]
    significant = args[6] if len(args) > 6 else False
    if significant:
        return _volcano_svg_string(sub, compound, gene, key='compound',
                                   sig_col='significant',
                                   xmin=xmin, xmax=xmax, size_px=size_px)
    fig, ax = plt.subplots(figsize=(size_px / 100, size_px / 100), dpi=100)
    try:
        plot_volcano(sub, compound, gene,
                     xmin=xmin, xmax=xmax, ax=ax, title='')
        buf = io.BytesIO()
        fig.savefig(buf, format='PNG', bbox_inches='tight')
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ''
    finally:
        plt.close(fig)








# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Global plate-quality scan + drop validation
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def assess_plates_globally(
    df_raw, MF_features, genes,
    *,
    label_col='logfc_corrected',
    plate_col='MSPlate',
    rf_params=None,
    min_train=20,
    min_test=5,
    n_rf_jobs=8,
    seed=0,
    drop_frac_neg=0.5,
    drop_median_r2=0.0,
    verbose=True,
):
    """
    Per-gene leave-one-plate-out CV across many genes, aggregated to a single
    drop recommendation that should help the majority of genes.

    For every (gene, plate) pair, train RF on every compound's mean label across
    plates ≠ P and predict its plate-P measurement. The resulting (gene × plate)
    R² matrix is then aggregated per plate.

    A plate is recommended for drop when BOTH:
      * fraction of genes with LOPO R² < 0 exceeds ``drop_frac_neg`` (default 0.5)
      * median R² across genes is below ``drop_median_r2`` (default 0.0)

    :return dict: {'lopo_matrix', 'plate_scores', 'recommended_drop'}.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score

    if rf_params is None:
        rf_params = {'n_estimators': 100, 'max_depth': 20,
                     'max_features': 'sqrt', 'min_samples_leaf': 1}

    df = df_raw.dropna(subset=[plate_col]).copy()
    if label_col not in df.columns:
        raise ValueError(f'label_col {label_col!r} not in df_raw')

    feat_cols = [c for c in MF_features.columns if c != 'compound']
    rows = []
    for gene in tqdm(genes, desc='LOPO matrix', disable=not verbose):
        sub = df[df['genes'] == gene]
        if sub.empty:
            continue
        # collapse intra-plate replicates
        cp = sub.groupby(['compound', plate_col])[label_col].mean().reset_index()
        plates_here = cp[plate_col].unique()
        for P in plates_here:
            tr = (cp[cp[plate_col] != P]
                  .groupby('compound')[label_col].mean()
                  .reset_index().rename(columns={label_col: 'label'}))
            te = (cp[cp[plate_col] == P][['compound', label_col]]
                  .rename(columns={label_col: 'label'}))
            tr_xy = pd.merge(MF_features, tr, on='compound').dropna()
            te_xy = pd.merge(MF_features, te, on='compound').dropna()
            if len(tr_xy) < min_train or len(te_xy) < min_test:
                continue
            try:
                rf = RandomForestRegressor(**rf_params, n_jobs=n_rf_jobs,
                                            random_state=seed)
                rf.fit(tr_xy[feat_cols], tr_xy['label'])
                yhat = rf.predict(te_xy[feat_cols])
                yte  = te_xy['label'].values
                r2 = r2_score(yte, yhat) if len(yte) >= 2 else float('nan')
            except Exception:
                r2 = float('nan')
            rows.append({'gene': gene, 'plate': P, 'r2': r2,
                         'n_train': len(tr_xy), 'n_test': len(te_xy)})

    lopo_long = pd.DataFrame(rows)
    if lopo_long.empty:
        if verbose:
            print('> no (gene, plate) pairs survived the train/test minima')
        return {'lopo_matrix': pd.DataFrame(),
                'plate_scores': pd.DataFrame(),
                'recommended_drop': []}

    lopo_matrix = lopo_long.pivot(index='gene', columns='plate', values='r2')
    n_eval = lopo_matrix.notna().sum(axis=0)
    plate_scores = pd.DataFrame({
        'n_genes_evaluated':      n_eval,
        'frac_genes_negative_r2': (lopo_matrix < 0).sum(axis=0) / n_eval.replace(0, np.nan),
        'median_r2':              lopo_matrix.median(axis=0),
        'mean_r2_clipped':        lopo_matrix.clip(lower=-1, upper=1).mean(axis=0),
    }).sort_values('median_r2', ascending=True)

    drop_mask = ((plate_scores['frac_genes_negative_r2'] > drop_frac_neg) &
                 (plate_scores['median_r2'] < drop_median_r2))
    recommended_drop = plate_scores.index[drop_mask].tolist()

    if verbose:
        print(f'> evaluated {lopo_matrix.shape[0]} genes × '
              f'{lopo_matrix.shape[1]} plates  '
              f'({(~lopo_matrix.isna()).sum().sum():,} (gene, plate) cells)')
        print(f'> recommended drop ({len(recommended_drop)} plates): {recommended_drop}')

    return {'lopo_matrix':      lopo_matrix,
            'plate_scores':     plate_scores,
            'recommended_drop': recommended_drop}


def validate_plate_drop(
    df_raw, MF_features, genes, drop_plates,
    *,
    label_col='logfc_corrected',
    plate_col='MSPlate',
    rf_params=None,
    n_rf_jobs=8,
    seed=0,
    verbose=True,
    ML_Reg_module=None,
):
    """
    For each gene, compare 5-fold CV R² on the full data vs after dropping
    ``drop_plates``. Returns a per-gene table with the delta + sample sizes.

    The CV harness (``ML_Reg_module.run_K_Fold_Xval_Regression``) must be passed
    explicitly so this function isn't tied to a specific path layout.
    """
    from sklearn.ensemble import RandomForestRegressor
    if rf_params is None:
        rf_params = {'n_estimators': 100, 'max_depth': 20,
                     'max_features': 'sqrt', 'min_samples_leaf': 1}
    if ML_Reg_module is None:
        raise ValueError('pass the ML_Reg module so we use the same CV harness as the notebook')

    rows = []
    for gene in tqdm(genes, desc='validate drop', disable=not verbose):
        full = df_raw[df_raw['genes'] == gene]
        if full.empty:
            continue
        kept = full[~full[plate_col].isin(drop_plates)]
        for cond_name, src in [('keep_all', full), ('drop', kept)]:
            ml = (src.groupby('compound')[label_col].mean()
                     .reset_index().rename(columns={label_col: 'label'}))
            ml = pd.merge(MF_features, ml, on='compound').dropna()
            if len(ml) < 10:
                rows.append({'gene': gene, 'condition': cond_name,
                             'n': len(ml), 'r2': float('nan')})
                continue
            try:
                rf = RandomForestRegressor(**rf_params, n_jobs=n_rf_jobs,
                                            random_state=seed)
                _, df_pred = ML_Reg_module.run_K_Fold_Xval_Regression(
                    ml, model=rf, col_to_rm=['compound', 'label'], ID='compound',
                    get_ints=False, v=False, to_impute=None, rm_empty_cols=False,
                )
                r2 = ML_Reg_module.get_reg_metrics_from_preddf(df_pred, v=False)['r2']
            except Exception:
                r2 = float('nan')
            rows.append({'gene': gene, 'condition': cond_name,
                         'n': len(ml), 'r2': r2})

    long = pd.DataFrame(rows)
    if long.empty:
        return pd.DataFrame()
    r2_w = long.pivot(index='gene', columns='condition', values='r2')
    n_w  = long.pivot(index='gene', columns='condition', values='n').rename(
        columns={'keep_all': 'n_keep', 'drop': 'n_drop'})
    out = r2_w.join(n_w)
    out['delta'] = out['drop'] - out['keep_all']
    out = out.sort_values('delta', ascending=True)

    if verbose:
        d = out['delta'].dropna()
        print(f'> mean   Δ R²: {d.mean():+.4f}')
        print(f'> median Δ R²: {d.median():+.4f}')
        print(f'> genes that improve (Δ > 0): {(d > 0).sum()} / {len(d)}')
        print(f'> genes that worsen  (Δ < 0): {(d < 0).sum()} / {len(d)}')

    return out


def cumulative_plate_ablation(
    df_raw, MF_features, genes, drop_order,
    *,
    label_col='logfc_corrected',
    plate_col='MSPlate',
    rf_params=None,
    n_rf_jobs=8,
    seed=0,
    verbose=True,
    ML_Reg_module=None,
):
    """
    For k = 0, 1, …, len(drop_order), drop the first ``k`` plates from
    ``drop_order`` and run 5-fold CV R² per gene. Returns a long-format
    DataFrame with one row per (k, gene): {k, gene, r2, n_compounds, delta,
    plate_dropped_at_this_k}.

    Δ is computed against each gene's k=0 baseline so it tracks the marginal
    impact of cumulatively dropping plates in the supplied order — useful for
    finding the sweet spot before R² plateaus or declines.
    """
    from sklearn.ensemble import RandomForestRegressor
    if rf_params is None:
        rf_params = {'n_estimators': 100, 'max_depth': 20,
                     'max_features': 'sqrt', 'min_samples_leaf': 1}
    if ML_Reg_module is None:
        raise ValueError('pass ML_Reg_module so we use the same CV harness as the notebook')

    def _cv_r2(sub):
        ml = (sub.groupby('compound')[label_col].mean()
                 .reset_index().rename(columns={label_col: 'label'}))
        ml = pd.merge(MF_features, ml, on='compound').dropna()
        if len(ml) < 10:
            return float('nan'), len(ml)
        try:
            rf = RandomForestRegressor(**rf_params, n_jobs=n_rf_jobs, random_state=seed)
            _, df_pred = ML_Reg_module.run_K_Fold_Xval_Regression(
                ml, model=rf, col_to_rm=['compound', 'label'], ID='compound',
                get_ints=False, v=False, to_impute=None, rm_empty_cols=False,
            )
            return ML_Reg_module.get_reg_metrics_from_preddf(df_pred, v=False)['r2'], len(ml)
        except Exception:
            return float('nan'), len(ml)

    rows = []
    for k in tqdm(range(0, len(drop_order) + 1), desc='cumulative drop k',
                  disable=not verbose):
        drop_set = set(drop_order[:k])
        for g in tqdm(genes, desc=f'k={k}', leave=False, disable=not verbose):
            sub = df_raw[(df_raw['genes'] == g) & ~df_raw[plate_col].isin(drop_set)]
            r2, n = _cv_r2(sub)
            rows.append({
                'k': k, 'gene': g, 'r2': r2, 'n_compounds': n,
                'plate_dropped_at_this_k': drop_order[k - 1] if k > 0 else None,
            })

    df = pd.DataFrame(rows)
    baseline = df.loc[df['k'] == 0].set_index('gene')['r2']
    df['delta'] = df['r2'] - df['gene'].map(baseline)
    return df


# --- DEPRECATED 2026-05-19: superseded by compute_R2_for_all_genes.compute_gene_R2 (single source of truth). Commented out pending confirmation of the new path; remove after verifying. ---
# def compute_gene_sar_r2(
#     gene, df_raw, features,
#     *,
#     label_col='logfc',
#     model_class=None,
#     model_params=None,
#     min_compounds=100,
#     n_null=0,
#     n_jobs=8,
#     seed=0,
#     ML_Reg_module=None,
#     verbose=False,
# ):
#     """
#     5-fold cross-validated SAR predictability for one gene.
#
#     Filters ``df_raw`` to the gene, aggregates ``label_col`` per compound (mean
#     across replicates), merges with ``features`` on ``compound``, and runs the
#     project's K-fold CV harness to get an R². Optionally repeats with shuffled
#     labels ``n_null`` times to estimate the mean of the null distribution.
#
#     The returned dict matches the SAR-screen CSV header verbatim, so a caller
#     can do ``writer.writerow(result)`` with no transformation. Skipped genes
#     (``n <= min_compounds``) return NaN R²/nullR² with the actual compound
#     count, so the caller's resume-set still includes them and they don't get
#     retried on the next pass.
#
#     :param str gene: gene symbol to filter ``df_raw['genes']`` on
#     :param df df_raw: must have ``genes``, ``compound``, and ``label_col``
#     :param df features: molecular features keyed by ``compound``
#     :param str label_col: which column to predict (e.g. ``'logfc'`` or ``'logfc_corrected'``)
#     :param type model_class: e.g. ``RandomForestRegressor``; instantiated fresh per call
#     :param dict model_params: kwargs for the model constructor
#     :param int min_compounds: skip if compounds-after-merge ≤ this
#     :param int n_null: label-shuffle permutations for null R²; 0 = skip
#     :param int n_jobs: passed as ``n_jobs`` to the model
#     :param int seed: passed as ``random_state`` to the model
#     :param module ML_Reg_module: project's CV harness, passed in to avoid hard imports
#     :return dict: ``{'gene', 'R2', 'nullR2', 'n'}``
#     """
#     if model_class is None:
#         raise ValueError('pass model_class (e.g. RandomForestRegressor)')
#     if ML_Reg_module is None:
#         raise ValueError('pass ML_Reg_module so we use the same CV harness as the notebook')
#     if model_params is None:
#         model_params = {}
#
#     sub = df_raw[df_raw['genes'] == gene]
#     if sub.empty:
#         return {'gene': gene, 'R2': float('nan'), 'nullR2': float('nan'), 'n': 0}
#
#     agg = (sub.groupby('compound')[label_col].mean()
#               .reset_index()
#               .dropna(subset=[label_col])
#               .rename(columns={label_col: 'label'}))
#
#     ML_data = pd.merge(features, agg, on='compound').dropna()
#     n = len(ML_data)
#
#     if n <= min_compounds:
#         if verbose:
#             print(f'  [skip] {gene}: only {n} compounds (min_compounds={min_compounds})')
#         return {'gene': gene, 'R2': float('nan'), 'nullR2': float('nan'), 'n': n}
#
#     def _new_model():
#         # fresh instance per call so RF/XGB internal state never leaks between fits
#         return model_class(**{**model_params, 'n_jobs': n_jobs, 'random_state': seed})
#
#     _, df_pred = ML_Reg_module.run_K_Fold_Xval_Regression(
#         ML_data, model=_new_model(),
#         col_to_rm=['compound', 'label'], ID='compound',
#         get_ints=False, v=False, to_impute=None, rm_empty_cols=False,
#     )
#     R2 = ML_Reg_module.get_reg_metrics_from_preddf(df_pred, v=False)['r2']
#
#     null_R2 = float('nan')
#     if n_null > 0:
#         rng = np.random.default_rng(seed)
#         nulls = []
#         for _ in range(n_null):
#             shuffled = ML_data.copy()
#             shuffled['label'] = rng.permutation(shuffled['label'].values)
#             _, df_pred_null = ML_Reg_module.run_K_Fold_Xval_Regression(
#                 shuffled, model=_new_model(),
#                 col_to_rm=['compound', 'label'], ID='compound',
#                 get_ints=False, v=False, to_impute=None, rm_empty_cols=False,
#             )
#             nulls.append(ML_Reg_module.get_reg_metrics_from_preddf(df_pred_null, v=False)['r2'])
#         null_R2 = float(np.mean(nulls))
#
#     if verbose:
#         print(f'  {gene}: R²={R2:.3f}  null={null_R2:.3f}  n={n}')
#
#     return {'gene': gene, 'R2': float(R2), 'nullR2': null_R2, 'n': n}


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Autoresearch progress plot (Karpathy-style)
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def plot_autoresearch_progress(
    jsonl_path,
    *,
    metric_name=None,
    higher_is_better=True,
    title=None,
    annotate_kept=True,
    annotate_max_chars=40,
    figsize=(14, 7),
    save_path=None,
    ax=None,
):
    """
    Karpathy-style autotune-progress plot for an autoresearch run.

    X-axis = experiment index (0..N as they appear in the JSONL log).
    Y-axis = the run's optimisation metric.
    Light-grey dots = discarded experiments (didn't beat the running best).
    Green dots      = kept improvements (new champion at that index).
    Green line      = running best.
    Optional rotated text labels per kept improvement showing its ``desc``.

    :param str/Path jsonl_path: path to autoresearch.jsonl (one rec per line).
    :param str metric_name: which key to plot on Y (e.g. ``'mean_r2'``,
        ``'pr_auc'``). Defaults to each rec's ``metric_name`` field, or the
        most common ``metric_name`` across the log if absent.
    :param bool higher_is_better: True for accuracy-style metrics, False for
        losses (validation BPB, RMSE).
    :param str title: figure title; defaults to a one-liner with N + N_kept.
    :param bool annotate_kept: if True, rotate the kept point's ``desc`` next
        to it. Set False for very long runs.
    :param int annotate_max_chars: truncate long descs to this many chars.
    :return: ``(fig, ax)``.
    """
    import json
    import matplotlib.pyplot as plt
    from collections import Counter
    from pathlib import Path

    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f'no autoresearch log at {jsonl_path}')

    recs = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not recs:
        raise ValueError(f'autoresearch log at {jsonl_path} is empty')

    # auto-pick metric_name if not supplied
    if metric_name is None:
        names = [r.get('metric_name') for r in recs if r.get('metric_name')]
        if not names:
            raise ValueError(
                'no metric_name in any rec; pass metric_name= explicitly')
        metric_name = Counter(names).most_common(1)[0][0]

    metrics = [r.get(metric_name) for r in recs]
    # running best computed afresh — robust to missing _kept_as_best flags.
    running_best = []
    kept_idx = []
    best = -float('inf') if higher_is_better else float('inf')
    is_better = (lambda x, b: x is not None and np.isfinite(x) and x > b) \
                if higher_is_better else \
                (lambda x, b: x is not None and np.isfinite(x) and x < b)
    for i, m in enumerate(metrics):
        if is_better(m, best):
            best = m
            kept_idx.append(i)
        running_best.append(best if np.isfinite(best) else float('nan'))

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    xs = np.arange(len(recs))
    valid_mask = np.array([m is not None and np.isfinite(m) for m in metrics])
    discarded_mask = valid_mask.copy()
    discarded_mask[kept_idx] = False

    ax.scatter(xs[discarded_mask],
               np.asarray(metrics, dtype=float)[discarded_mask],
               s=18, color='#cccccc', alpha=0.6, edgecolor='none',
               label='Discarded', zorder=1)
    ax.scatter(xs[kept_idx],
               np.asarray(metrics, dtype=float)[kept_idx],
               s=70, color='#2ca870', edgecolor='#1d6a45', linewidth=1.0,
               label='Kept', zorder=3)
    ax.plot(xs, running_best, color='#2ca870', linewidth=1.5, alpha=0.85,
            label='Running best', zorder=2)

    if annotate_kept:
        for i in kept_idx:
            desc = (recs[i].get('desc') or recs[i].get('id') or '')
            if len(desc) > annotate_max_chars:
                desc = desc[:annotate_max_chars - 1] + '…'
            ax.annotate(
                desc, xy=(i, metrics[i]),
                xytext=(4, 4), textcoords='offset points',
                rotation=45, ha='left', va='bottom',
                fontsize=7, color='#1d6a45', alpha=0.9, zorder=4,
            )

    ax.set_xlabel('Experiment #')
    direction = '(higher is better)' if higher_is_better else '(lower is better)'
    ax.set_ylabel(f'{metric_name}  {direction}')
    if title is None:
        title = (f'Autoresearch progress: {len(recs)} experiments, '
                 f'{len(kept_idx)} kept improvements')
    ax.set_title(title)
    ax.legend(loc='best', frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig, ax


# ── Single high-level cell-state label per compound from its Hallmark GSEA ──
# Hallmark -> MSigDB process category: the CANONICAL 8 categories from Liberzon et al. 2015
# (Cell Systems, Table 1). Citable taxonomy; EDIT here to retune. The wiki documents the prior
# phenotype-oriented 9-theme variant (exact regroupings) to revert to if readability is preferred.
HALLMARK_THEMES = {
    # proliferation  (P53_PATHWAY is canonically HERE, not DNA damage)
    'HALLMARK_E2F_TARGETS': 'Proliferation', 'HALLMARK_G2M_CHECKPOINT': 'Proliferation',
    'HALLMARK_MYC_TARGETS_V1': 'Proliferation', 'HALLMARK_MYC_TARGETS_V2': 'Proliferation',
    'HALLMARK_MITOTIC_SPINDLE': 'Proliferation', 'HALLMARK_P53_PATHWAY': 'Proliferation',
    # DNA damage
    'HALLMARK_DNA_REPAIR': 'DNA damage', 'HALLMARK_UV_RESPONSE_UP': 'DNA damage',
    'HALLMARK_UV_RESPONSE_DN': 'DNA damage',
    # metabolic
    'HALLMARK_OXIDATIVE_PHOSPHORYLATION': 'Metabolic', 'HALLMARK_GLYCOLYSIS': 'Metabolic',
    'HALLMARK_FATTY_ACID_METABOLISM': 'Metabolic', 'HALLMARK_CHOLESTEROL_HOMEOSTASIS': 'Metabolic',
    'HALLMARK_BILE_ACID_METABOLISM': 'Metabolic', 'HALLMARK_XENOBIOTIC_METABOLISM': 'Metabolic',
    'HALLMARK_HEME_METABOLISM': 'Metabolic',
    # immune  (IL6_JAK_STAT3 is immune; IL2_STAT5 / TNFA are signaling, below)
    'HALLMARK_ALLOGRAFT_REJECTION': 'Immune', 'HALLMARK_COAGULATION': 'Immune',
    'HALLMARK_COMPLEMENT': 'Immune', 'HALLMARK_INTERFERON_ALPHA_RESPONSE': 'Immune',
    'HALLMARK_INTERFERON_GAMMA_RESPONSE': 'Immune', 'HALLMARK_IL6_JAK_STAT3_SIGNALING': 'Immune',
    'HALLMARK_INFLAMMATORY_RESPONSE': 'Immune',
    # signaling  (TNFA_SIGNALING_VIA_NFKB, IL2_STAT5_SIGNALING, MTORC1_SIGNALING are canonically HERE)
    'HALLMARK_ANDROGEN_RESPONSE': 'Signaling', 'HALLMARK_ESTROGEN_RESPONSE_EARLY': 'Signaling',
    'HALLMARK_ESTROGEN_RESPONSE_LATE': 'Signaling', 'HALLMARK_IL2_STAT5_SIGNALING': 'Signaling',
    'HALLMARK_KRAS_SIGNALING_UP': 'Signaling', 'HALLMARK_KRAS_SIGNALING_DN': 'Signaling',
    'HALLMARK_MTORC1_SIGNALING': 'Signaling', 'HALLMARK_NOTCH_SIGNALING': 'Signaling',
    'HALLMARK_PI3K_AKT_MTOR_SIGNALING': 'Signaling', 'HALLMARK_HEDGEHOG_SIGNALING': 'Signaling',
    'HALLMARK_TGF_BETA_SIGNALING': 'Signaling', 'HALLMARK_TNFA_SIGNALING_VIA_NFKB': 'Signaling',
    'HALLMARK_WNT_BETA_CATENIN_SIGNALING': 'Signaling',
    # pathway  (the catch-all: apoptosis / hypoxia / secretion / UPR / ROS)
    'HALLMARK_APOPTOSIS': 'Pathway', 'HALLMARK_HYPOXIA': 'Pathway',
    'HALLMARK_PROTEIN_SECRETION': 'Pathway', 'HALLMARK_UNFOLDED_PROTEIN_RESPONSE': 'Pathway',
    'HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY': 'Pathway',
    # cellular component
    'HALLMARK_APICAL_JUNCTION': 'Cellular component', 'HALLMARK_APICAL_SURFACE': 'Cellular component',
    'HALLMARK_PEROXISOME': 'Cellular component',
    # development  (ADIPOGENESIS, ANGIOGENESIS, EMT are canonically HERE)
    'HALLMARK_ADIPOGENESIS': 'Development', 'HALLMARK_ANGIOGENESIS': 'Development',
    'HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION': 'Development', 'HALLMARK_MYOGENESIS': 'Development',
    'HALLMARK_SPERMATOGENESIS': 'Development', 'HALLMARK_PANCREAS_BETA_CELLS': 'Development',
}

# readable signed names for the phenotype-clear categories; others fall back to "Category ↑/↓".
# (The canonical "Pathway"/"Cellular component" buckets are heterogeneous, hence no special name.)
def label_signatures_hallmark(msigdb_sig, *, theme_map=HALLMARK_THEMES, min_abs_nes=1.0, top_k=3,
                              compound_col='compound', term_col='term_name',
                              nes_col='NES', collection_col='collection'):
    """Assign ONE high-level signed cell-state label per compound from its Hallmark GSEA.

    Each Hallmark set is mapped to its MSigDB process category (``theme_map`` — the canonical
    8 categories from Liberzon et al. 2015, Table 1); a compound's
    per-theme score is the signed mean NES of the theme's ``top_k`` strongest (by |NES|) sets
    — robust to diluting a coherent subset across a large heterogeneous theme, and a mixed-
    direction theme cancels out (coordination-aware, unlike a single-term argmax). The label is
    the theme with the largest ``|score|``, named purely descriptively as ``"theme ↑/↓"``
    (no interpretive mapping); themes weaker than ``min_abs_nes`` yield ``"Unclassified"``.

    :param df msigdb_sig: long GSEA table (one row per compound × term) with NES + collection.
    :param dict theme_map: Hallmark term_name -> theme. :param float min_abs_nes: label floor.
    :return df: one row per compound — ``signature_label``, ``top_theme``/``top_nes``,
        ``second_theme``/``second_nes`` (runner-up for transparency), ``proliferation_nes``
        (always shown — the key axis for anti-proliferative screens).
    """
    # theme score = signed mean of the top_k sets by |NES| (coherent sub-signal, not diluted over all
    # members); shared with hallmark_theme_matrix. stack() drops absent (compound, theme) cells.
    theme_nes = (hallmark_theme_matrix(msigdb_sig, theme_map=theme_map, top_k=top_k,
                                       compound_col=compound_col, term_col=term_col,
                                       nes_col=nes_col, collection_col=collection_col)
                 .stack().rename('nes').reset_index())
    theme_nes['rank'] = theme_nes.groupby(compound_col)['nes'].transform(
        lambda s: s.abs().rank(method='first', ascending=False))

    top    = theme_nes[theme_nes['rank'] == 1].set_index(compound_col)
    second = theme_nes[theme_nes['rank'] == 2].set_index(compound_col)
    prolif = (theme_nes[theme_nes['theme'] == 'Proliferation']
              .set_index(compound_col)['nes'])

    def _name(theme, nes):
        # purely descriptive: the dominant theme + its direction, no interpretive mapping.
        if abs(nes) < min_abs_nes:
            return 'Unclassified'
        return f'{theme} {"↑" if nes > 0 else "↓"}'

    out = pd.DataFrame(index=top.index)
    out['signature_label']  = [_name(t, n) for t, n in zip(top['theme'], top['nes'])]
    out['top_theme']        = top['theme']
    out['top_nes']          = top['nes'].round(2)
    out['second_theme']     = second['theme']
    out['second_nes']       = second['nes'].round(2)
    out['proliferation_nes'] = prolif.round(2)
    return out.reset_index().rename(columns={'index': compound_col})


def hallmark_theme_matrix(msigdb_sig, *, theme_map=HALLMARK_THEMES, top_k=3,
                          compound_col='compound', term_col='term_name',
                          nes_col='NES', collection_col='collection'):
    """Per-compound × Hallmark-theme signed-NES matrix — the signature-space features.

    Each Hallmark set maps to its MSigDB process category (``theme_map``); a compound's
    theme score is the signed mean NES of that category's ``top_k`` strongest (by |NES|)
    sets — the same coordination-aware score `label_signatures_hallmark` reduces to a single
    label, exposed here as an 8-dim vector for clustering / embedding. Absent (compound,
    theme) cells are left NaN (a compound with no sets in a category); fill with 0.0 for a
    dense feature matrix.

    :param df msigdb_sig: long GSEA table (one row per compound × term) with NES + collection.
    :return df: compound (index) × theme (columns, sorted) signed-NES matrix.
    """
    hall = msigdb_sig[msigdb_sig[collection_col] == 'Hallmark'].copy()
    hall['theme'] = hall[term_col].map(theme_map)
    hall = hall.dropna(subset=['theme'])
    mat = (hall.groupby([compound_col, 'theme'])[nes_col]
           .apply(lambda s: s.reindex(s.abs().sort_values(ascending=False).index).head(top_k).mean())
           .unstack('theme'))
    return mat.reindex(columns=sorted(set(theme_map.values())))


def read_excel_maybe_encrypted(path, sheet_name=0, password=None):
    """Read an Excel file that may be password-protected.

    If `password` is given and the file is encrypted, decrypt it in memory with
    msoffcrypto before reading; otherwise read `path` directly. Returns a DataFrame.
    Use when a source xlsx is password-protected: pass password=STOCK_PWS.
    """
    if not password:
        return pd.read_excel(path, sheet_name=sheet_name)
    import io, msoffcrypto
    buf = io.BytesIO()
    with open(path, 'rb') as fh:
        off = msoffcrypto.OfficeFile(fh)
        if off.is_encrypted():
            off.load_key(password=password)
            off.decrypt(buf)
        else:
            buf.write(fh.read())
    buf.seek(0)
    return pd.read_excel(buf, sheet_name=sheet_name)


def _dropbox_ssh_host(host):
    """Resolve the ssh target for the Dropbox host: arg, else $DROPBOX_SSH_HOST."""
    host = host or os.environ.get('DROPBOX_SSH_HOST')
    if not host:
        raise ValueError("No ssh host — pass host= or set $DROPBOX_SSH_HOST (e.g. 'gtamo@laptop').")
    return host


def _bytes_for_upload(src, remote_path):
    """Serialize an upload source to bytes: a DataFrame by remote_path's extension, else as-is."""
    import io
    if isinstance(src, pd.DataFrame):
        ext, b = os.path.splitext(remote_path)[1].lower(), io.BytesIO()
        if ext == '.csv': src.to_csv(b, index=False)
        elif ext == '.parquet': src.to_parquet(b, index=False)
        else: raise ValueError(f"DataFrame push needs a .csv/.parquet remote_path, got {ext!r}")
        return b.getvalue()
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    if hasattr(src, 'read'):
        return src.read()
    with open(src, 'rb') as fh:
        return fh.read()


def _read_stream(buf, ext, sheet_name=0, **read_kwargs):
    """Parse an in-memory file buffer to a DataFrame by extension; unknown types return the buffer."""
    ext = ext.lower()
    if ext in ('.csv', '.tsv'):
        return pd.read_csv(buf, sep='\t' if ext == '.tsv' else ',', **read_kwargs)
    if ext in ('.xlsx', '.xls'):
        return pd.read_excel(buf, sheet_name=sheet_name, **read_kwargs)
    if ext == '.parquet':
        return pd.read_parquet(buf, **read_kwargs)
    return buf


def open_dropbox(path, *, host=None, port=None):
    """Stream a Dropbox-hosted file into memory over ssh — nothing is written to the local disk.

    `path` is the file's absolute path *on the host* (i.e. the config value verbatim, e.g.
    PATENTS_RAW), where the Dropbox desktop client keeps it synced. Requires passwordless ssh
    from here to the host. Returns an io.BytesIO positioned at 0.
    """
    import io, shlex, subprocess
    host = _dropbox_ssh_host(host)
    port = str(port or os.environ.get('DROPBOX_SSH_PORT', 22))
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-p', port,
           host, f'cat {shlex.quote(path)}']
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise FileNotFoundError(f"ssh cat failed for {path!r} on {host}: "
                                f"{out.stderr.decode(errors='replace').strip()}")
    return io.BytesIO(out.stdout)


def glob_dropbox(directory, pattern='*', *, host=None, port=None):
    """List host paths matching `directory`/`pattern` over ssh — the remote shell expands the glob.

    `directory` is quoted (may contain spaces); `pattern` is left unquoted so the host shell
    expands it (e.g. '[0-9]*', '*FBX_MEASURE*.csv'). Returns a sorted list of host paths, or []
    if nothing matches. Companion to open_dropbox for enumerating Dropbox files/dirs before
    streaming them (e.g. discovering FBX tranche folders and their CSVs).
    """
    import shlex, subprocess
    host = _dropbox_ssh_host(host)
    port = str(port or os.environ.get('DROPBOX_SSH_PORT', 22))
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-p', port, host,
           f'ls -1d {shlex.quote(directory)}/{pattern} 2>/dev/null']
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    # ls exits non-zero when nothing matches — treat as empty, not an error
    return sorted(line for line in out.stdout.decode(errors='replace').splitlines() if line)


def pull_from_dropbox(path, *, host=None, port=None, sheet_name=0, **read_kwargs):
    """Read a Dropbox-hosted file directly into a DataFrame over ssh (no local copy).

    Streams the file from the host's Dropbox mirror (see open_dropbox) and parses by extension:
    .csv/.tsv → read_csv, .xlsx/.xls → read_excel, .parquet → read_parquet; other extensions
    return the raw io.BytesIO (e.g. feed a .sdf to an RDKit ForwardSDMolSupplier). Pass the config
    path verbatim, e.g. df = pull_from_dropbox(PX_20260529_DB).
    """
    buf = open_dropbox(path, host=host, port=port)
    return _read_stream(buf, os.path.splitext(path)[1], sheet_name=sheet_name, **read_kwargs)


def push_to_dropbox(src, remote_path, *, host=None, port=None):
    """Stream a DataFrame / bytes / local file TO the host's Dropbox mirror over ssh (no local copy).

    A DataFrame is serialized by remote_path's extension (.csv or .parquet); bytes / a file-like /
    a local path are sent as-is. The remote directory is created if missing; the Dropbox desktop
    client then syncs the file to the cloud. NB: this writes into the company Dropbox — mind the
    project's data-privacy rules before pushing derived data out.
    """
    import shlex, subprocess
    host = _dropbox_ssh_host(host)
    port = str(port or os.environ.get('DROPBOX_SSH_PORT', 22))
    data = _bytes_for_upload(src, remote_path)
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-p', port, host,
           f'mkdir -p {shlex.quote(os.path.dirname(remote_path))} && cat > {shlex.quote(remote_path)}']
    out = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise IOError(f"ssh push failed to {remote_path!r} on {host}: "
                      f"{out.stderr.decode(errors='replace').strip()}")


def _norm_slashes(path):
    """Collapse repeated '/' (config paths are often concatenated into '...15_ML//predictions')."""
    path = str(path)
    while '//' in path:
        path = path.replace('//', '/')
    return path


def _rclone_target(path, remote=None, prefix=None):
    """Map a host Dropbox path to an rclone target, e.g. '/mnt/.../Dropbox/Serac_team/x' ->
    'dropbox:Serac_team/x'. `remote`/`prefix` default to $DROPBOX_REMOTE / $DROPBOX_LOCAL_ROOT.
    """
    remote = remote or os.environ.get('DROPBOX_REMOTE', 'dropbox:')
    prefix = _norm_slashes(prefix or os.environ.get('DROPBOX_LOCAL_ROOT', ''))
    path = _norm_slashes(path)
    if prefix and path.startswith(prefix):
        path = path[len(prefix):]
    elif prefix:
        raise ValueError(f"{path!r} is not under DROPBOX_LOCAL_ROOT ({prefix!r}); "
                         "pass prefix= or use an already-remote-relative path.")
    return remote + path.lstrip('/')


def open_rclone(path, *, remote=None, prefix=None):
    """Stream a Dropbox-hosted file into memory via rclone — no ssh tunnel, no local copy.

    The drop-in alternative to :func:`open_dropbox`: instead of reading the laptop's synced mirror
    over a reverse tunnel, this pulls straight from Dropbox with the pre-authenticated `rclone`
    remote, so it works with the laptop off. `path` is the config value verbatim (a host WSL path);
    it is mapped to the remote by stripping DROPBOX_LOCAL_ROOT. Returns an io.BytesIO at 0.
    """
    import io, subprocess
    target = _rclone_target(path, remote, prefix)
    out = subprocess.run(['rclone', 'cat', target], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise FileNotFoundError(f"rclone cat failed for {target!r}: "
                                f"{out.stderr.decode(errors='replace').strip()}")
    return io.BytesIO(out.stdout)


def glob_rclone(directory, pattern='*', *, remote=None, prefix=None):
    """List Dropbox paths matching `directory`/`pattern` via rclone (companion to glob_dropbox).

    Returns host-style paths (same shape glob_dropbox returns) so downstream openers are unchanged;
    the glob is matched locally with fnmatch. Returns [] when the directory or pattern matches
    nothing, rather than raising.
    """
    import fnmatch, subprocess
    target = _rclone_target(directory, remote, prefix).rstrip('/')
    out = subprocess.run(['rclone', 'lsf', target], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        return []
    names = (n.rstrip('/') for n in out.stdout.decode(errors='replace').splitlines() if n)
    base = _norm_slashes(directory).rstrip('/')
    return sorted(f'{base}/{n}' for n in names if fnmatch.fnmatch(n, pattern))


def pull_rclone(path, *, remote=None, prefix=None, sheet_name=0, **read_kwargs):
    """Read a Dropbox-hosted file into a DataFrame via rclone (the pull_from_dropbox counterpart).

    Streams with :func:`open_rclone` and parses by extension: .csv/.tsv → read_csv, .xlsx/.xls →
    read_excel, .parquet → read_parquet; other extensions return the raw io.BytesIO.
    """
    buf = open_rclone(path, remote=remote, prefix=prefix)
    return _read_stream(buf, os.path.splitext(str(path))[1], sheet_name=sheet_name, **read_kwargs)


def push_rclone(src, remote_path, *, remote=None, prefix=None):
    """Upload a DataFrame / bytes / local file to Dropbox via rclone (the push_to_dropbox counterpart).

    A DataFrame is serialized by remote_path's extension (.csv or .parquet); bytes / a file-like /
    a local path are sent as-is. Parent folders are created by rclone. NB: this writes into the
    company Dropbox — mind the project's data-privacy rules before pushing derived data out.
    """
    import subprocess
    target = _rclone_target(remote_path, remote, prefix)
    out = subprocess.run(['rclone', 'rcat', target], input=_bytes_for_upload(src, remote_path),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if out.returncode != 0:
        raise IOError(f"rclone rcat failed to {target!r}: "
                      f"{out.stderr.decode(errors='replace').strip()}")


def convert2sdf(src, suffix='.sdf'):
    """Return a filesystem path to an SDF, spilling an in-memory stream to a temp file if needed.

    Bridges a streamed Dropbox SDF (io.BytesIO / bytes from open_dropbox / _dbx) to the path-based
    readers in Rdkit_tools — Chem.SDMolSupplier needs a real path, not a file-like. A str `src` is
    returned unchanged (already a path); a file-like/bytes is written to a temporary .sdf whose path
    is returned (in the system temp dir; not auto-deleted — the OS clears it). Usage:
        enum = rdkit_tools.get_smiles_df_from_sdf(convert2sdf(_dbx(SDF_PATH)), origin='...')
    """
    import tempfile
    if isinstance(src, str):
        return src
    data = src.read() if hasattr(src, 'read') else bytes(src)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return tmp.name


# protein names a curated target sheet uses instead of an HGNC symbol (match_gene_symbols)
GENE_ALIASES = {'tau': 'MAPT', 'c-myc': 'MYC', 'α-synuclein': 'SNCA', 'a-synuclein': 'SNCA',
                'magl': 'MGLL', 'sting': 'STING1', 'cgas': 'CGAS', 'menin': 'MEN1', 'er': 'ESR1',
                'shp2': 'PTPN11', 'asct2': 'SLC1A5', 'apoe4': 'APOE', 'helios': 'IKZF2',
                'brm': 'SMARCA2', 'β-catenin': 'CTNNB1', 'bloom helicase': 'BLM'}


def match_gene_symbols(names, known_genes, aliases=None):
    """Map free-text target names onto the HGNC symbols a screen actually measured.

    Handles the shapes a curated target sheet uses: an alias in parentheses ('EPAS1 (HIF-2a)'),
    several genes in one cell ('IKZF1 / IKZF3'), a qualifier ('BTK (next-gen)') and a protein
    name in place of a symbol ('c-Myc' -> MYC, through `aliases`). The first candidate found in
    `known_genes` wins, so an unmatched row means the gene was never measured.

    :param iterable names: raw target names, one per row
    :param iterable known_genes: symbols to match against (e.g. gene_metrics['gene'])
    :param dict aliases: extra name -> symbol pairs, case-insensitive; defaults to GENE_ALIASES
    :return df: target, symbol (None when nothing matched), matched (bool)
    """
    import re
    known = {str(g).upper(): str(g) for g in known_genes}
    aliases = {k.lower(): v for k, v in (GENE_ALIASES if aliases is None else aliases).items()}
    rows = []
    for name in names:
        target = str(name).strip()
        # '(alias)' becomes another '/'-separated part, so both halves are candidates
        parts = [target] + re.split(r'[/,]', re.sub(r'\(([^)]*)\)', r'/\1', target))
        cands = [p.strip() for p in parts if p.strip()]
        cands += [aliases[c.lower()] for c in cands if c.lower() in aliases]
        hit = next((known[c.upper()] for c in cands if c.upper() in known), None)
        rows.append({'target': target, 'symbol': hit, 'matched': hit is not None})
    return pd.DataFrame(rows)


def count_hits_by_activity(df_raw, MS, genes=None,
                           cats=('Single (1)', 'Low (2-10)', 'Medium (11-25)', 'High (>25)'),
                           sig_col='significant', logfc_col='logfc'):
    """Count, per gene, how many compounds of each activity class significantly down-regulate it.

    A hit is one (gene, compound) pair with ``sig_col == 1`` and ``logfc < 0`` — the same rule
    that ``ndown`` counts (verified: identical for 96.7% of compounds, Pearson 0.994). Repeated
    contrasts of one compound collapse, so each column is a **compound** count. The activity
    class comes from ``MS``, so it describes the compound, not the gene: a gene hit only by
    'High (>25)' compounds responds to promiscuous degraders, and one hit by 'Single (1)'
    compounds has selective chemistry.

    :param df df_raw: per-gene table (genes | compound | logfc | significant)
    :param df MS: per-compound summary (compound | activity)
    :param iterable genes: restrict to these gene symbols; None keeps every gene
    :param tuple cats: activity classes to return as columns, in order
    :return df: genes, one column per class, and `hits` (all classes, so Silent counts too)
    """
    sub = df_raw if genes is None else df_raw[df_raw['genes'].isin(set(genes))]
    hits = sub[(sub[sig_col] == 1) & (sub[logfc_col] < 0)][['genes', 'compound']].drop_duplicates()
    hits = hits.merge(MS[['compound', 'activity']], on='compound')
    out = pd.crosstab(hits['genes'], hits['activity'])
    total = out.sum(axis=1)
    out = out.reindex(columns=list(cats), fill_value=0)
    out['hits'] = total
    if genes is not None:   # a gene nothing hits still gets a row, of zeros
        out = out.reindex(index=list(dict.fromkeys(genes)), fill_value=0)
        out.index.name = 'genes'
    return out.reset_index()


def gene_ms_score(df_raw, genes=None, significant_only=True):
    """Per-gene MS score: the strongest degradation signal the screen ever recorded for that gene.

    Port of the canonical formula in ``../Px_interface/python/Px_interface.py`` (lines 127-131),
    aggregated the way the 3D gene dots use it — per-gene max over ``significant == 1`` rows
    (Px_interface.py:386)::

        ms_score = (-logfc) * (-log10 pvalue)       # not clipped since 2026-10-26

    A degrader has ``logfc < 0``, so the product is positive: score = depth of degradation x
    confidence. A stabilised protein (``logfc > 0``) scores 0 by design. The expression below is
    the algebraically identical one-liner ``logfc * log10(pvalue)``. Note it uses the raw
    ``pvalue``, not ``adjpval``.

    The ``[0, 100]`` clip was removed on 2026-10-26 to match Px_interface: the scale is now raw
    (0 to about 212). CAUTION: a ``pvalue == 0`` row now scores ``inf`` instead of 100. Read the
    p-values with ``float_precision='round_trip'`` — the default parser turns every p below
    about 1e-17 into 0.

    ⚠ ``dropna()`` runs over **all** columns, as the canonical does, so a NaN in `pg` or
    `adjpval` removes that row from the score. Pass the whole ``df_raw``: a column subset scores
    more rows and the per-gene max then differs (measured: 6 extra genes, up to 62.5 apart).

    :param df df_raw: the full per-gene table (genes | logfc | pvalue | significant | ...)
    :param iterable genes: restrict to these gene symbols; None keeps every gene
    :param bool significant_only: keep only significant rows, as the interface does
    :return series: ms_score per gene, named 'ms_score'; a gene with no qualifying row is absent
    """
    sub = df_raw if genes is None else df_raw[df_raw['genes'].isin(set(genes))]
    sub = sub.dropna()   # canonical: spans EVERY column, so pass the full df_raw (see docstring)
    if significant_only:
        sub = sub[sub['significant'] == 1]
    score = (sub['logfc'] * np.log10(sub['pvalue'])).clip(lower=0.0)
    return score.groupby(sub['genes']).max().rename('ms_score')


def rank_gene_standout(df_raw, gene, only_nonsignificant=True, require_down=True, max_layer=2,
                       radius=0.25, scale_pct=99, p_floor=1e-300,
                       gene_col='genes', exp_col='uniquecontrast'):
    """Rank the volcanoes in which one gene sits apart from every other gene.

    Built for the "under-appreciated compound" search: a compound that moves `gene` almost
    alone is worth expanding the library around, even when the significance flag missed it.
    One row per experiment (``exp_col``), because a Pareto frontier only means something
    inside a single volcano.

    Per volcano, on ``x = logfc`` and ``y = -log10(pvalue)``:

    - **scale** each axis by that volcano's own ``scale_pct`` percentile, so a crowded plate
      and a quiet plate compare on equal terms;
    - **dominate**: a gene beats `gene` when it is both more negative in logfc and higher in y.
      ``n_dom`` counts those; ``layer`` is 1 + the longest chain of them (1 = on the frontier);
    - **isolate**: ``d_any`` is the scaled distance to the nearest other gene — this is the
      ranking column, and it is what demotes a co-moving regulon; ``d_bulk`` is the distance to
      the nearest gene that is NOT on the frontier, i.e. the height above the cloud; ``density``
      counts the genes inside ``radius``.

    :param df df_raw: per-gene table (genes | uniquecontrast | logfc | pvalue | significant)
    :param str gene: the gene to score, e.g. 'PCSK9'
    ``pvalue == 0`` is underflow, not certainty: it is floored at the smallest positive p seen
    in that same volcano, so one underflowing row cannot inflate the y scale.

    :param bool only_nonsignificant: keep only volcanoes where `gene` has significant == 0
    :param bool require_down: keep only volcanoes where `gene` itself has logfc < 0
    :param int max_layer: drop volcanoes where `gene` sits deeper than this Pareto layer
    :param float radius: neighbour-count radius, in units of the volcano's own spread
    :return df: one row per experiment, sorted by d_any descending
    """
    import bisect
    cols = [gene_col, exp_col, 'logfc', 'pvalue', 'significant']
    d = df_raw[cols].dropna(subset=[gene_col, exp_col, 'logfc', 'pvalue'])
    keep = d.loc[d[gene_col] == gene]
    if only_nonsignificant:
        keep = keep[keep['significant'] == 0]
    if require_down:
        keep = keep[keep['logfc'] < 0]
    d = d[d[exp_col].isin(set(keep[exp_col]))]

    rows = []
    for exp, v in d.groupby(exp_col, sort=False):
        x, pv = v['logfc'].to_numpy(), v['pvalue'].to_numpy()
        _pos = pv[pv > 0]
        y = -np.log10(np.clip(pv, max(_pos.min(), p_floor) if len(_pos) else p_floor, None))
        i = np.flatnonzero(v[gene_col].to_numpy() == gene)
        if len(i) != 1:
            continue                     # gene absent or duplicated in this volcano
        gx, gy = x[i[0]], y[i[0]]
        sx = np.percentile(np.abs(x), scale_pct) or 1.0
        sy = np.percentile(y, scale_pct) or 1.0

        dom = (x < gx) & (y > gy)        # both more negative AND more significant
        # layer = 1 + longest chain of dominators (x increasing, y decreasing) -> patience sort
        tails = []
        for _y in y[dom][np.argsort(x[dom], kind='stable')]:
            j = bisect.bisect_left(tails, -_y)
            tails[j:j + 1] = [-_y]
        layer = len(tails) + 1

        eff = pareto_front(x, y)         # the frontier is only defined in the down quadrant

        dist = np.hypot((x - gx) / sx, (y - gy) / sy)
        dist[i[0]] = np.inf             # never measure the gene against itself
        rows.append({exp_col: exp, 'logfc': gx, 'pvalue': pv[i[0]], 'y': gy,
                     'n_dom': int(dom.sum()), 'layer': layer, 'on_frontier': bool(eff[i[0]]),
                     'd_any': float(dist.min()),
                     'd_bulk': float(dist[~eff].min()) if (~eff).any() else np.nan,
                     'density': int((dist <= radius).sum()),
                     'n_genes': len(x), 'n_frontier': int(eff.sum()),
                     'y_max': float(y.max()), 'scale_x': float(sx), 'scale_y': float(sy)})

    out = pd.DataFrame(rows, columns=[exp_col, 'logfc', 'pvalue', 'y', 'n_dom', 'layer',
                                      'on_frontier', 'd_any', 'd_bulk', 'density', 'n_genes',
                                      'n_frontier', 'y_max', 'scale_x', 'scale_y'])   # keep the
    # schema when no volcano qualifies, so a multi-target loop can skip the gene instead of crashing
    return out[out['layer'] <= max_layer].sort_values('d_any', ascending=False).reset_index(drop=True)


def pareto_front(x, y, down_only=True):
    """Mask the Pareto-efficient points of a volcano: nothing is both lower in x and higher in y.

    On a volcano ``x = logfc`` and ``y = -log10 pvalue``, so an efficient point is one no gene
    beats on depth of down-regulation AND on confidence at the same time. Shared by
    :func:`rank_gene_standout` and :func:`plot_volcano_pareto`.

    :param array x, y: coordinates, same length
    :param bool down_only: restrict the frontier to x < 0, where degradation lives
    :return array: boolean mask of the efficient points
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    eff = np.zeros(len(x), bool)
    keep = np.flatnonzero(x < 0) if down_only else np.arange(len(x))
    if not len(keep):
        return eff
    o = keep[np.argsort(x[keep], kind='stable')]
    xs, ys = x[o], y[o]
    # group equal x, so a tie on EITHER axis never counts as domination (p == 0 floors tie y a lot)
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    prev = np.r_[-np.inf, np.maximum.accumulate(np.maximum.reduceat(ys, starts))[:-1]]
    eff[o] = ys >= prev[np.cumsum(np.r_[True, xs[1:] != xs[:-1]]) - 1]
    return eff


def pareto_layers(x, y, max_layer=1, down_only=True):
    """Peel Pareto frontiers: layer 1 is the frontier, layer 2 the frontier of what remains, ...

    :param array x, y: coordinates, same length
    :param int max_layer: how many layers to peel
    :param bool down_only: only x < 0 can belong to a layer
    :return array: int layer per point, 1..max_layer, and 0 for everything deeper or excluded
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    out, left = np.zeros(len(x), int), np.ones(len(x), bool)
    for k in range(1, max_layer + 1):
        idx = np.flatnonzero(left)
        if not len(idx):
            break
        eff = pareto_front(x[idx], y[idx], down_only=down_only)
        out[idx[eff]] = k
        left[idx[eff]] = False
    return out


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# STRING-db — first-shell interactors of ONE gene symbol
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

_STRING_URL = 'https://string-db.org/api/tsv/interaction_partners'


def string_first_shell(gene, species=9606, min_score=700, limit=50, cache_dir=None, timeout=20):
    """Return the STRING first-shell interactors of ONE gene symbol.

    PRIVACY: the request carries the gene symbol and nothing else. No compound id, no
    measurement and no screen-derived gene LIST leaves the machine — the volcano match
    runs locally, on the frame this returns. A list argument is refused for that reason.

    A STRING score mixes evidence channels, so a high `score` does NOT mean "binds inside
    the cell". Read the channels: `escore` (experiments) and `dscore` (curated databases)
    carry physical evidence; `tscore` (text mining) and `ascore` (co-expression) do not.

    :param str gene: one HGNC symbol, e.g. 'SMARCA2'
    :param int species: NCBI taxon id (9606 = human)
    :param int min_score: combined-score cut; STRING calls 700 "high confidence"
    :param int limit: cap on the shell, highest score first
    :param str cache_dir: write <gene>_<species>_<score>_<limit>.tsv here and re-use it
    :return df: partner | score | escore | dscore | tscore | ascore, sorted by score
    """
    if not isinstance(gene, str):
        raise TypeError('string_first_shell takes ONE symbol — a list would send screen data')
    cache = os.path.join(cache_dir, f'{gene}_{species}_{min_score}_{limit}.tsv') if cache_dir else None
    if cache and os.path.exists(cache):
        raw = pd.read_csv(cache, sep='\t')
        print(f'> STRING {gene}: {len(raw)} partners from cache ({cache})')
    else:
        import io, requests
        r = requests.get(_STRING_URL, timeout=timeout,
                         params={'identifiers': gene, 'species': species, 'caller_identity': 'MS_ML',
                                 'required_score': min_score, 'limit': limit})
        r.raise_for_status()
        raw = pd.read_csv(io.StringIO(r.text), sep='\t')
        if cache:
            os.makedirs(cache_dir, exist_ok=True)
            raw.to_csv(cache, sep='\t', index=False)
        print(f'> STRING {gene}: {len(raw)} partners at score >= {min_score}'
              + (f' — cached to {cache}' if cache else ''))
    return (raw.rename(columns={'preferredName_B': 'partner'})
               [['partner', 'score', 'escore', 'dscore', 'tscore', 'ascore']]
               .sort_values('score', ascending=False).reset_index(drop=True))


def plot_volcano_pareto(df_raw, uniquecontrast, highlight=None, max_layer=1, max_labels=15, p_floor=1e-300,
                        thresh_logfc=1.0, thresh_p=0.05, up_color='#008bfb', down_color='#ff0051',
                        front_color='#2b2b2b', hi_color='#0EA5CE', partners=None,
                        partner_color='#E8B04B', compound=None, struct_dir=None,
                        struct_size=0.45, height=650, width=1000):
    """Interactive volcano for ONE experiment, with the Pareto frontier coloured and labelled.

    Three layers, so fill and outline carry different facts:

    - **fill** = significance and direction — grey for the bulk, `down_color` for a significant
      gene with ``logfc < 0``, `up_color` for one with ``logfc >= 0``;
    - **dark outer ring + label** = the Pareto layers of the down quadrant
      (:func:`pareto_layers`), layer 1 being the genes no other gene beats on depth AND
      confidence; deeper layers fade, so `max_layer` should match the standout gate;
    - **`hi_color` ring** = `highlight`, efficient or not, so a candidate is checked by eye;
    - **`partner_color` ring** = `partners`, e.g. the STRING first shell of `highlight`
      (:func:`string_first_shell`) — a selective event moves the ringed gene and leaves its
      partners in the grey cloud.

    A frontier gene therefore keeps its own fill and gains a ring; the two facts never collide.
    Hover carries gene, logfc, pvalue and the significance flag.

    The dashed lines are **display guides only** (`|logfc| >= thresh_logfc`, `p <= thresh_p`).
    They are NOT the `significant` column, which uses a stricter per-experiment cut — pass
    ``thresh_logfc=None`` to drop them.

    :param df df_raw: per-gene table (genes | uniquecontrast | logfc | pvalue | significant)
    :param str uniquecontrast: the experiment to draw
    :param str highlight: gene to ring and label in `hi_color`
    :param list partners: genes to ring and label in `partner_color`, the ones measured here
    :param str up_color, down_color: fill for significant up / down genes (config ACTIVE_C / SILENT_C)
    :param str compound: SRB id whose structure PNG goes in the top-right corner
    :param str struct_dir: directory of ``<compound>.png`` files (config SRB_PNG_DIR)
    :param float struct_size: structure size, as a fraction of the figure
    :param int max_layer: how many Pareto layers to ring (1 = the frontier only)
    :param str front_color: outline of the Pareto ring, faded for the deeper layers
    :param int max_labels: label at most this many frontier genes, the highest y first
    :return figure: a plotly Figure — call .show() in the notebook
    """
    import plotly.graph_objects as go
    v = df_raw[df_raw['uniquecontrast'] == uniquecontrast].dropna(subset=['genes', 'logfc', 'pvalue'])
    if v.empty:
        raise ValueError(f'no rows for uniquecontrast {uniquecontrast!r}')
    pv = v['pvalue'].to_numpy()
    _pos = pv[pv > 0]
    v = v.assign(y=-np.log10(np.clip(pv, max(_pos.min(), p_floor) if len(_pos) else p_floor, None)),
                 layer=pareto_layers(v['logfc'].to_numpy(), -np.log10(np.clip(
                     pv, max(_pos.min(), p_floor) if len(_pos) else p_floor, None)), max_layer))
    _part = set(partners or ())
    hover = ('<b>%{customdata[0]}</b><br>logfc %{x:.3f}<br>p %{customdata[1]:.2e}'
             '<br>significant %{customdata[2]:.0f}<extra></extra>')
    cd = lambda d: d[['genes', 'pvalue', 'significant']].to_numpy()

    sig = v['significant'] == 1
    fig = go.Figure()
    bulk = v[~sig]
    fig.add_scatter(x=bulk['logfc'], y=bulk['y'], mode='markers', name='not significant',
                    marker=dict(size=4, color='#c9c9c9'), customdata=cd(bulk), hovertemplate=hover)
    for label, hits, colr in [('down', v[sig & (v['logfc'] < 0)], down_color),
                              ('up', v[sig & (v['logfc'] >= 0)], up_color)]:
        if len(hits):
            fig.add_scatter(x=hits['logfc'], y=hits['y'], mode='markers',
                            name=f'significant {label} ({len(hits)})',
                            marker=dict(size=7, color=colr), customdata=cd(hits), hovertemplate=hover)
    for k in range(1, max_layer + 1):
        lay = v[v['layer'] == k].sort_values('y', ascending=False)
        if not len(lay):
            continue
        fade = 1.0 if k == 1 else max(0.25, 0.75 ** k)   # deeper layers read as secondary
        fig.add_scatter(x=lay['logfc'], y=lay['y'], mode='markers+text',
                        name=f'Pareto layer {k} ({len(lay)})',
                        marker=dict(size=13, color='rgba(0,0,0,0)',
                                    line=dict(width=2.2 - 0.5 * k, color=front_color)),
                        opacity=fade,
                        text=['' if g == highlight or g in _part else g if i < max_labels else ''
                              for i, g in enumerate(lay['genes'])],   # those two label themselves
                        textposition='middle right', textfont=dict(size=10, color=front_color),
                        customdata=cd(lay), hovertemplate=hover)
    if len(_part & set(v['genes'])):
        pt = v[v['genes'].isin(_part - {highlight})].sort_values('y', ascending=False)
        fig.add_scatter(x=pt['logfc'], y=pt['y'], mode='markers+text',
                        name=f'{highlight or "STRING"} partners ({len(pt)}/{len(_part)} measured)',
                        marker=dict(size=16, color='rgba(0,0,0,0)',
                                    line=dict(width=1.8, color=partner_color)),
                        text=[g if i < max_labels else '' for i, g in enumerate(pt['genes'])],
                        textposition='bottom center', textfont=dict(size=10, color=partner_color),
                        customdata=cd(pt), hovertemplate=hover)
    if highlight is not None and (v['genes'] == highlight).any():
        h = v[v['genes'] == highlight]
        fig.add_scatter(x=h['logfc'], y=h['y'], mode='markers+text', name=highlight,
                        marker=dict(size=20, color='rgba(0,0,0,0)',
                                    line=dict(width=2.5, color=hi_color)),
                        text=[highlight], textposition='top center',
                        textfont=dict(size=12, color=hi_color),
                        customdata=cd(h), hovertemplate=hover)
    for xl in ([-thresh_logfc, thresh_logfc] if thresh_logfc else []):
        fig.add_vline(x=xl, line=dict(dash='dash', width=1, color='#999'))
    if thresh_p:
        fig.add_hline(y=-np.log10(thresh_p), line=dict(dash='dash', width=1, color='#999'))
    if compound and struct_dir:
        _png = os.path.join(struct_dir, f'{compound}.png')
        if os.path.exists(_png):
            import base64
            with open(_png, 'rb') as _fh:
                _uri = 'data:image/png;base64,' + base64.b64encode(_fh.read()).decode()
            fig.add_layout_image(source=_uri, xref='paper', yref='paper', x=1, y=1,
                                 sizex=struct_size, sizey=struct_size, xanchor='right',
                                 yanchor='top', sizing='contain', layer='above')
        else:
            print(f'> no structure png for {compound} in {struct_dir}')
    fig.update_layout(template='simple_white', height=height, width=width,
                      title=f'{uniquecontrast} — {int((v["layer"] == 1).sum())} genes on the frontier',
                      xaxis_title='logfc', yaxis_title='-log10(p-value)',
                      legend=dict(orientation='v', x=1.02, xanchor='left', y=1, yanchor='top'))   # outside: never on a point
    return fig



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Gene-standout reports — one enriched table and one HTML report per target
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

STANDOUT_COLS = ['compound', 'plate', 'logfc', 'pvalue', 'layer', 'd_any', 'd_bulk', 'density',
                 'n_frontier', 'ndown', 'activity', 'partners_down', 'partners_logfc']


def standout_table(df_raw, MS, gene, cm2rm=(), partners=(), max_layer=2, radius=0.25, scale_pct=99):
    """Run :func:`rank_gene_standout` for one gene, then attach compound, plate and activity.

    The single-target cell and the multi-target loop share this, so both read the same columns.
    An empty frame comes back when no volcano qualifies — the caller skips that gene.

    :param df df_raw: per-gene table (genes | uniquecontrast | logfc | pvalue | significant)
    :param df MS: per-compound table (compound | ndown | activity)
    :param str gene: the target symbol
    :param iterable cm2rm: compounds dropped from every analysis (contaminants / controls / ...)
    :param iterable partners: co-regulated genes to control for; empty leaves the columns NaN
    :return df: one row per experiment, sorted by d_any descending
    """
    s = rank_gene_standout(df_raw, gene, max_layer=max_layer, radius=radius, scale_pct=scale_pct)
    meta = df_raw.drop_duplicates('uniquecontrast').set_index('uniquecontrast')
    s['compound'] = s['uniquecontrast'].map(meta['compound'])
    s['plate'] = s['uniquecontrast'].map(meta['MSPlate'])
    s = (s[~s['compound'].isin(set(cm2rm))]
         .merge(MS[['compound', 'ndown', 'activity']], on='compound', how='left'))
    s[['partners_down', 'partners_logfc']] = np.nan
    if len(list(partners)) and len(s):
        p = df_raw[df_raw['genes'].isin(partners) & df_raw['uniquecontrast'].isin(s['uniquecontrast'])]
        p = p.assign(_down=(p['significant'] == 1) & (p['logfc'] < 0))
        s[['partners_down', 'partners_logfc']] = (
            p.groupby('uniquecontrast').agg(partners_down=('_down', 'sum'),
                                            partners_logfc=('logfc', 'mean'))
             .reindex(s['uniquecontrast']).to_numpy())
    return s.reset_index(drop=True)


def standout_report_html(df_raw, gene, sel, max_layer=2, cols=None, up_color='#008bfb',
                         down_color='#ff0051', partners=None, struct_dir=None, struct_size=0.45,
                         max_volcanoes=0, note=''):
    """Build a one-target HTML report: the standout table, then one volcano per row.

    plotly.js loads from the CDN once, on the first figure, so the file stays small enough to
    open straight from Dropbox. `max_volcanoes` caps the heaviest targets (0 = no cap).

    :param df sel: the rows to report, already filtered and ordered (see :func:`standout_table`)
    :param int max_volcanoes: draw at most this many figures, the table still lists every row
    :param str note: one extra sentence under the heading, e.g. the partner set used
    :return str: the complete HTML document
    """
    cols = [c for c in (cols or STANDOUT_COLS) if c in sel.columns]
    draw = sel if not max_volcanoes else sel.head(max_volcanoes)
    blocks = [f'<h1>{gene} — under-appreciated compounds</h1>',
              f'<p>{len(sel)} volcanoes where {gene} is <b>not</b> significant yet sits within '
              f'Pareto layer {max_layer}, ranked by isolation (d_any). {pd.Timestamp.today():%Y-%m-%d}.'
              + (f' {note}' if note else '')
              + (f' Figures shown for the first {len(draw)}.' if len(draw) < len(sel) else '') + '</p>',
              sel[cols].to_html(index=False, float_format='%.3g')]
    for i, row in draw.reset_index(drop=True).iterrows():
        fig = plot_volcano_pareto(df_raw, row['uniquecontrast'], highlight=gene, max_layer=max_layer,
                                  up_color=up_color, down_color=down_color, partners=partners,
                                  compound=row['compound'], struct_dir=struct_dir,
                                  struct_size=struct_size)
        blocks.append(f"<h2>#{i + 1} — {row['compound']} — {row['plate']} — {row['activity']} "
                      f"(ndown {row['ndown']:.0f}) — d_any {row['d_any']:.3f}</h2>")
        blocks.append(fig.to_html(full_html=False, include_plotlyjs='cdn' if i == 0 else False))
    return ('<!doctype html><meta charset="utf-8">'
            f'<title>{gene} standout report</title>'
            '<body style="font-family:system-ui;max-width:1100px;margin:24px auto">'
            + '\n'.join(blocks) + '</body>')


def mols_grid_svg(smiles, legends=None, per_row=4, size=(260, 210)):
    """Return an inline SVG grid of molecules, ready to drop into an HTML report.

    Inline SVG, not a PNG file: the grid scales, stays sharp and needs no second file next to
    the report. A smiles RDKit cannot parse is skipped together with its legend.

    :param iterable smiles: one smiles per molecule
    :param list legends: the label under each molecule, same order as `smiles`
    :param int per_row: molecules per row
    :param tuple size: (width, height) of one cell, in px
    :return str: an ``<svg>`` element, or '' when nothing parses
    """
    from rdkit import Chem
    from rdkit.Chem import Draw
    smiles = list(smiles)
    legends = list(legends if legends is not None else [''] * len(smiles))
    with Chem.rdBase.BlockLogs():          # the caller reports the counts; no per-smiles spam here
        keep = [(Chem.MolFromSmiles(str(s)), str(g)) for s, g in zip(smiles, legends)]
    keep = [(m, g) for m, g in keep if m is not None]
    if not keep:
        return ''
    svg = Draw.MolsToGridImage([m for m, _ in keep], legends=[g for _, g in keep],
                               molsPerRow=min(per_row, len(keep)), subImgSize=size, useSVG=True)
    svg = svg.data if hasattr(svg, 'data') else str(svg)
    return svg[svg.find('<svg'):]          # drop the xml declaration so it embeds in a page
