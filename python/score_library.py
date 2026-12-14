import os, sys
# self-locate repo root (parent of this file's dir) so relative paths (config/, data/, output/) resolve
# no matter where the script is launched from.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(_REPO_ROOT), 'Scripts'))  # shared helpers (Rdkit_tools, ML_Reg)

import json, time, argparse, importlib.util
import numpy as np
import pandas as pd
import yaml
import joblib
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm

import Rdkit_tools as rdkit_tools
import ML_Reg as ML_Reg
from mltrail import Registry, default_config
from mltrail.backends import align_features, resolve_checkpoint

"""
Score a compound library with the MLTrail models the ADME_ML interface serves.

Per endpoint the RF model `adme_<ep>_h237` gives the confidence, and the chemprop model
`adme_<ep>_cp` gives the value where config `webapp.value_model` says so — the same answer the
interface shows. The extra MLTrail classifiers of config SCORE_EXTRA_IDS (the Px activity models)
get a value = P(positive class) and a confidence = the decision margin.

Every pin comes from the ADME_ML config (config ADME_CONFIG), never from a copy here, so a repin
there changes this run too.

    python python/score_library.py --in  output/enumeration/20261214_largeTango/20261214_largeTango.csv \
                                   --out output/enumeration/20261214_largeTango/20261214_largeTango_preds.csv

The run writes one parquet per stage into the work dir and skips a stage that is already there,
so a stopped run continues where it stopped. Delete the work dir to force a full redo.
"""

# raw-unit values from the modelling space; mirrors _INV in ADME_ML webapp/app.py
INV = {'log10': lambda a: np.power(10.0, a),
       'identity': lambda a: a,
       'logit_pct': lambda a: 100.0 / (1.0 + np.power(10.0, -a))}


def adme_helpers(adme_config):
    """
    -Import ``ADME_ML/python/functions.py`` under the name ``adme_fn``: morgan_bits,
     nn_tanimoto_dist and conf_from_terms, the three helpers the deployed confidence is made of.
    -Imported by path, not as ``python.functions``, because this repo owns that name too.
    param str adme_config: path of the ADME_ML config (its repo root is two levels up)
    return module: the imported module
    """
    path = Path(adme_config).resolve().parents[1] / 'python' / 'functions.py'
    spec = importlib.util.spec_from_file_location('adme_fn', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def open_vault(cfg):
    """
    -Open the MLTrail vault of the ADME_ML config (MLTRAIL_VAULT) — the vault its interface serves.
    param dict cfg: the ADME_ML config
    return Registry:
    """
    vault = Path(cfg['MLTRAIL_VAULT'])
    return Registry.from_config({**default_config(), 'registry_path': str(vault / 'registry.json'),
                                 'trained_models_dir': str(vault / 'models'),
                                 'training_sets_dir': str(vault / 'training_sets')})


def load_rf_models(reg, cfg):
    """
    -Load the RF model of every endpoint pinned in MLTRAIL_IDS.rf: the forest, its trained feature
     columns, its confidence calibration and the compound ids of its distance reference blocks.
    -These models give the confidence of every endpoint, and the value of the endpoints that
     webapp.value_model leaves on 'rf'.
    param Registry reg: the vault
    param dict cfg: the ADME_ML config
    return dict: endpoint -> {model, feature_cols, calibration, ref_ids, transform, model_id}
    """
    out = {}
    for ep in cfg['ADME_ENDPOINTS']:
        mid = (cfg.get('MLTRAIL_IDS', {}).get('rf') or {}).get(ep)
        if mid is None:
            print(f'> [note] {ep}: no MLTRAIL_IDS.rf pin, endpoint skipped (it has no confidence)')
            continue
        d = reg.details(int(mid))
        b = joblib.load(d['model_path'])
        out[ep] = {'model': b['model'], 'feature_cols': b['feature_cols'], 'calibration': b['calibration'],
                   'ref_ids': b.get('ref_ids') or {}, 'transform': cfg['ADME_ENDPOINTS'][ep]['transform'],
                   'model_id': int(d['id'])}
    print('> RF models: ' + ', '.join(f"{ep}={c['model_id']}" for ep, c in out.items()))
    return out


def load_cp_models(reg, cfg):
    """
    -Load the chemprop model of every endpoint that config webapp.value_model sends to chemprop
     (MLTRAIL_IDS.chemprop). Each model directory describes itself in deploy_meta.json.
    -They give the VALUE only. The confidence stays the RF one, as in the interface.
    param Registry reg: the vault
    param dict cfg: the ADME_ML config
    return dict: endpoint -> {checkpoint, chemprop_bin, tasks, descriptor_cols, transform, model_id}
    """
    out, cp_bin = {}, os.path.expanduser(cfg['CHEMPROP_TRANSFER']['chemprop_bin'])
    for ep, which in (cfg.get('webapp', {}).get('value_model') or {}).items():
        mid = (cfg.get('MLTRAIL_IDS', {}).get('chemprop') or {}).get(ep)
        if which != 'chemprop' or mid is None:
            continue
        d = reg.details(int(mid))
        meta = json.loads((Path(d['model_path']) / 'deploy_meta.json').read_text())
        out[ep] = {'checkpoint': str(resolve_checkpoint(d['model_path'])), 'chemprop_bin': cp_bin,
                   'tasks': meta['tasks'], 'descriptor_cols': meta['descriptor_cols'],
                   'transform': meta['transform'], 'model_id': int(d['id'])}
    print('> chemprop value models: ' + ', '.join(f"{ep}={c['model_id']}" for ep, c in out.items()))
    return out


def load_extras(reg, ids):
    """
    -Load the extra MLTrail classifiers scored beside the ADME endpoints (config SCORE_EXTRA_IDS).
    -Their value is P(positive class) and their confidence the decision margin |2p - 1|: 0 at the
     0.5 boundary, 1 at a unanimous forest. A per-tree std says nothing more here, because the
     trees vote 0/1.
    param Registry reg: the vault
    param list ids: MLTrail model ids
    return dict: experiment_name -> {model, feature_cols, pos_idx, model_id}
    """
    out = {}
    for mid in ids:
        d = reg.details(int(mid))
        b = joblib.load(d['model_path'])
        out[d['experiment_name']] = {'model': b['model'], 'feature_cols': b['feature_cols'],
                                     'pos_idx': int(np.argmax(b['model'].classes_)), 'model_id': int(d['id'])}
    print('> extra classifiers: ' + ', '.join(f"{n}={c['model_id']}" for n, c in out.items()))
    return out


def featurize(df, work, chunk, n_jobs):
    """
    -Compute the H237 features (4,469 columns, the feature set of every model here) chunk by chunk
     and cache each chunk as work/feat_<i>.parquet. A chunk already there is not computed again.
    -A compound whose smiles RDKit cannot parse leaves the chunk; the assembly gives it NaN.
    param df: df[compound, smiles], one row per compound
    param Path work: the work dir
    param int chunk: compounds per chunk
    param int n_jobs: processes for the descriptor block
    return list: the chunk paths, in input order
    """
    paths = []
    for i, start in enumerate(range(0, len(df), chunk)):
        p = work / f'feat_{i:04d}.parquet'
        if not p.exists():
            rdkit_tools.compute_H237_features(df.iloc[start:start + chunk], n_jobs=n_jobs, v=False).to_parquet(p, index=False)
        paths.append(p)
    print(f'> H237 features: {len(paths)} chunks of {chunk:,} in {work}')
    return paths


def reference_blocks(reg, c, adme):
    """
    -Morgan bits of the reference compounds of each distance term of one endpoint: the ids the
     bundle names (ref_ids) and the smiles of the archived training set.
    -float32, so the matmul inside nn_tanimoto_dist copies nothing.
    param Registry reg: the vault
    param dict c: one load_rf_models entry
    param module adme: the ADME_ML helpers
    return dict: term -> (n_ref, 2048) bits
    """
    ts = reg.load_training_set(int(c['model_id']))
    smi = ts.set_index('compound_id' if 'compound_id' in ts else 'compound')['smiles']
    smi = smi[~smi.index.duplicated()]
    out = {}
    for t in c['calibration']['conf_terms']:
        ids = [i for i in c['ref_ids'].get(t, []) if i in smi.index]
        # a short block would shift the distance under a calibration fitted on the whole block
        if len(ids) < len(c['ref_ids'].get(t, [])) or not ids:
            raise ValueError(f"model {c['model_id']}: {t} reference block incomplete in the vault "
                             f"({len(ids)} of {len(c['ref_ids'].get(t, []))}); the confidence would not match the interface")
        out[t] = adme.morgan_bits(smi.loc[ids].tolist()).astype(np.float32)
    return out


def tree_predictions(c, feats, n_jobs):
    """
    -Predict one feature chunk with every tree of one forest: the mean is the value (back in raw
     units), the std is the uncertainty term of the confidence.
    param dict c: one load_rf_models entry
    param df feats: one H237 chunk
    param int n_jobs: threads (a tree predict releases the GIL)
    return tuple: (value, uq_std) arrays
    """
    X = align_features(feats, c['feature_cols']).to_numpy()
    per_tree = np.stack(Parallel(n_jobs=n_jobs, prefer='threads')(delayed(e.predict)(X) for e in c['model'].estimators_))
    return INV[c['transform']](per_tree.mean(axis=0)), per_tree.std(axis=0)


def distance_terms(qbits, ref, dist_chunk, adme):
    """
    -Nearest-neighbour Tanimoto distance of every query row to each reference block, in query
     blocks of dist_chunk rows (the intermediate is dist_chunk x n_ref floats).
    param array qbits: (n_query, 2048) query fingerprints
    param dict ref: term -> reference bits
    param int dist_chunk: query rows per block
    param module adme: the ADME_ML helpers
    return dict: term -> (n_query,) distances
    """
    return {t: np.concatenate([adme.nn_tanimoto_dist(qbits[i:i + dist_chunk], b)
                               for i in range(0, len(qbits), dist_chunk)])
            for t, b in ref.items()}


def score_rf(reg, rf, feat_paths, work, adme, n_jobs, dist_chunk):
    """
    -Score every RF endpoint over the feature chunks and write work/rf_<ep>.parquet, one file per
     endpoint, so a stopped run resumes per endpoint.
    -confidence = exp(-clip(a + b*uq_std + one coefficient per distance term, 0) / rmse_cv), the
     calibration the bundle carries and the interface serves (adme_fn.conf_from_terms).
    param Registry reg: the vault
    param dict rf: load_rf_models output
    param list feat_paths: the H237 chunks
    param Path work: the work dir
    param module adme: the ADME_ML helpers
    param int n_jobs: threads for the per-tree predictions
    param int dist_chunk: query rows per Tanimoto block
    return None:
    """
    for ep, c in rf.items():
        out_p = work / f'rf_{ep}.parquet'
        if out_p.exists():
            continue
        t0 = time.time()
        ref = reference_blocks(reg, c, adme)
        print(f"> {ep} (RF id {c['model_id']}): confidence = uq_std + " +
              ', '.join(f'{t} ref {len(b):,}' for t, b in ref.items()), flush=True)
        parts = []
        for p in tqdm(feat_paths, desc=f'{ep} (RF)', unit='chunk'):
            feats = pd.read_parquet(p)
            value, std = tree_predictions(c, feats, n_jobs)
            qbits = feats[[col for col in feats.columns if col.startswith('F')]].to_numpy(np.float32)
            conf = adme.conf_from_terms(pd.DataFrame({'uq_std': std, **distance_terms(qbits, ref, dist_chunk, adme)}),
                                        c['calibration'])
            parts.append(pd.DataFrame({'compound': feats['compound'].to_numpy(),
                                       f'{ep}_pred': value, f'{ep}_confidence': conf}))
        pd.concat(parts, ignore_index=True).to_parquet(out_p, index=False)
        print(f'> {ep} (RF): {time.time() - t0:.0f}s -> {out_p}', flush=True)


def score_chemprop(cp, feat_paths, smiles, work, cp_rows, chunk):
    """
    -Score every chemprop endpoint over groups of feature chunks (about cp_rows rows per call, to
     amortise the CLI startup) and write work/cp_<ep>.parquet. The value replaces the RF one.
    -chemprop needs the smiles and the same DS_ descriptor columns it trained on, so each call gets
     the featurized rows plus their smiles.
    param dict cp: load_cp_models output
    param list feat_paths: the H237 chunks
    param series smiles: smiles indexed by compound
    param Path work: the work dir
    param int cp_rows: rows per chemprop call
    param int chunk: rows per feature chunk
    return None:
    """
    groups = [feat_paths[i:i + max(1, cp_rows // chunk)] for i in range(0, len(feat_paths), max(1, cp_rows // chunk))]
    for ep, c in cp.items():
        out_p = work / f'cp_{ep}.parquet'
        if out_p.exists():
            continue
        t0, parts = time.time(), []
        for g in tqdm(groups, desc=f'{ep} (chemprop)', unit='group'):
            feats = pd.concat([pd.read_parquet(p, columns=['compound'] + c['descriptor_cols']) for p in g], ignore_index=True)
            feats = feats.assign(smiles=smiles.reindex(feats['compound']).to_numpy())
            pred = ML_Reg.chemprop_predict_from_checkpoint(
                feats, 'compound', c['checkpoint'], c['chemprop_bin'], target=ep, targets=c['tasks'],
                descriptor_cols=c['descriptor_cols'], workdir=str(work / f'cp_{ep}_wd'))
            parts.append(pd.DataFrame({'compound': feats['compound'].to_numpy(),
                                       f'{ep}_pred': INV[c['transform']](pred['pred_y'].to_numpy(float))}))
        pd.concat(parts, ignore_index=True).to_parquet(out_p, index=False)
        print(f'> {ep} (chemprop): {time.time() - t0:.0f}s -> {out_p}', flush=True)


def score_extras(extras, feat_paths, work):
    """
    -Score every extra classifier over the feature chunks and write work/x_<name>.parquet.
    -value = P(positive class), confidence = |2p - 1|.
    param dict extras: load_extras output
    param list feat_paths: the H237 chunks
    param Path work: the work dir
    return None:
    """
    for name, c in extras.items():
        out_p = work / f'x_{name}.parquet'
        if out_p.exists():
            continue
        t0, parts = time.time(), []
        for p in tqdm(feat_paths, desc=name, unit='chunk'):
            feats = pd.read_parquet(p)
            prob = c['model'].predict_proba(align_features(feats, c['feature_cols']))[:, c['pos_idx']]
            parts.append(pd.DataFrame({'compound': feats['compound'].to_numpy(),
                                       f'{name}_pred': prob, f'{name}_confidence': np.abs(2.0 * prob - 1.0)}))
        pd.concat(parts, ignore_index=True).to_parquet(out_p, index=False)
        print(f'> {name}: {time.time() - t0:.0f}s -> {out_p}', flush=True)


def assemble(df, work, rf, cp, extras, order, out_path):
    """
    -Join every stage onto the input compounds and write the csv: compound, smiles, then
     <endpoint>_pred / <endpoint>_confidence per endpoint, then the extra classifiers.
    -The chemprop value replaces the RF value of its endpoints; the RF confidence stays.
    -A compound that did not featurize keeps its row, with NaN everywhere.
    param df: the input df[compound, smiles]
    param Path work: the work dir
    param dict rf/cp/extras: the loaded models
    param list order: endpoint order of the output columns (config webapp.endpoint_order)
    param str out_path: the csv to write
    return df: the written frame
    """
    out = df[['compound', 'smiles']].copy()
    for ep in rf:
        out = out.merge(pd.read_parquet(work / f'rf_{ep}.parquet'), on='compound', how='left')
    for ep in cp:
        value = pd.read_parquet(work / f'cp_{ep}.parquet').set_index('compound')[f'{ep}_pred']
        out[f'{ep}_pred'] = out['compound'].map(value)
    for name in extras:
        out = out.merge(pd.read_parquet(work / f'x_{name}.parquet'), on='compound', how='left')

    eps = [ep for ep in order if ep in rf] + [ep for ep in rf if ep not in order]
    cols = ['compound', 'smiles'] + [f'{ep}_{k}' for ep in eps for k in ('pred', 'confidence')] \
                                  + [f'{n}_{k}' for n in extras for k in ('pred', 'confidence')]
    out = out[cols]
    out.to_csv(out_path, index=False)
    print(f'> wrote {out.shape[0]:,} rows x {out.shape[1]} columns -> {out_path}')
    return out


if __name__ == "__main__":

    ap = argparse.ArgumentParser(description="Score a library with the MLTrail models of the ADME_ML interface.")
    ap.add_argument('--in', dest='in_path', required=True, help="input csv with a compound and a smiles column")
    ap.add_argument('--out', required=True, help="output csv: one row per input compound")
    ap.add_argument('--config', default='config/config.yaml', help="path to this repo's YAML config")
    ap.add_argument('--work', default=None, help="stage dir (default: <out without .csv>_work)")
    ap.add_argument('--chunk', type=int, default=None, help="compounds per featurize / predict chunk")
    ap.add_argument('--n_jobs', type=int, default=None, help="threads for the per-tree predictions")
    ap.add_argument('--dist_chunk', type=int, default=None, help="query rows per Tanimoto distance block")
    ap.add_argument('--cp_rows', type=int, default=None, help="rows per chemprop call")
    ap.add_argument('--no_chemprop', action='store_true', help="skip the chemprop values: every value comes from RF")
    ap.add_argument('--limit', type=int, default=None, help="score the first N compounds only (smoke test)")
    args = ap.parse_args()

    ## params: this repo's config for the paths and the sizes, the ADME_ML config for the pins
    cfg = yaml.safe_load(open(args.config))
    adme_cfg = yaml.safe_load(open(cfg['ADME_CONFIG']))
    chunk = args.chunk or cfg.get('SCORE_CHUNK', 20000)
    n_jobs = args.n_jobs or cfg.get('SCORE_N_JOBS', 32)
    dist_chunk = args.dist_chunk or cfg.get('SCORE_DIST_CHUNK', 2000)
    cp_rows = args.cp_rows or cfg.get('SCORE_CP_ROWS', 100000)
    work = Path(args.work or (args.out[:-4] if args.out.endswith('.csv') else args.out) + '_work')
    work.mkdir(parents=True, exist_ok=True)

    ## library: stop here when the input does not name its compounds and their smiles
    missing = [c for c in ('compound', 'smiles') if c not in pd.read_csv(args.in_path, nrows=0).columns]
    if missing:
        sys.exit(f'> abort: {args.in_path} has no {missing} column; this script needs compound and smiles')

    df = pd.read_csv(args.in_path, usecols=['compound', 'smiles'])
    df = df.head(args.limit) if args.limit else df
    print(f'> library: {len(df):,} compounds from {args.in_path} | work dir {work}')

    ## models: every pin from the ADME_ML config
    adme = adme_helpers(cfg['ADME_CONFIG'])
    reg = open_vault(adme_cfg)
    rf = load_rf_models(reg, adme_cfg)
    cp = {} if args.no_chemprop else load_cp_models(reg, adme_cfg)
    extras = load_extras(reg, cfg.get('SCORE_EXTRA_IDS', []))

    ## scoring:
    t0 = time.time()
    feat_paths = featurize(df, work, chunk, n_jobs)
    score_rf(reg, rf, feat_paths, work, adme, n_jobs, dist_chunk)
    if cp:
        score_chemprop(cp, feat_paths, df.set_index('compound')['smiles'], work, cp_rows, chunk)
    score_extras(extras, feat_paths, work)
    assemble(df, work, rf, cp, extras, adme_cfg.get('webapp', {}).get('endpoint_order', []), args.out)
    print(f'> done in {(time.time() - t0) / 60:.1f} min')
