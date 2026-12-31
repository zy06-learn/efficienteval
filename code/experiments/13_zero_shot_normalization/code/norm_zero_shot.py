#!/usr/bin/env python3
"""Zero-shot transfer with features normalized within each corpus (no target labels).

Each corpus is held out in turn; the router is fitted on the other three.
Arms: none      the published zero-shot router, which must reproduce the published numbers
      zscore    each feature minus the corpus mean, divided by the corpus standard deviation
      quantile  each feature replaced by its mid-rank in the corpus distribution
The statistics come from the unlabeled features of each corpus's own training rows, the held-out
corpus included. No test row and no label of the held-out corpus is used. Protocol B, ten seeds,
no tuning. The decision threshold is the one with the highest MCC on the validation split.

usage: norm_zero_shot.py run <corpus> [n_seeds]    corpus: cogensumm, frank, ragtruth, unisumeval
       norm_zero_shot.py report                    after all four corpora
       norm_zero_shot.py check                     fast bootstrap against core.paired_cluster_bootstrap
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get('AFR_ROOT', HERE.parent.parent))
OUT = Path(os.environ.get('V3_RUN_DIR', HERE / 'runs')).resolve()
OUT.mkdir(parents=True, exist_ok=True)
os.environ['V3_RUN_DIR'] = str(OUT)
sys.path.insert(0, str(ROOT / 'experiments' / '11_label_budget' / 'code'))
import x1_mixed_at_k as X            # published router path; also puts core and protocol_core on the path
import core, protocol_core as V
ARMS = ['none', 'zscore', 'quantile']
TR = {t: c for c, (t, _) in X.PAIRS.items()}
TE = {e: c for c, (_, e) in X.PAIRS.items()}

def normalize(frame, corpus_of, train, arm):
    if arm == 'none':
        return frame
    out = frame.copy()
    out[X.FEATURES] = out[X.FEATURES].astype(float)
    where = frame['dataset_key'].astype(str).map(corpus_of).to_numpy()
    for corpus, (trkey, _) in X.PAIRS.items():
        rows = where == corpus
        ref_rows = train[train['dataset_key'].astype(str) == trkey]
        for f in X.FEATURES:
            ref = np.sort(ref_rows[f].to_numpy(float)); x = frame.loc[rows, f].to_numpy(float)
            assert np.isfinite(ref).all() and np.isfinite(x).all(), (corpus, f)
            if arm == 'zscore':
                sd = ref.std(); z = (x - ref.mean()) / sd if sd > 0 else np.zeros_like(x)
            else:
                z = (np.searchsorted(ref, x, 'left') + np.searchsorted(ref, x, 'right')) / (2 * len(ref))
            out.loc[rows, f] = z
    return out

_VAL = {}
_isotonic = core.isotonic
def _capture(p_val, y_val, p_test):          # keep the validation scores of the published router call
    _VAL.update(p=np.asarray(p_val), y=np.asarray(y_val))
    return _isotonic(p_val, y_val, p_test)
core.isotonic = _capture

def mcc_threshold():
    """10_revision_experiments/code/p9_fewshot_metrics.py, verbatim rule."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import matthews_corrcoef
    p, y = _VAL['p'], _VAL['y']
    q = np.clip(IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip').fit(p, y).predict(p), 1e-6, 1 - 1e-6)
    grid = np.unique(np.quantile(q, np.linspace(0.02, 0.98, 97)))
    return float(max(grid, key=lambda t: matthews_corrcoef(y, (q >= t).astype(int))))

def scores(y, p, ms, thr):
    m = core.metrics(y, p, ms, threshold=thr, with_risk=False)
    d = np.asarray(p) >= thr
    # errors (unsupported summaries) are the positive class
    return {'auroc': m['auroc'], 'bacc': m['bacc'], 'fnr': float(d[y == 0].mean()),
            'fpr': float((~d[y == 1]).mean()), 'ms': m['ms']}

def run(corpus, n):
    train, test, _a, _v = V.load(with_test_labels=True)
    test = test.reset_index(drop=True)
    y = test['label_supported'].to_numpy(int)
    trkey, tekey = X.PAIRS[corpus]
    tgt = (test['dataset_key'].astype(str) == tekey).to_numpy()
    rows, probs = [], {}
    for arm in ARMS:
        tr, te = normalize(train, TR, train, arm), normalize(test, TE, train, arm)
        base = tr[tr['dataset_key'].astype(str) != trkey].reset_index(drop=True)
        for seed in X.SEEDS[:n]:
            r = X.router(base, te, seed); thr = mcc_threshold()
            for part, mask in (('target', tgt), ('mixture', np.ones(len(y), bool))):
                rows.append({'corpus': corpus, 'arm': arm, 'seed': seed, 'part': part, 'threshold': thr,
                             **scores(y[mask], r['q'][mask], r['ms'][mask], thr)})
            probs[f'{arm}_{seed}'] = r['q']
        f = pd.DataFrame(rows).query('arm == @arm').groupby('part')[['auroc', 'bacc', 'ms']].mean()
        X.log(f'{corpus} {arm}: ' + f.round(4).to_dict('index').__repr__())
    pd.DataFrame(rows).to_csv(OUT / f'PER_SEED_{corpus}.csv', index=False)
    np.savez_compressed(OUT / f'PROBS_{corpus}.npz', **probs)
    (OUT / f'DONE_{corpus}.json').write_text(json.dumps({'seeds': n, 'time': time.ctime()}))

def weighted_auroc(y, p, W):
    """AUROC for each row of integer weights W (draws x n); equals AUROC on the resampled rows."""
    _, g = np.unique(p, return_inverse=True)
    order = np.argsort(g, kind='stable'); starts = np.flatnonzero(np.r_[True, np.diff(g[order]) > 0])
    pos = np.add.reduceat((W * (y == 1))[:, order], starts, axis=1)
    neg = np.add.reduceat((W * (y == 0))[:, order], starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))

def fast_paired_cluster_bootstrap(y, p_a, p_b, groups, seed, draws=2000):
    """core.paired_cluster_bootstrap with the same draws, computed through weights."""
    uniq, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    rng = np.random.default_rng(core.base.stable_seed(seed, "paired_group", "boot"))
    W = np.empty((draws, len(y)))
    for i in range(draws):
        pick = rng.choice(uniq, len(uniq), replace=True)
        W[i] = np.bincount(np.searchsorted(uniq, pick), minlength=len(uniq))[inv]
    W = np.vstack([np.ones(len(y)), W])
    ok = ((W * (y == 1)).sum(1) > 0) & ((W * (y == 0)).sum(1) > 0)
    W = W[ok]
    v = np.mean([weighted_auroc(y, p_a[:, s], W) - weighted_auroc(y, p_b[:, s], W)
                 for s in range(p_a.shape[1])], axis=0)
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return float(v[0]), float(lo), float(hi)

def boot(job):
    corpus, arm, part = job
    test = V.load(with_test_labels=True)[1].reset_index(drop=True)
    mask = ((test['dataset_key'].astype(str) == X.PAIRS[corpus][1]).to_numpy() if part == 'target'
            else np.ones(len(test), bool))
    z = np.load(OUT / f'PROBS_{corpus}.npz')
    P = {a: np.column_stack([z[f'{a}_{s}'] for s in X.SEEDS])[mask] for a in (arm, 'none')}
    d, lo, hi = fast_paired_cluster_bootstrap(test['label_supported'].to_numpy(int)[mask], P[arm],
                                              P['none'], test['doc_group_key'].to_numpy()[mask], 0)
    return {'corpus': corpus, 'arm': arm, 'part': part, 'delta_auroc': d, 'lo': lo, 'hi': hi}

def report():
    from concurrent.futures import ProcessPoolExecutor
    ps = pd.concat([pd.read_csv(OUT / f'PER_SEED_{c}.csv') for c in X.PAIRS])
    pub = pd.read_csv(X.HERE / 'results' / 'mixed_traffic' / 'X1M_SUMMARY.csv').query('frac == 0').set_index('corpus')
    m = ps.groupby(['corpus', 'arm', 'part'])[['auroc', 'bacc', 'fnr', 'fpr', 'ms']].mean()
    gate = {}
    for c in X.PAIRS:
        for part, col in (('target', 'router_tgt_'), ('mixture', 'router_')):
            for k in ('auroc', 'ms'):
                gate[f'{c}/{part}/{k}'] = abs(m.loc[(c, 'none', part), k] - pub.loc[c, f'{col}{k}_mean'])
    e18 = pd.read_csv(ROOT / 'experiments' / '10_revision_experiments' / 'results' / 'E18_fewshot_metrics_p9' / 'FEWSHOT_METRICS.csv').query('frac == 0').set_index('corpus')
    for c in X.PAIRS:
        gate[f'{c}/target/bacc'] = abs(m.loc[(c, 'none', 'target'), 'bacc'] - e18.loc[c, 'bacc'])
    gate = {k: float(v) for k, v in gate.items()}
    quality = max(v for k, v in gate.items() if not k.endswith('/ms'))
    # the recorded environment (AFR_STRICT_GATE=1) must also match the latencies
    ok = quality <= X.GATE and (X.GATE > 1e-9 or max(gate.values()) <= X.GATE)
    (OUT / 'GATE.json').write_text(json.dumps({'pass': ok, 'max_diff': max(gate.values()), **gate}, indent=1))
    print('reproduction gate', ok, max(gate.values()))
    if not ok:
        raise SystemExit(1)
    jobs = [(c, a, p) for c in X.PAIRS for a in ARMS[1:] for p in ('target', 'mixture')]
    with ProcessPoolExecutor(8) as ex:
        b = pd.DataFrame(list(ex.map(boot, jobs)))
    m.reset_index().merge(b, how='left').to_csv(OUT / 'SUMMARY.csv', index=False)
    print(m.reset_index().merge(b, how='left').round(4).to_string(index=False))
    (OUT / 'DONE.json').write_text(json.dumps({'status': 'complete'}))

def check():
    test = V.load(with_test_labels=True)[1].reset_index(drop=True)
    for c, part in (('unisumeval', 'target'), ('ragtruth', 'mixture')):
        mask = (test['dataset_key'].astype(str) == X.PAIRS[c][1]).to_numpy() | (part == 'mixture')
        z = np.load(OUT / f'PROBS_{c}.npz')
        a, b = (np.column_stack([z[f'{k}_{s}'] for s in X.SEEDS])[mask] for k in ('zscore', 'none'))
        arg = (test['label_supported'].to_numpy(int)[mask], a, b, test['doc_group_key'].to_numpy()[mask], 0)
        x, w = core.paired_cluster_bootstrap(*arg, draws=60), fast_paired_cluster_bootstrap(*arg, draws=60)
        assert np.allclose(x, w, atol=1e-10, rtol=0), (x, w)
        print('bootstrap check', c, part, 'max diff', float(np.abs(np.subtract(x, w)).max()))

if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check(); raise SystemExit
    if sys.argv[1] == 'run':
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else len(X.SEEDS))
    else:
        report()
