"""OGB-split evaluation engine: diverse base learners -> cached valid/test probs
-> Caruana greedy ensemble selection on validation -> seal on test w/ bootstrap CI.

Every learner is a shallow classifier on precomputed features (fingerprints,
physchem descriptors, or frozen ChemBERTa embeddings) => training-free by the
directive. The deep model (ChemBERTa) is inference-only; only a linear/tree head
is fit. Selection uses validation only; test is scored once per sealed config.
"""
import os, warnings, numpy as np
warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import lightgbm as lgb
import xgboost as xgb
from ogb_data import load_ogb

FEAT = os.path.join(os.path.dirname(__file__), '..', 'data', 'feat_ogb')
EMB = os.path.join(os.path.dirname(__file__), '..', 'data', 'emb_ogb', 'chemberta_mtr')
BLOCKS = ['morgan2c', 'morgan3c', 'morgan2b', 'maccs', 'avalon', 'rdkit2d']


def load_all(name):
    d = np.load(os.path.join(FEAT, f'{name}.npz'), allow_pickle=True)
    blocks = {k: d[k].astype(np.float32) for k in BLOCKS}
    r = blocks['rdkit2d'].astype(np.float64)
    r[~np.isfinite(r)] = 0.0
    blocks['rdkit2d'] = np.clip(r, -1e6, 1e6).astype(np.float32)
    emb = np.load(os.path.join(EMB, f'{name}.npy')).astype(np.float32)
    blocks['emb'] = emb
    Y = d['Y']; tasks = list(d['tasks'])
    _, _, _, split = load_ogb(name)
    return blocks, Y, tasks, split


def _X(blocks, names):
    return np.concatenate([blocks[n] for n in names], axis=1).astype(np.float32)


# ---- learner factories (n_jobs kept modest; we parallelize across tasks) ----
def _lgbm(pw, nj): return lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=63,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
    min_child_samples=10, n_jobs=nj, scale_pos_weight=pw, verbosity=-1)
def _xgb(pw, nj): return xgb.XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=6,
    subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, min_child_weight=2,
    tree_method='hist', n_jobs=nj, scale_pos_weight=pw, eval_metric='auc')
def _rf(pw, nj): return RandomForestClassifier(n_estimators=800, max_features='sqrt',
    min_samples_leaf=2, class_weight='balanced_subsample', n_jobs=nj)
def _et(pw, nj): return ExtraTreesClassifier(n_estimators=800, max_features='sqrt',
    min_samples_leaf=2, class_weight='balanced_subsample', n_jobs=nj)
def _lr(pw, nj): return LogisticRegression(C=1.0, max_iter=3000, class_weight='balanced')

# key -> (factory, feature_blocks, needs_scaling)
LEARNERS = {
    'lgbm_fp': (_lgbm, ['morgan2c', 'morgan3c', 'maccs', 'avalon', 'rdkit2d'], False),
    'xgb_fp':  (_xgb,  ['morgan2c', 'morgan3c', 'maccs', 'avalon', 'rdkit2d'], False),
    'rf_fp':   (_rf,   ['morgan2c', 'morgan3c', 'maccs', 'avalon', 'rdkit2d'], False),
    'et_fp':   (_et,   ['morgan2c', 'morgan3c', 'maccs', 'avalon', 'rdkit2d'], False),
    'rf_desc': (_rf,   ['rdkit2d', 'maccs'], False),
    'lr_fp':   (_lr,   ['morgan2b', 'maccs', 'avalon', 'rdkit2d'], True),
    'lgbm_emb':(_lgbm, ['emb'], False),
    'lr_emb':  (_lr,   ['emb'], True),
}


def _pw(y):
    npos = float((y == 1).sum()); nneg = float((y == 0).sum())
    return nneg / max(npos, 1.0)


def _fit_one(Xtr, ytr, Xva, Xte, factory, scale, nj):
    m = ~np.isnan(ytr)
    Xtr, ytr = Xtr[m], ytr[m].astype(int)
    if len(np.unique(ytr)) < 2:
        c = ytr.mean() if len(ytr) else 0.5
        return np.full(len(Xva), c), np.full(len(Xte), c)
    if scale:
        sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xva = sc.transform(Xva); Xte = sc.transform(Xte)
    est = factory(_pw(ytr), nj)
    est.fit(Xtr, ytr)
    return est.predict_proba(Xva)[:, 1], est.predict_proba(Xte)[:, 1]


def fit_all(name, learner_keys=None, njobs=12):
    """Fit every (learner, task); return dict key->{'valid':[t]->p, 'test':[t]->p}, Y, split, tasks."""
    if learner_keys is None:
        learner_keys = list(LEARNERS)
    blocks, Y, tasks, (tr, va, te) = load_all(name)
    Xc = {k: _X(blocks, LEARNERS[k][1]) for k in learner_keys}
    jobs = []
    meta = []
    single_task = Y.shape[1] == 1
    per_est_nj = 8 if single_task else 2
    for k in learner_keys:
        fac, feats, scale = LEARNERS[k]
        X = Xc[k]
        for t in range(Y.shape[1]):
            jobs.append(delayed(_fit_one)(X[tr], Y[tr, t], X[va], X[te], fac, scale, per_est_nj))
            meta.append((k, t))
    n_par = 1 if single_task else njobs
    res = Parallel(n_jobs=n_par, backend='loky')(jobs)
    out = {k: {'valid': [None] * Y.shape[1], 'test': [None] * Y.shape[1]} for k in learner_keys}
    for (k, t), (pv, pt) in zip(meta, res):
        out[k]['valid'][t] = pv; out[k]['test'][t] = pt
    return out, Y, (tr, va, te), tasks


def mean_auc(probs_by_task, Y, idx):
    aucs = []
    for t in range(Y.shape[1]):
        y = Y[idx, t]; m = ~np.isnan(y)
        if m.sum() < 2 or len(np.unique(y[m])) < 2:
            continue
        aucs.append(roc_auc_score(y[m], probs_by_task[t][m]))
    return float(np.mean(aucs)) if aucs else float('nan')


def _weighted(preds, keys, weights, split_key):
    """Combine per-learner per-task probs -> [t]->prob vector."""
    T = len(preds[keys[0]][split_key])
    out = []
    W = sum(weights)
    for t in range(T):
        v = np.zeros_like(preds[keys[0]][split_key][t], dtype=float)
        for w, k in zip(weights, keys):
            v += w * preds[k][split_key][t]
        out.append(v / W)
    return out


def greedy_select(preds, Y, va, keys, rounds=50):
    """Caruana greedy ensemble selection maximizing validation mean-AUC (with replacement)."""
    chosen = []
    # init with single best on valid
    best_k, best_s = None, -1
    for k in keys:
        s = mean_auc(preds[k]['valid'], Y, va)
        if s > best_s: best_s, best_k = s, k
    chosen.append(best_k)
    for _ in range(rounds - 1):
        best_k, best_s = None, -1
        for k in keys:
            w = _count_weights(chosen + [k], keys)
            comb = _weighted(preds, keys, w, 'valid')
            s = mean_auc(comb, Y, va)
            if s > best_s: best_s, best_k = s, k
        chosen.append(best_k)
    return _count_weights(chosen, keys), best_s


def _count_weights(chosen, keys):
    from collections import Counter
    c = Counter(chosen)
    return [c.get(k, 0) for k in keys]
