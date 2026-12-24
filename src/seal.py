"""Bootstrap CI for ROC-AUC on the scaffold TEST set.

A result is 'real' only when the bootstrap CI lower bound clears the incumbent
for that dataset. For multitask sets we bootstrap the *mean-over-tasks* AUC by
resampling test molecules (paired across tasks) so the CI reflects test-set
sampling noise the way the incumbent's seed-std cannot.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def _auc_multitask(Y, P, idx):
    """mean ROC-AUC over tasks on rows `idx` (skip tasks w/ <2 classes or all-nan)."""
    aucs = []
    for t in range(Y.shape[1]):
        y = Y[idx, t]; p = P[idx, t]
        m = ~np.isnan(y)
        if m.sum() < 2 or len(np.unique(y[m])) < 2:
            continue
        aucs.append(roc_auc_score(y[m], p[m]))
    return np.mean(aucs) if aucs else np.nan


def bootstrap_ci(Y, P, n_boot=2000, alpha=0.05, seed=0):
    """Y,P: [n_test, n_tasks] (P = predicted probs, NaN in Y = missing label).
    Returns (point, lo, hi, std) for mean-over-tasks AUC via molecule resampling."""
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    point = _auc_multitask(Y, P, np.arange(n))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[b] = _auc_multitask(Y, P, idx)
    boots = boots[~np.isnan(boots)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi), float(boots.std())
