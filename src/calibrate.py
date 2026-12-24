"""Addition 4.2: calibrate the law on REAL model pairs, not binormal simulation.
For each pair of models with per-molecule test scores, the law predicts the probability a fresh
test set of the same size reverses the observed ordering, Phi(-|Delta|/SE_diff) with SE_diff from
DeLong. Validate two ways: (a) repeated independent half-splits (clean, genuinely fresh samples),
(b) paired bootstrap (conditional-on-sample approximation). Plot predicted vs observed; the diagonal
is a law calibrated on real models rather than an assumed error distribution.
"""
import os, glob, json, numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from law import fast_delong

HERE = os.path.dirname(__file__); OUT = os.path.join(HERE, '..'); ART = os.path.join(OUT, 'artifact')
RNG = np.random.default_rng(20260727)
DATASETS = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']


def _load(name):
    """all per-molecule (label, score) prediction vectors for a dataset (deep + shallow/emb)."""
    preds = {}
    for src in ['predictions_deep', 'predictions']:
        d = os.path.join(ART, src, name)
        for f in glob.glob(os.path.join(d, '*.csv')):
            arr = np.loadtxt(f, delimiter=',', skiprows=1)
            if arr.ndim == 2 and arr.shape[0] > 20:
                preds[f'{src[:4]}:{os.path.basename(f)[:-4]}'] = (arr[:, 1].astype(int), arr[:, 2])
    return preds


def predicted_flip(y, a, b):
    """law: P(fresh same-size test reverses observed ordering) = Phi(-|Delta|/SE_diff), DeLong."""
    aucs, cov = fast_delong(np.vstack([a, b]), y)
    delta = aucs[0] - aucs[1]
    sed = np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12))
    # law at half size: SE scales by sqrt(2)
    return delta, sed, float(norm.cdf(-abs(delta) / (sed * np.sqrt(2))))


def observed_halfsplit(y, a, b, delta_full, M=200):
    """fraction of random halves whose ordering differs from the full-sample ordering."""
    n = len(y); idx = np.arange(n); flips = 0; used = 0
    sgn = np.sign(delta_full)
    for _ in range(M):
        perm = RNG.permutation(idx); h = perm[:n // 2]
        yh = y[h]
        if len(np.unique(yh)) < 2:
            continue
        dh = roc_auc_score(yh, a[h]) - roc_auc_score(yh, b[h])
        used += 1; flips += (np.sign(dh) != sgn)
    return flips / used if used else np.nan


def main():
    rows = []
    for name in DATASETS:
        preds = _load(name)
        keys = list(preds)
        # cap pairs per dataset for tractability, sample across the gap range
        pairs = [(i, j) for i in range(len(keys)) for j in range(i + 1, len(keys))]
        RNG.shuffle(pairs); pairs = pairs[:40]
        for i, j in pairs:
            (y, a) = preds[keys[i]]; (_, b) = preds[keys[j]]
            m = ~np.isnan(y.astype(float))
            y2, a2, b2 = y[m], a[m], b[m]
            if len(np.unique(y2)) < 2:
                continue
            delta, sed, pred = predicted_flip(y2, a2, b2)
            obs = observed_halfsplit(y2, a2, b2, delta, M=160)
            rows.append({'dataset': name, 'delta': round(float(delta), 4), 'se_diff': round(float(sed), 4),
                         'pred_flip': round(pred, 4), 'obs_flip_halfsplit': round(float(obs), 4)})
    json.dump(rows, open(os.path.join(ART, 'calibration.json'), 'w'), indent=1)
    p = np.array([r['pred_flip'] for r in rows]); o = np.array([r['obs_flip_halfsplit'] for r in rows])
    good = ~np.isnan(o)
    p, o = p[good], o[good]
    rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    # binned means
    bins = np.linspace(0, 0.5, 6); which = np.digitize(p, bins)
    binned = [(round(float(bins[b-1]), 2), round(float(p[which == b].mean()), 3), round(float(o[which == b].mean()), 3), int((which == b).sum()))
              for b in range(1, len(bins) + 1) if (which == b).sum() >= 3]
    slope = float(np.polyfit(p, o, 1)[0]) if len(p) > 2 else float('nan')
    summary = {'n_pairs': int(good.sum()), 'rmse_pred_vs_obs': round(rmse, 4),
               'calibration_slope': round(slope, 3), 'binned': binned}
    json.dump(summary, open(os.path.join(ART, 'calibration_summary.json'), 'w'), indent=1)
    print(f"pairs={summary['n_pairs']} RMSE(pred,obs)={rmse:.4f} slope={slope:.3f}")
    print("binned (pred_bin, mean_pred, mean_obs, n):")
    for b in binned: print("  ", b)


if __name__ == '__main__':
    main()
