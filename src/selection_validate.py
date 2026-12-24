"""Close the R1 objection (grok #1, gemini biggest-fix): the one-factor equicorrelated PCS with a
common sigma and plugged-in mu is an idealization on multi-source scalars. Here we validate it on
REAL per-molecule scores, where the full heterogeneous covariance and a non-parametric bootstrap are
both available. For each task we build a K-model leaderboard from the deep matrix (one seed per
architecture), and compute three PCS values:
  (1) closed-form one-factor equicorrelated PCS  (common sigma = mean single-model SE, common r = mean
      off-diagonal DeLong correlation),
  (2) full-covariance MC PCS  (draw from MVN(mu, Sigma_emp) with the empirical K x K DeLong covariance:
      heterogeneous variances AND heterogeneous pairwise r),
  (3) non-parametric bootstrap PCS  (resample molecules, recompute all K AUCs, P(argmax preserved)).
Agreement of (1) with (2) and (3) shows the one-factor transport is not an artifact.
"""
import os, glob, json, numpy as np
from law import fast_delong
from selection import pcs_integral
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(__file__); ART = os.path.join(HERE, '..', 'artifact')
ORDER = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']
RNG = np.random.default_rng(20260727)


def deep_leaderboard(name):
    """one prediction vector per architecture (seed 0) -> (y, [scores_1..scores_K], arch names)."""
    dd = os.path.join(ART, 'predictions_deep', name); cols = {}
    for f in sorted(glob.glob(os.path.join(dd, '*_s0.csv'))):
        arr = np.loadtxt(f, delimiter=',', skiprows=1)
        if arr.ndim == 2 and arr.shape[0] > 20:
            cols[os.path.basename(f)[:-7]] = (arr[:, 1].astype(int), arr[:, 2])
    if not cols:
        return None
    archs = list(cols); y = cols[archs[0]][0]
    S = np.vstack([cols[a][1] for a in archs])
    return y, S, archs


def emp_cov(y, S):
    """empirical K x K DeLong covariance of the K AUC estimates + the K AUCs."""
    K = S.shape[0]
    aucs, _ = fast_delong(S[:2], y)  # seed pair to get shapes; recompute full below
    # fast_delong handles arbitrary K predictors
    aucs, cov = fast_delong(S, y)
    return np.asarray(aucs), np.asarray(cov)


def mc_pcs_fullcov(mus, cov, nsim=200000):
    best = int(np.argmax(mus))
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(mus)))
    Z = RNG.standard_normal((nsim, len(mus)))
    X = mus[None, :] + Z @ L.T
    return float(np.mean(np.argmax(X, 1) == best))


def bootstrap_pcs(y, S, B=4000):
    n = len(y); best_full = int(np.argmax([roc_auc_score(y, S[k]) for k in range(S.shape[0])]))
    hits = 0; used = 0
    for _ in range(B):
        idx = RNG.integers(0, n, n); yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        ab = [roc_auc_score(yb, S[k][idx]) for k in range(S.shape[0])]
        used += 1; hits += (int(np.argmax(ab)) == best_full)
    return hits / used if used else np.nan


def main():
    rows = []
    for name in ORDER:
        lb = deep_leaderboard(name)
        if lb is None:
            continue
        y, S, archs = lb
        mus, cov = emp_cov(y, S)
        sig = float(np.mean(np.sqrt(np.diag(cov))))
        d = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        R = cov / d
        rbar = float((R.sum() - len(mus)) / (len(mus) * (len(mus) - 1)))
        cf = pcs_integral(mus, sig, max(min(rbar, 0.999), 0.0))
        mc = mc_pcs_fullcov(mus, cov)
        bs = bootstrap_pcs(y, S)
        rows.append({'task': name, 'K': len(mus), 'mean_sigma': round(sig, 4), 'mean_r': round(rbar, 3),
                     'PCS_closedform': round(cf, 3), 'PCS_fullcov_mc': round(mc, 3),
                     'PCS_bootstrap': round(bs, 3),
                     'abs_err_cf_mc': round(abs(cf - mc), 3), 'abs_err_cf_bs': round(abs(cf - bs), 3)})
        print(f"{name:8s} K={len(mus)} r~{rbar:.2f} sig={sig:.3f} | closed={cf:.3f} fullcovMC={mc:.3f} "
              f"boot={bs:.3f} | |cf-mc|={abs(cf-mc):.3f} |cf-bs|={abs(cf-bs):.3f}")
    maxmc = max(r['abs_err_cf_mc'] for r in rows); maxbs = max(r['abs_err_cf_bs'] for r in rows)
    summary = {'rows': rows, 'max_abs_err_closedform_vs_fullcov_mc': maxmc,
               'max_abs_err_closedform_vs_bootstrap': maxbs}
    json.dump(summary, open(os.path.join(ART, 'selection_validation.json'), 'w'), indent=1)
    print(f"\nMAX |closed-form - full-cov MC| = {maxmc:.3f} ; MAX |closed-form - bootstrap| = {maxbs:.3f}")


if __name__ == '__main__':
    main()
