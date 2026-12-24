"""Direct-measurement answer to the R2/R3 transport objection: build a REAL heterogeneous leaderboard
from models whose per-molecule test scores are in hand on the frozen split---fingerprints (LightGBM, RF),
pretrained-transformer embeddings (ChemBERTa, MoLFormer), and GNNs (GIN, GCN, GAT, AttentiveFP)---and
compute selection reliability from the FULLY OBSERVED K x K DeLong covariance: nothing transported, no
equicorrelation assumed, no plugged-in mu. If PCS is low here too, the published-scalar verdict is
corroborated by a leaderboard whose covariance was actually observed.
"""
import os, glob, json, numpy as np
from law import fast_delong
from selection import pcs_integral
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(__file__); ART = os.path.join(HERE, '..', 'artifact')
ORDER = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']
RNG = np.random.default_rng(20260727)


def load_models(name):
    """one score vector per real model family member (seed 0 for GNNs)."""
    models = {}
    for f in sorted(glob.glob(os.path.join(ART, 'predictions', name, '*.csv'))):
        arr = np.loadtxt(f, delimiter=',', skiprows=1)
        if arr.ndim == 2 and arr.shape[0] > 20:
            models[os.path.basename(f)[:-4]] = (arr[:, 1].astype(int), arr[:, 2])
    for f in sorted(glob.glob(os.path.join(ART, 'predictions_deep', name, '*_s0.csv'))):
        arr = np.loadtxt(f, delimiter=',', skiprows=1)
        if arr.ndim == 2 and arr.shape[0] > 20:
            models[os.path.basename(f)[:-7]] = (arr[:, 1].astype(int), arr[:, 2])
    return models


def mc_pcs_fullcov(mus, cov, nsim=200000):
    best = int(np.argmax(mus))
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(mus)))
    X = mus[None, :] + RNG.standard_normal((nsim, len(mus))) @ L.T
    return float(np.mean(np.argmax(X, 1) == best))


def bootstrap_rank1(y, S, B=4000):
    best_full = int(np.argmax([roc_auc_score(y, S[k]) for k in range(len(S))]))
    hits = used = 0; n = len(y)
    for _ in range(B):
        idx = RNG.integers(0, n, n); yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        ab = [roc_auc_score(yb, S[k][idx]) for k in range(len(S))]
        used += 1; hits += (int(np.argmax(ab)) == best_full)
    return hits / used if used else float('nan')


def main():
    out = {}
    for name in ORDER:
        M = load_models(name)
        if len(M) < 4:
            continue
        y = M[next(iter(M))][0]
        names = list(M); S = [M[k][1] for k in names]
        aucs, cov = fast_delong(np.vstack(S), y)
        aucs = np.asarray(aucs); cov = np.asarray(cov)
        order = np.argsort(-aucs)
        sig = float(np.mean(np.sqrt(np.diag(cov))))
        d = np.sqrt(np.outer(np.diag(cov), np.diag(cov))); R = cov / d
        rbar = float((R.sum() - len(aucs)) / (len(aucs) * (len(aucs) - 1)))
        pcs_obs = mc_pcs_fullcov(aucs, cov)                       # DIRECT: observed Sigma, observed mu
        pcs_cf = pcs_integral(aucs, sig, max(min(rbar, 0.999), 0.0))  # one-factor w/ observed sig,rbar
        b1 = bootstrap_rank1(y, S)                                # assumption-free empirical rank-1 freq
        top = aucs[order]; spread = float(top[0] - top[min(4, len(top) - 1)])
        out[name] = {'K': len(aucs), 'best_model': names[int(order[0])], 'best_auc': round(float(aucs[order[0]]), 3),
                     'runnerup': names[int(order[1])], 'runnerup_auc': round(float(aucs[order[1]]), 3),
                     'obs_mean_r': round(rbar, 3), 'obs_mean_sigma': round(sig, 4), 'top5_spread': round(spread, 3),
                     'PCS_observed_fullcov': round(pcs_obs, 3), 'PCS_closedform': round(pcs_cf, 3),
                     'bootstrap_rank1_freq': round(b1, 3)}
        print(f"{name:8s} K={len(aucs)} best={names[int(order[0])]}({aucs[order[0]]:.3f}) r~{rbar:.2f} | "
              f"PCS_obs={pcs_obs:.3f} PCS_cf={pcs_cf:.3f} boot_rank1={b1:.3f}")
    json.dump(out, open(os.path.join(ART, 'selection_observed.json'), 'w'), indent=1)
    mx = max(abs(v['PCS_observed_fullcov'] - v['bootstrap_rank1_freq']) for v in out.values())
    print(f"\nMAX |PCS_observed_fullcov - bootstrap_rank1| = {mx:.3f}")
    print("observed-covariance PCS (no transport) per task:",
          {k: v['PCS_observed_fullcov'] for k, v in out.items()})


if __name__ == '__main__':
    main()
