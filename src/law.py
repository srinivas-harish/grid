"""Resolvability law for AUROC benchmarks (clean re-implementation; do not import the
draft's module). Hanley-McNeil AUC variance + fast DeLong (Sun & Xu 2014) paired
covariance -> paired minimum-detectable-effect MDE(r) and its inverse n_req(r, delta).

Leg 1 (analytic law) lives here; fast_delong also supplies Leg 2 (measured r).
"""
import numpy as np
from scipy.stats import norm

Z_A = norm.ppf(1 - 0.05 / 2)      # 1.95996
Z_B = norm.ppf(0.80)              # 0.84162
ZSUM = Z_A + Z_B                  # 2.80158


# ---------- Hanley-McNeil analytic AUC variance ----------
def hanley_mcneil_var(auc, n_pos, n_neg):
    a = float(auc)
    Q1 = a / (2 - a)
    Q2 = 2 * a * a / (1 + a)
    return (a * (1 - a) + (n_pos - 1) * (Q1 - a * a) + (n_neg - 1) * (Q2 - a * a)) / (n_pos * n_neg)


# ---------- fast DeLong: AUCs + covariance of AUC estimates ----------
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def fast_delong(scores, labels):
    """scores: [k, N] predictions from k models; labels: [N] in {0,1}.
    Returns (aucs[k], cov[k,k]) — DeLong covariance of the k AUC estimates."""
    labels = np.asarray(labels).astype(int)
    order = (-labels).argsort(kind='mergesort')     # positives first
    labels = labels[order]
    scores = np.asarray(scores)[:, order]
    m = int((labels == 1).sum())
    n = len(labels) - m
    k = scores.shape[0]
    pos = scores[:, :m]
    neg = scores[:, m:]
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(scores[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01[0], ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10[0], ddof=1)]])
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def delong_r(scores_a, scores_b, labels):
    """Measured correlation between two models' AUC estimates (Leg 2, exact route)."""
    aucs, cov = fast_delong(np.vstack([scores_a, scores_b]), labels)
    r = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    return float(r), float(aucs[0]), float(aucs[1]), cov


# ---------- MDE and inverse ----------
def mde_paired(var_a, var_b, r, zsum=ZSUM):
    """Minimum detectable effect for a paired AUC difference at correlation r."""
    var_diff = var_a + var_b - 2 * r * np.sqrt(var_a * var_b)
    return zsum * np.sqrt(max(var_diff, 0.0))


def mde_from_auc(auc, n_pos, n_neg, r):
    """Equal-SE convenience: both models near the same AUC."""
    v = hanley_mcneil_var(auc, n_pos, n_neg)
    return mde_paired(v, v, r)


def required_n(n_test, mde_at_n, delta):
    """Inverse: test size to make delta detectable, SE ∝ n^{-1/2} at fixed balance."""
    return n_test * (mde_at_n / delta) ** 2 if delta > 0 else float('inf')


def crossing_r(auc, n_pos, n_neg, delta, zsum=ZSUM):
    """The correlation r at which a gap of size delta first becomes resolvable
    (MDE(r) == delta). Solve 2 var (1-r) = (delta/zsum)^2."""
    v = hanley_mcneil_var(auc, n_pos, n_neg)
    rhs = (delta / zsum) ** 2
    r = 1 - rhs / (2 * v)
    return float(r)   # resolvable when actual r >= this; if >1, never resolvable


if __name__ == '__main__':
    # smoke: HM variance sanity + a DeLong self-consistency check vs sklearn AUC
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    sa = rng.normal(y * 0.9, 1.0); sb = rng.normal(y * 1.1, 1.0)
    aucs, cov = fast_delong(np.vstack([sa, sb]), y)
    print("DeLong AUC A/B:", np.round(aucs, 4), "| sklearn:",
          round(roc_auc_score(y, sa), 4), round(roc_auc_score(y, sb), 4))
    r, aa, bb, _ = delong_r(sa, sb, y)
    print("measured r(AUC est):", round(r, 3))
    print("HM var(0.8,120,280):", round(hanley_mcneil_var(0.8, 120, 280), 6),
          "SE:", round(hanley_mcneil_var(0.8, 120, 280) ** 0.5, 4))
