"""Addition 4.1: the leaderboard as a SELECTION problem (max over K), not a pairwise test.
- exchangeability test: p = P(sigma*sqrt(1-r)*Range_K >= observed spread of top-K) under the
  null that the top-K have identical true AUC (one-factor decomposition, common factor cancels).
- PCS (probability of correct selection) for the equicorrelated-normal case, 1-D integral + MC.
- derived: P(reported top-3 = true top-3), E[Kendall tau], E[rank of true best].
- leaderboard-level inverse: n for PCS>=0.9 over K entries spanning width w.
Machinery conceded (Bechhofer-Gupta indifference-zone selection; Maier-Hein ranking stability);
the claim is the quantity for these leaderboards and the finding, not the selection formula.
"""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad

EXPECTED_RANGE = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534, 7: 2.704, 8: 2.847, 9: 2.970, 10: 3.078}
RNG = np.random.default_rng(20260727)


def exchangeability_p(aucs, se, r, nsim=200000):
    """p-value that the observed spread of the top-K AUCs is >= the null (equal true AUC).
    Null: X_i = mu + se*sqrt(1-r)*eps_i ; spread ~ se*sqrt(1-r)*Range_K(std normal)."""
    a = np.sort(np.asarray(aucs))[::-1]
    K = len(a)
    obs = a[0] - a[-1]
    scale = se * np.sqrt(1 - r)
    z = RNG.standard_normal((nsim, K))
    null_spread = scale * (z.max(1) - z.min(1))
    p = float(np.mean(null_spread >= obs))
    exp_spread = scale * EXPECTED_RANGE.get(K, np.nan)
    return {'K': K, 'obs_spread': round(float(obs), 4), 'expected_null_spread': round(float(exp_spread), 4),
            'p_exchangeable': round(p, 4), 'narrower_than_null': bool(obs < exp_spread)}


def pcs_integral(mus, se, r):
    """PCS = int phi(e) prod_{j>=2} Phi((mu_1-mu_j)/(se*sqrt(1-r)) + e) de  (equicorrelated)."""
    mus = np.sort(np.asarray(mus))[::-1]
    d = (mus[0] - mus[1:]) / (se * np.sqrt(1 - r))
    def integrand(e):
        return norm.pdf(e) * np.prod(norm.cdf(d + e))
    val, _ = quad(integrand, -8, 8, limit=200)
    return float(val)


def pcs_mc(mus, se, r, nsim=200000):
    """MC PCS from equicorrelated multivariate normal (common-factor construction)."""
    mus = np.asarray(mus); K = len(mus)
    Zc = RNG.standard_normal((nsim, 1)); eps = RNG.standard_normal((nsim, K))
    X = mus[None, :] + se * (np.sqrt(r) * Zc + np.sqrt(1 - r) * eps)
    best_true = int(np.argmax(mus))
    return float(np.mean(np.argmax(X, 1) == best_true))


def ranking_stats(mus, se, r, nsim=200000):
    """P(reported top-3 == true top-3), E[Kendall tau], E[rank of true best]."""
    mus = np.asarray(mus); K = len(mus)
    Zc = RNG.standard_normal((nsim, 1)); eps = RNG.standard_normal((nsim, K))
    X = mus[None, :] + se * (np.sqrt(r) * Zc + np.sqrt(1 - r) * eps)
    true_order = np.argsort(-mus)
    true_top3 = set(true_order[:min(3, K)].tolist())
    rep_order = np.argsort(-X, 1)
    top3_match = np.mean([set(rep_order[i, :min(3, K)].tolist()) == true_top3 for i in range(nsim)])
    # Kendall tau vs true order (concordant pairs) — sample subset for speed
    idx = RNG.choice(nsim, min(nsim, 20000), replace=False)
    from scipy.stats import kendalltau
    taus = [kendalltau(mus, X[i])[0] for i in idx]
    true_best = int(np.argmax(mus))
    rank_true_best = np.mean([1 + int((X[i] > X[i, true_best]).sum()) for i in idx])
    return {'p_top3_correct': round(float(top3_match), 3), 'E_kendall_tau': round(float(np.nanmean(taus)), 3),
            'E_rank_true_best': round(float(rank_true_best), 2)}


def leaderboard_required_n(K, width, se_at_n, n, target=0.9):
    """n such that PCS>=target for K equal-spaced entries spanning `width`, at correlation baked
    into se_at_n's evaluation (caller passes se as a function of n). Here se ~ se_at_n*sqrt(n0/n)."""
    mus = np.linspace(0, width, K)[::-1]
    lo, hi = n, n
    # grow until PCS>=target
    for mult in [1, 2, 5, 10, 30, 100, 300, 1000, 3000, 10000, 1e5, 1e6]:
        se_m = se_at_n * np.sqrt(1.0 / mult)
        if pcs_integral(mus, se_m, r=0.9) >= target:
            return int(n * mult)
    return None


if __name__ == '__main__':
    # self-test on a synthetic tight leaderboard
    mus = [0.808, 0.806, 0.806, 0.799, 0.796]
    se = 0.025
    print("exchangeability r=0.9:", exchangeability_p(mus, se, 0.9))
    print("PCS integral r=0.9:", round(pcs_integral(mus, se, 0.9), 3),
          "| MC:", round(pcs_mc(mus, se, 0.9), 3))
    print("ranking:", ranking_stats(mus, se, 0.9))
