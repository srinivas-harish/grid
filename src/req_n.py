"""Canonical required-n for the selection table, with build-failing floor/ceiling unit tests.
ONE source of truth: leaderboard.json top-five clusters. Both Table 3 (margin = Delta_12) and
Table 4 (PCS/required-n) derive from the same clusters, so a reader recomputing the two-model
floor from the page gets the paper's number.

Relations (paper's own): SE_diff(n,r) = sigma * sqrt(2(1-r)); MDE(r) = 2.80158 * SE_diff.
Two-model floor for PCS>=0.9: need Delta_12 / SE_diff(n) >= z_0.9 = 1.28155, and SE ~ n^-1/2, so
  n_floor = n0 * ( SE_diff(n0,r) * 1.28155 / Delta_12 )^2.
Five-entry ceiling: worst case all four rivals at Delta_12; n scales as t^2 where t solves the PCS
integral, so ceiling = n_floor * (t5/t2)^2 (computed numerically, ~2.16).
"""
import os, json, numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from selection import pcs_integral

HERE = os.path.dirname(__file__); ART = os.path.join(HERE, '..', 'artifact')
Z90 = 1.2815515594
ZSUM = 2.8015840697   # z_.025 + z_.20
# single-model bootstrap SE (== MDE(r=0)/(2.80158*sqrt2)); the test-set property used throughout
SE = {'BBBP': 0.0357, 'BACE': 0.0306, 'ClinTox': 0.0130, 'SIDER': 0.0184, 'Tox21': 0.0153, 'HIV': 0.0245}
NT = {'BBBP': 204, 'BACE': 152, 'ClinTox': 148, 'SIDER': 143, 'Tox21': 784, 'HIV': 4113}
ORDER = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']
R_HEAD = 0.9


def se_diff(sigma, r):
    return sigma * np.sqrt(2 * (1 - r))


def ceiling_factor(K=5, target=0.9):
    """(t_K / t_2)^2 where t solves int phi(e) Phi(t+e)^(K-1) de = target (rivals equidistant)."""
    def t_for(m):  # m = number of rivals = K-1
        f = lambda t: float(np.trapz(norm.pdf(np.linspace(-9, 9, 4001)) *
                     norm.cdf(t + np.linspace(-9, 9, 4001)) ** m, np.linspace(-9, 9, 4001))) - target
        return brentq(f, 0.0, 10.0)
    t2 = t_for(1); tK = t_for(K - 1)
    return (tK / t2) ** 2, t2, tK


def two_model_floor(sigma, n0, delta12, r=R_HEAD):
    if delta12 <= 0:
        return np.inf
    return n0 * (se_diff(sigma, r) * Z90 / delta12) ** 2


def pcs_required_n(top5, sigma, n0, r=R_HEAD, target=0.9):
    """actual PCS>=target required n over the five-entry cluster (sigma ~ n^-1/2). inf if a tie."""
    mus = np.sort(np.asarray(top5))[::-1]
    if mus[0] - mus[1] <= 0:
        return np.inf
    # PCS increases with n; solve on log-n grid then refine
    def pcs_at(n):
        return pcs_integral(mus, sigma * np.sqrt(n0 / n), r)
    if pcs_at(n0) >= target:
        return float(n0)  # already resolvable at current size
    lo, hi = n0, n0
    while pcs_at(hi) < target and hi < 1e9:
        hi *= 2
    if hi >= 1e9:
        return np.inf
    n = brentq(lambda n: pcs_at(n) - target, lo, hi, xtol=1)
    return float(n)


def compute():
    lb = json.load(open(os.path.join(ART, 'leaderboard.json')))
    fac, t2, t5 = ceiling_factor()
    rows = {}
    for task in ORDER:
        aucs = sorted([e['auc'] for e in lb[task]], reverse=True)
        top5 = aucs[:5]
        d12 = round(top5[0] - top5[1], 4)
        d15 = round(top5[0] - top5[4], 4)
        sigma = SE[task]; n0 = NT[task]
        floor = two_model_floor(sigma, n0, d12)
        ceil = floor * fac if np.isfinite(floor) else np.inf
        reqn = pcs_required_n(top5, sigma, n0)
        rows[task] = dict(top5=[round(x, 3) for x in top5], d12=d12, d15=d15,
                          floor=floor, ceil=ceil, reqn=reqn, n0=n0)
    return rows, fac, t2, t5


def run_unit_tests(rows, fac):
    """build-failing checks: floor <= reqn <= ceiling on every finite row; ties are inf both sides."""
    for task, r in rows.items():
        reqn, floor, ceil, n0 = r['reqn'], r['floor'], r['ceil'], r['n0']
        if not np.isfinite(floor):                       # exact tie (d12=0)
            assert not np.isfinite(reqn), f"{task}: tie floor but finite req_n {reqn}"
            continue
        if reqn <= n0 + 1:                               # already resolvable at current n
            assert floor <= n0 * fac + 1, f"{task}: already-resolved but floor {floor} > n0*fac"
            continue
        assert floor - 1 <= reqn <= ceil + 1, \
            f"{task}: req_n {reqn:.0f} outside [floor {floor:.0f}, ceil {ceil:.0f}]"
    return True


if __name__ == '__main__':
    rows, fac, t2, t5 = compute()
    print(f"ceiling factor (t5/t2)^2 = {fac:.4f}  (t2={t2:.4f}, t5={t5:.4f})")
    print(f"{'task':8s} {'d12':>6} {'d15':>6} {'floor':>10} {'ceiling':>10} {'req_n(PCS.9)':>12} {'n0':>6}")
    for t in ORDER:
        r = rows[t]
        f = f"{r['floor']:.0f}" if np.isfinite(r['floor']) else 'inf'
        c = f"{r['ceil']:.0f}" if np.isfinite(r['ceil']) else 'inf'
        q = f"{r['reqn']:.0f}" if np.isfinite(r['reqn']) else 'inf'
        print(f"{t:8s} {r['d12']:>6.3f} {r['d15']:>6.3f} {f:>10} {c:>10} {q:>12} {r['n0']:>6}")
    run_unit_tests(rows, fac)
    print("\nUNIT TESTS PASS: floor <= req_n <= ceiling on every row")
