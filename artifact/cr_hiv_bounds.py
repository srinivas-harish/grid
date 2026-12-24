"""HIV: the two leaders report an identical 0.808 (tie at three-decimal precision), so the true gap is below 0.001.
Bounds at the upper end of that interval, Delta = 0.001 (Table 1 SE 0.0245, n_test 4,113):
 1. MDE-based required test size n_req = n (MDE(r)/Delta)^2 at r = 0.9 and 0.78 (src/law.py required_n).
 2. PCS >= 0.9 required size for the five-entry HIV board with Delta_12 = 0.001: two-model floor
    n0 (SE sqrt(2(1-r)) z_.90 / Delta_12)^2 and the full K=5 value by root-finding on the PCS integral,
    a faithful copy of src/req_n.py (two_model_floor, pcs_required_n, ceiling_factor) and src/selection.py
    (pcs_integral); the copy is checked by reproducing the published BACE 47,625 and SIDER 15,903.
    Two placements of the 0.001 gap: leader raised to 0.809 (rest of the board as published), or runner-up
    lowered to 0.807.
 3. Paired two-sided p at Delta = 0.001 for r = 0.78, 0.9, 0.95: any gap below 0.001 has a larger p, so
    these are lower bounds on HIV's p."""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from scipy.optimize import brentq
from cr_lib import Rows, load, se_table1, ZSUM

R = Rows('cr_hiv_bounds.py')
SE = se_table1(); LB = load('leaderboard.json'); SEL = load('selection_results.json')
Z90 = 1.2815515594; R_HEAD = 0.9
NT = {'BBBP': 204, 'BACE': 152, 'ClinTox': 148, 'SIDER': 143, 'Tox21': 784, 'HIV': 4113}


def pcs_integral(mus, se, r):                        # src/selection.py
    mus = np.sort(np.asarray(mus))[::-1]
    d = (mus[0] - mus[1:]) / (se * np.sqrt(1 - r))
    return float(quad(lambda e: norm.pdf(e) * np.prod(norm.cdf(d + e)), -8, 8, limit=200)[0])


def two_model_floor(sigma, n0, d12, r=R_HEAD):       # src/req_n.py
    return n0 * (sigma * np.sqrt(2 * (1 - r)) * Z90 / d12) ** 2


def ceiling_factor(K=5, target=0.9):                 # src/req_n.py
    g = np.linspace(-9, 9, 4001)
    t_for = lambda m: brentq(lambda t: float(np.trapz(norm.pdf(g) * norm.cdf(t + g) ** m, g)) - target, 0.0, 10.0)
    return (t_for(K - 1) / t_for(1)) ** 2


def pcs_required_n(top5, sigma, n0, r=R_HEAD, target=0.9):   # src/req_n.py
    mus = np.sort(np.asarray(top5))[::-1]
    if mus[0] - mus[1] <= 0:
        return np.inf
    pcs_at = lambda n: pcs_integral(mus, sigma * np.sqrt(n0 / n), r)
    if pcs_at(n0) >= target:
        return float(n0)
    lo, hi = n0, n0
    while pcs_at(hi) < target and hi < 1e9:
        hi *= 2
    return float(brentq(lambda n: pcs_at(n) - target, lo, hi, xtol=1))


def top5(t):
    return sorted([e['auc'] for e in LB[t]], reverse=True)[:5]


# check the copy against the published Table 2 required sizes
for t in ('BACE', 'SIDER', 'BBBP', 'Tox21'):
    got = int(round(pcs_required_n(top5(t), SE[t], NT[t])))
    assert abs(got - SEL[t]['req_n_PCS90']) <= 2, (t, got, SEL[t]['req_n_PCS90'])
fac = ceiling_factor()
se, n0, D = SE['HIV'], NT['HIV'], 0.001
src = 'artifact/report_final.json (HIV SE 0.0245); leaderboard.json:HIV top five; n_test 4113'
out = {'top5_published': top5('HIV'), 'se': se, 'n0': n0}
for r, tag in ((0.9, 'r090'), (0.78, 'r078')):
    m = ZSUM * se * np.sqrt(2 * (1 - r)); n = n0 * (m / D) ** 2
    out[f'mde_{tag}'] = m; out[f'nreq_mde_{tag}'] = n
    R.add(f'hiv.d0001.nreq_mde.{tag}', int(round(n, -3)), f'HIV: test size at which a 0.001 gap reaches the paired MDE at r={r} (MDE {m:.4f}; n (MDE/0.001)^2 = {n:,.0f})', src)
fl = two_model_floor(se, n0, D)
R.add('hiv.d0001.pcs90.floor', int(round(fl, -3)), f'HIV: two-model floor of the PCS>=0.9 required size at Delta_12=0.001, r=0.9 ({fl:,.0f})', src + '; src/req_n.py two_model_floor')
R.add('hiv.d0001.pcs90.ceiling', int(round(fl * fac, -3)), f'HIV: five-entry ceiling = floor x {fac:.3f} ({fl * fac:,.0f})', src + '; src/req_n.py ceiling_factor')
b = top5('HIV')
for name, board in (('leader_up', [b[0] + D] + b[1:]), ('second_down', [b[0], b[1] - D] + b[2:])):
    n = pcs_required_n(board, se, n0)
    out[f'board_{name}'] = [round(x, 3) for x in board]; out[f'pcs90_K5_{name}'] = n
    R.add(f'hiv.d0001.pcs90.K5.{name}', int(round(n, -3)), f'HIV: PCS>=0.9 required size over the full five-entry board {[round(x, 3) for x in board]} at r=0.9 ({n:,.0f})', src + '; src/req_n.py pcs_required_n')
for r, tag in ((0.78, 'r078'), (0.9, 'r090'), (0.95, 'r095')):
    z = D / (se * np.sqrt(2 * (1 - r))); p = float(2 * norm.sf(z))
    out[f'p_{tag}'] = p
    R.add(f'hiv.d0001.p.{tag}', round(p, 3), f'HIV: paired two-sided p if the gap were 0.001 at r={r} (z {z:.3f}); lower bound on p for any gap below 0.001', src)
R.dump(detail=out, ceiling_factor=fac)
