"""Leg 1 validation: (a) fast DeLong vs slow O(mn) reference to 1e-6, (b) analytic HM
SE vs bootstrap, (c) Monte-Carlo power: a DeLong test calibrated at the analytic MDE(r)
achieves nominal 0.80 power across the grid, (d) small-sample n_pos=10 stress.
Writes logs/unit_tests.md and artifact/mc_power.json.
"""
import json, os, time, numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from law import (hanley_mcneil_var, fast_delong, mde_from_auc, mde_paired, ZSUM)

OUT = os.path.join(os.path.dirname(__file__), '..')
rng = np.random.default_rng(20260726)


# ---- slow O(mn) DeLong reference (placement values) ----
def slow_delong(sa, sb, y):
    y = np.asarray(y); pos = y == 1; neg = y == 0
    xa, ya = sa[pos], sa[neg]; xb, yb = sb[pos], sb[neg]
    m = pos.sum(); n = neg.sum()
    def psi(u, v): return (u > v).astype(float) + 0.5 * (u == v)
    # placement values
    V10a = np.array([psi(xa[i], ya).mean() for i in range(m)])
    V01a = np.array([psi(xa, ya[j]).mean() for j in range(n)])
    V10b = np.array([psi(xb[i], yb).mean() for i in range(m)])
    V01b = np.array([psi(xb, yb[j]).mean() for j in range(n)])
    auc_a = V10a.mean(); auc_b = V10b.mean()
    def cov(u, v): return np.cov(u, v, ddof=1)[0, 1]
    s10 = np.array([[cov(V10a, V10a), cov(V10a, V10b)], [cov(V10b, V10a), cov(V10b, V10b)]])
    s01 = np.array([[cov(V01a, V01a), cov(V01a, V01b)], [cov(V01b, V01a), cov(V01b, V01b)]])
    C = s10 / m + s01 / n
    return np.array([auc_a, auc_b]), C


def simulate_pair(a1, a2, npos, nneg, rho):
    """binormal scores for two models with AUCs a1,a2 and shared-latent score corr rho."""
    d1 = np.sqrt(2) * norm.ppf(a1); d2 = np.sqrt(2) * norm.ppf(a2)
    N = npos + nneg
    u = rng.standard_normal(N)
    e1 = np.sqrt(rho) * u + np.sqrt(1 - rho) * rng.standard_normal(N)
    e2 = np.sqrt(rho) * u + np.sqrt(1 - rho) * rng.standard_normal(N)
    mean = np.zeros(N); mean[:npos] = 1.0
    s1 = d1 * mean + e1; s2 = d2 * mean + e2
    y = np.zeros(N, int); y[:npos] = 1
    return s1, s2, y


def delong_z(s1, s2, y):
    aucs, C = fast_delong(np.vstack([s1, s2]), y)
    vdiff = C[0, 0] + C[1, 1] - 2 * C[0, 1]
    if vdiff <= 0: return 0.0, aucs, 0.0
    r = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
    return (aucs[0] - aucs[1]) / np.sqrt(vdiff), aucs, r


def mc_power(npos, nneg, a0, rho, nsim=2000):
    """Set true delta = analytic MDE at the realized correlation; measure power + realized r."""
    # first estimate realized r at this rho with a pilot (delta small)
    rs = []
    for _ in range(200):
        s1, s2, y = simulate_pair(a0, a0, npos, nneg, rho)
        _, _, r = delong_z(s1, s2, y); rs.append(r)
    r_real = float(np.nanmean(rs))
    v = hanley_mcneil_var(a0, npos, nneg)
    delta = mde_paired(v, v, r_real)
    a1 = min(a0 + delta, 0.9999)
    rej = 0
    for _ in range(nsim):
        s1, s2, y = simulate_pair(a1, a0, npos, nneg, rho)
        z, _, _ = delong_z(s1, s2, y)
        if abs(z) > 1.95996: rej += 1
    return {'npos': npos, 'nneg': nneg, 'a0': a0, 'rho': rho, 'r_real': round(r_real, 3),
            'delta_mde': round(float(delta), 4), 'power': round(rej / nsim, 3), 'nsim': nsim}


def main():
    log = ["# Unit tests + validation (Leg 1) — %s" % time.strftime('%Y-%m-%d %H:%M')]

    # (a) fast vs slow DeLong on small samples
    log.append("\n## fast DeLong vs slow O(mn) reference (must match to 1e-6)")
    maxerr = 0
    for trial in range(5):
        y = (rng.random(60) < 0.4).astype(int)
        while y.sum() < 3 or (1 - y).sum() < 3: y = (rng.random(60) < 0.4).astype(int)
        sa = rng.normal(y * 0.8, 1); sb = rng.normal(y * 1.0 + 0.3 * sa, 1)
        af, Cf = fast_delong(np.vstack([sa, sb]), y)
        as_, Cs = slow_delong(sa, sb, y)
        e = max(np.abs(af - as_).max(), np.abs(Cf - Cs).max())
        maxerr = max(maxerr, e)
    log.append(f"- max |fast-slow| over AUC+cov, 5 trials: {maxerr:.2e}  -> {'PASS' if maxerr<1e-6 else 'FAIL'}")

    # (b) analytic HM SE vs bootstrap on synthetic
    log.append("\n## analytic HM SE vs non-parametric bootstrap SE")
    for a0, npos, nneg in [(0.80, 120, 280), (0.70, 40, 160), (0.90, 60, 140)]:
        s, _, y = simulate_pair(a0, a0, npos, nneg, 0.0)
        auc = roc_auc_score(y, s)
        se_hm = np.sqrt(hanley_mcneil_var(auc, npos, nneg))
        idx = np.arange(len(y)); bs = []
        for _ in range(2000):
            b = rng.choice(idx, len(idx), replace=True)
            if len(np.unique(y[b])) > 1: bs.append(roc_auc_score(y[b], s[b]))
        log.append(f"- a≈{auc:.3f} n=({npos},{nneg}): HM SE={se_hm:.4f}  boot SE={np.std(bs):.4f}")

    # (c) Monte-Carlo power across grid (focused on MoleculeNet configs + sweep)
    log.append("\n## Monte-Carlo power validation (target power 0.80; flag |power-0.80|>0.03)")
    cells = []
    grid = [(72, 80, 0.85), (152, 52, 0.72), (36, 108, 0.72), (110, 674, 0.79),
            (10, 138, 0.92), (144, 3969, 0.79)]   # (npos,nneg,a0) ~ real MoleculeNet rows
    for npos, nneg, a0 in grid:
        for rho in [0.0, 0.5, 0.7, 0.9, 0.95]:
            c = mc_power(npos, nneg, a0, rho, nsim=1500)
            cells.append(c)
            flag = '' if abs(c['power'] - 0.80) <= 0.03 else '  <-- OFF'
            log.append(f"- n=({npos},{nneg}) a0={a0} rho={rho}: r_real={c['r_real']} "
                       f"MDE={c['delta_mde']} power={c['power']}{flag}")
    off = [c for c in cells if abs(c['power'] - 0.80) > 0.03]
    log.append(f"\n**cells off nominal by >0.03: {len(off)}/{len(cells)}** "
               f"(small n_pos rows expected to under-cover — O6).")

    # (d) small-sample n_pos=10 stress
    log.append("\n## small-sample stress n_pos=10 (analytic vs bootstrap; O6 answer)")
    a0, npos, nneg = 0.92, 10, 138
    errs = []
    for _ in range(300):
        s, _, y = simulate_pair(a0, a0, npos, nneg, 0.0)
        auc = roc_auc_score(y, s)
        se_hm = np.sqrt(hanley_mcneil_var(auc, npos, nneg))
        idx = np.arange(len(y)); bs = []
        for _ in range(500):
            b = rng.choice(idx, len(idx), replace=True)
            if len(np.unique(y[b])) > 1: bs.append(roc_auc_score(y[b], s[b]))
        errs.append(se_hm - np.std(bs))
    me = np.mean(errs)
    log.append(f"- mean(HM SE - boot SE) at n_pos=10: {me:+.4f} "
               f"({'HM under-states SE -> MDE understated -> verdict CONSERVATIVE' if me<0 else 'HM over-states SE'})")

    open(os.path.join(OUT, 'logs', 'unit_tests.md'), 'w').write("\n".join(log))
    json.dump(cells, open(os.path.join(OUT, 'artifact', 'mc_power.json'), 'w'), indent=2)
    print("\n".join(log))


if __name__ == '__main__':
    main()
