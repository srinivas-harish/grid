"""Table 1 cells and the paired significance test beside the MDE.

Two-sided paired z-test of each top-two gap with the Table 1 standard errors:
both entries take the task's Table 1 SE, so SE_diff(r) = SE * sqrt(2 (1 - r)),
z = gap / SE_diff, p = 2 * (1 - Phi(|z|)). The MDE uses the same SE_diff: MDE(r) = (z_.975 + z_.80) * SE_diff(r).
Inputs: report_final.json (bootstrap CIs -> SE), leaderboard.json (top two), deep_r.json (measured r),
ladder.json (reseeded-architecture r), gnn_matrix.json (seed sigma).
"""
import json
from collections import defaultdict
import numpy as np
from scipy.stats import norm
from cr_lib import TASKS, ZSUM, Rows, load, se_table1, top_two, margin, mde, se_bootstrap_unrounded

R = Rows('cr_table1_pvalues.py')
SE = se_table1()
NT = {'BACE': 152, 'Tox21': 784, 'HIV': 4113, 'BBBP': 204, 'SIDER': 143, 'ClinTox': 148}
r_meas = round(load('deep_r.json')['deep_r_median'], 3)
lad = {x['rung']: x['r'] for x in load('ladder.json')['rungs']}
r_reseed = lad['Same arch., different seed']
g = defaultdict(list)
for x in load('gnn_matrix.json'):
    g[(x['dataset'], x['arch'])].append(x['auc'])


def seed_sigma(t):
    ss = [np.std(v, ddof=1) for k, v in g.items() if k[0] == t and len(v) >= 3]
    return float(np.mean(ss))


def p_at(t, r):
    sd = SE[t] * np.sqrt(2 * (1 - r))
    z = margin(t) / sd
    return float(z), float(2 * norm.sf(abs(z)))


def r_cross_p(t, alpha):
    """Smallest r at which the two-sided paired test of the top-two gap reaches p < alpha."""
    m = margin(t)
    if m <= 0:
        return float('inf')
    zc = norm.ppf(1 - alpha / 2)
    return float(1 - (m / (zc * SE[t])) ** 2 / 2)


R.add('T1.r_meas', r_meas, 'measured between-architecture r (median of 36 deep-architecture pairs), Table 1 MDE_{r=.78} column', 'artifact/deep_r.json:deep_r_median')
R.add('T1.r_reseed', round(r_reseed, 2), 'r between reseeded copies of one architecture (ladder: Same arch., different seed; 0.877)', 'artifact/ladder.json:rungs[Same arch., different seed].r')
src_se = 'artifact/report_final.json:<task>.ci_lo,ci_hi -> (hi-lo)/3.92 (== src/incumbents.py SE)'
src_lb = 'artifact/leaderboard.json:<task> top two'
tab = {}
for t in TASKS:
    m = margin(t); se = SE[t]
    row = {'n_test': NT[t], 'margin': m, 'se': se,
           'mde_r0': round(float(mde(se, se, 0.0)), 3), 'mde_r09': round(float(mde(se, se, 0.9)), 3),
           'mde_r078': round(float(mde(se, se, r_meas)), 3),
           'shortfall_r09': None if m <= 0 else round(float(mde(se, se, 0.9) / m), 1),
           'mde_crossing_r': None if m <= 0 else round(min(1.0, 1 - (m / ZSUM) ** 2 / (2 * se * se)), 3),
           'seed_sigma': round(seed_sigma(t), 3)}
    for r in (0.0, 0.5, r_meas, 0.87, r_reseed, 0.9, 0.93, 0.95):
        z, p = p_at(t, r)
        row[f'z_r{r}'] = round(z, 3); row[f'p_r{r}'] = round(p, 4)
    row['r_cross_p05'] = r_cross_p(t, 0.05)
    row['r_cross_p05_bonf6'] = r_cross_p(t, 0.05 / 6)
    row['min_p_over_r_le_0.95'] = round(p_at(t, 0.95)[1], 4)   # p falls monotonically as r rises
    tab[t] = row
    k = t.lower()
    R.add(f'T1.se.{k}', se, f'{t} Table 1 SE of the task-averaged AUROC (molecule bootstrap, 2000 resamples)', src_se)
    R.add(f'T1.margin.{k}', m, f'{t} top-two gap Delta_12 ({top_two()[t][0][0]} {top_two()[t][0][1]} vs {top_two()[t][1][0]} {top_two()[t][1][1]})', src_lb)
    R.add(f'T1.mde_r0.{k}', row['mde_r0'], f'{t} paired MDE at r=0', src_se)
    R.add(f'T1.mde_r09.{k}', row['mde_r09'], f'{t} paired MDE at r=0.9', src_se)
    R.add(f'T1.mde_r078.{k}', row['mde_r078'], f'{t} paired MDE at measured r=0.78', src_se + '; deep_r.json')
    if row['shortfall_r09'] is not None:
        R.add(f'T1.short_r09.{k}', row['shortfall_r09'], f'{t} shortfall MDE/margin at r=0.9', src_se + '; ' + src_lb)
        R.add(f'T1.mde_cross_r.{k}', round(row['mde_crossing_r'], 2), f'{t} r at which MDE equals the margin (Table 1 crossing column)', src_se + '; ' + src_lb)
    R.add(f'T1.seed_sigma.{k}', row['seed_sigma'], f'{t} deep-model seed SD (mean over 4 architectures of SD over 5 seeds)', 'artifact/gnn_matrix.json')
    for r, tag in ((r_meas, 'r078'), (0.9, 'r090'), (0.95, 'r095')):
        R.add(f'T1.p.{k}.{tag}', round(row[f'p_r{r}'], 3), f'{t} two-sided paired p of top-two gap at r={r}', src_se + '; ' + src_lb)
        R.add(f'T1.z.{k}.{tag}', round(row[f'z_r{r}'], 3), f'{t} paired z of top-two gap at r={r}', src_se + '; ' + src_lb)

ct = tab['ClinTox']
R.add('T1.clintox.r_cross_p05', round(ct['r_cross_p05'], 3), 'ClinTox: r above which paired p < 0.05 (paper: r >= 0.87)', src_se + '; ' + src_lb)
R.add('T1.clintox.r_cross_p05_bonf6', round(ct['r_cross_p05_bonf6'], 3), 'ClinTox: r above which p < 0.05/6 (Bonferroni over six tasks)', src_se + '; ' + src_lb)
R.add('T1.clintox.mde_cross_r', round(ct['mde_crossing_r'], 3), 'ClinTox: r at which MDE = 0.013 gap (paper: caption r = 0.94)', src_se + '; ' + src_lb)
R.add('T1.clintox.p.r087', round(ct['p_r0.87'], 4), 'ClinTox p at r=0.87', src_se)
R.add('T1.clintox.p.r093', round(ct['p_r0.93'], 4), 'ClinTox p at r=0.93 (Bonferroni threshold 0.05/6=0.00833)', src_se)
five = [t for t in TASKS if t != 'ClinTox']
minp = min(tab[t]['min_p_over_r_le_0.95'] for t in five)
argmin = min(five, key=lambda t: tab[t]['min_p_over_r_le_0.95'])
assert minp > 0.5, minp
R.add('T1.five_tasks.min_p_r_le_095', round(minp, 3), f'smallest p over the five non-ClinTox tasks at any r <= 0.95 (attained by {argmin} at r=0.95); all > 0.5', src_se + '; ' + src_lb)
for t in five:
    R.add(f'T1.r_cross_p05.{t.lower()}', 'never (tie)' if not np.isfinite(tab[t]['r_cross_p05']) else round(tab[t]['r_cross_p05'], 4), f'{t}: r above which paired p < 0.05 (HIV: never, tied)', src_se + '; ' + src_lb)

# consistency against the unrounded bootstrap SE (the SE molnet_table.py writes as se_boot)
seu = se_bootstrap_unrounded()
R.dump(table=tab, se_unrounded=seu, r_meas=r_meas, r_reseed=r_reseed,
       check={'five_tasks_p_gt_0.5_all_r_le_0.95': bool(minp > 0.5),
              'clintox_p_r078': ct[f'p_r{r_meas}'], 'clintox_p_r090': ct['p_r0.9']})
