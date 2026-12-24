"""Remaining numbers: seed-SD confidence interval, Supplement C.1 bootstrap-vs-DeLong SE, observed-covariance board,
cross-representation median r, and the required test size for a 0.005 gap."""
from collections import defaultdict
import numpy as np
from scipy.stats import chi2
from cr_lib import TASKS, Rows, load, se_table1, margin, mde

R = Rows('cr_misc.py')
# 1. chi-square CI on the pooled seed SD: 4 architectures x 5 seeds -> df = 4 x (5-1) = 16
g = defaultdict(list)
for x in load('gnn_matrix.json'):
    g[(x['dataset'], x['arch'])].append(x['auc'])
archs = sorted({k[1] for k in g}); nseed = {len(v) for v in g.values()}
df = len(archs) * (min(nseed) - 1)
lo, hi = np.sqrt(df / chi2.ppf(0.975, df)), np.sqrt(df / chi2.ppf(0.025, df))
R.add('seedci.df', df, f'degrees of freedom of the pooled seed SD ({len(archs)} architectures x {min(nseed)} seeds)', 'artifact/gnn_matrix.json')
R.add('seedci.lo', round(lo, 3), '95% CI lower factor on the pooled seed SD, sqrt(df/chi2_.975)', 'arithmetic (chi-square)')
R.add('seedci.hi', round(hi, 3), '95% CI upper factor on the pooled seed SD, sqrt(df/chi2_.025)', 'arithmetic (chi-square)')
sig = {t: float(np.mean([np.std(v, ddof=1) for k, v in g.items() if k[0] == t])) for t in TASKS}
ok = {t: lo * sig[t] > margin(t) for t in TASKS}
R.add('seedci.lower_exceeds_margin', int(sum(bool(v) for v in ok.values())), f'tasks where lower CI end of seed SD exceeds the top-two margin (ClinTox {lo * sig["ClinTox"]:.4f} vs 0.013)', 'artifact/gnn_matrix.json; leaderboard.json')
# 2. C.1: bootstrap SE vs single-task DeLong SE
MT = {x['dataset']: x for x in load('molnet_table.json')}
for t in ('BACE', 'BBBP', 'HIV'):
    b, d = MT[t]['se_boot'], MT[t]['se_delong_task0']
    R.add(f'c1.{t.lower()}.se_boot', round(b, 3), f'{t} bootstrap SE of the composition (molnet_table.json se_boot)', f'artifact/molnet_table.json:{t}.se_boot')
    R.add(f'c1.{t.lower()}.se_delong', round(d, 3), f'{t} DeLong SE of the best single-task model', f'artifact/molnet_table.json:{t}.se_delong_task0')
    R.add(f'c1.{t.lower()}.reldiff_pct', round(100 * abs(b - d) / d, 1), f'{t} |bootstrap - DeLong| / DeLong, percent (paper: within 10%)', f'artifact/molnet_table.json:{t}')
# 3. observed-covariance board (8 models with per-molecule scores; Tox21 rows use the regenerated files)
OB = load('selection_observed.json')
R.add('obs.tox21.top5_spread', OB['Tox21']['top5_spread'], 'observed-covariance board: Tox21 top-five spread', 'artifact/selection_observed.json:Tox21.top5_spread')
R.add('obs.tox21.pcs_vs_boot', round(abs(OB['Tox21']['PCS_observed_fullcov'] - OB['Tox21']['bootstrap_rank1_freq']), 3), 'Tox21: |full-covariance PCS - bootstrap rank-one frequency|', 'artifact/selection_observed.json:Tox21')
gaps = {t: abs(v['PCS_observed_fullcov'] - v['bootstrap_rank1_freq']) for t, v in OB.items()}
tm = max(gaps, key=gaps.get)
R.add('obs.max_gap', round(gaps[tm], 3), f'largest |full-covariance PCS - bootstrap rank-one frequency| over six tasks ({tm})', 'artifact/selection_observed.json')
mr = load('measured_r.json'); rmed = float(np.median([x['r_delong'] for x in mr]))
R.add('obs.r_cross.median', round(rmed, 3), f'median DeLong r over {len(mr)} cross-representation pairs', 'artifact/measured_r.json:[].r_delong')
R.add('obs.r_cross.median_prefix', round(load('deep_r.json')['cross_r_median'], 3), 'cross-representation median r from deep_r.json', 'artifact/deep_r.json:cross_r_median')
# 4. required test size for a 0.005 gap at r = 0.9, n_req = n (MDE/0.005)^2
SE = se_table1(); NT = {'BACE': 152, 'Tox21': 784, 'HIV': 4113, 'BBBP': 204, 'SIDER': 143, 'ClinTox': 148}
for t in TASKS:
    m9 = float(mde(SE[t], SE[t], 0.9))
    R.add(f'reqn.d0005.r09.{t.lower()}', int(round(NT[t] * (m9 / 0.005) ** 2, -2)), f'{t}: test size at which a 0.005 gap is resolvable at r=0.9 (n (MDE/0.005)^2; paper: "about 1e4")', 'report_final.json SE; molnet_table.json n_test')
R.dump(seed_sigma=sig)
