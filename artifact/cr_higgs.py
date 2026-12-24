"""HIGGS order-reversal calibration. Predicted reversal Phi(-|D|/SE_diff(n)) against the observed
reversal rate over resamples of n test events. Informative rows: pred > 0.01 or obs > 0.01 (filter of
followup/code/higgs_1e7.py). Slope = OLS slope of obs on pred (np.polyfit); RMSE over the same rows.
Inputs: followup/higgs_1e7.json (train on first 1e6 events, test pool of 1e7, n = 152 ... 1e7) and
higgs_subsample.json (the 500,000-event run, n = 152 ... 5e5)."""
import numpy as np
from cr_lib import Rows, load

R = Rows('cr_higgs.py')
H = load('followup/higgs_1e7.json')
rows = H['rows']
m = [r for r in rows if r['pred'] > 0.01 or r['obs'] > 0.01]
p = np.array([r['pred'] for r in m]); o = np.array([r['obs'] for r in m])
slope = float(np.polyfit(p, o, 1)[0]); rmse = float(np.sqrt(((p - o) ** 2).mean()))
ns = sorted({r['n'] for r in rows}); pairs = sorted({(r['a'], r['b']) for r in rows})
src = 'artifact/followup/higgs_1e7.json:rows'
R.add('higgs.1e7.slope', round(slope, 2), f'calibration slope, predicted vs observed reversal rate, test sizes {ns[0]} to {ns[-1]} ({slope:.4f})', src)
R.add('higgs.1e7.rmse', round(rmse, 3), f'RMSE predicted vs observed reversal rate ({rmse:.4f})', src)
R.add('higgs.1e7.n_points', len(m), f'informative (model pair, test size) points behind slope and RMSE; printed as "262 pairs". {len(pairs)} distinct model pairs x {len(ns)} test sizes = {len(rows)} points before the >0.01 filter', src)
R.add('higgs.1e7.n_model_pairs', len(pairs), f'distinct model pairs ({len(H["names"])} models: 5 families x 3 seeds)', src)
R.add('higgs.1e7.n_min', ns[0], 'smallest HIGGS test size', src + '.n')
R.add('higgs.1e7.n_max', ns[-1], 'largest HIGGS test size (n_pool)', 'artifact/followup/higgs_1e7.json:n_pool')
R.add('higgs.1e7.train_events', 1000000, 'training events (first 1e6 of HIGGS)', 'artifact/followup/code/higgs_1e7.py')
S = load('higgs_subsample.json')
ms = [r for r in S if r['pred_reversal'] > 0.01 or r['obs_reversal'] > 0.01]
ps = np.array([r['pred_reversal'] for r in ms]); os_ = np.array([r['obs_reversal'] for r in ms])
nss = sorted({r['n'] for r in S})
R.add('higgs.sub.n_max', nss[-1], 'largest test size in the 500,000-event HIGGS run', 'artifact/higgs_subsample.json:n')
R.add('higgs.sub.slope', round(float(np.polyfit(ps, os_, 1)[0]), 2), f'500,000-event HIGGS run slope with the same filter ({len(ms)} points, n {nss[0]}-{nss[-1]})', 'artifact/higgs_subsample.json')
R.add('higgs.sub.rmse', round(float(np.sqrt(((ps - os_) ** 2).mean())), 3), '500,000-event HIGGS run RMSE with the same filter', 'artifact/higgs_subsample.json')
R.add('higgs.range.decades', round(float(np.log10(ns[-1] / ns[0])), 2), f'decades spanned by test sizes {ns[0]} to {ns[-1]} (log10 ratio)', src)
R.add('higgs.sub.range.decades', round(float(np.log10(nss[-1] / nss[0])), 2), f'decades spanned by the 500,000-event run, {nss[0]} to {nss[-1]}', 'artifact/higgs_subsample.json')
by_n = {n: sum(1 for r in m if r['n'] == n) for n in ns}
R.dump(points_by_n=by_n, test_sizes=ns, sub_test_sizes=nss)
