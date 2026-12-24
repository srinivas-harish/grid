"""240-pair reversal-rate calibration (Figure 5, MoleculeNet series): observed half-split reversal rate against the
nested-half prediction Phi(-|Delta|/SE_diff), from regen_20261209/calibration.json (src/calibrate.py output)."""
import numpy as np
from scipy.stats import norm
from cr_lib import Rows, load

R = Rows('cr_calibration.py')
rows = load('regen_20261209/calibration.json'); summ = load('regen_20261209/calibration_summary.json')
assert len(rows) == 240 == summ['n_pairs']
d = np.array([r['delta'] for r in rows]); se = np.array([r['se_diff'] for r in rows])
obs = np.array([r['obs_flip_halfsplit'] for r in rows])
nested = norm.cdf(-np.abs(d) / se)
slope = float(np.polyfit(nested, obs, 1)[0]); rmse = float(np.sqrt(np.mean((nested - obs) ** 2)))
src = 'artifact/regen_20261209/calibration.json (delta, se_diff, obs_flip_halfsplit)'
R.add('calib.nested.slope', round(slope, 2), 'calibration slope, observed on nested-half predicted reversal rate, 240 pairs', src)
R.add('calib.nested.rmse', round(rmse, 3), 'RMSE of nested-half prediction against observed reversal rate', src)
R.add('calib.n_pairs', len(rows), 'MoleculeNet model pairs in the calibration', src)
R.dump(nested=dict(slope=slope, rmse=rmse, n=len(rows)))
