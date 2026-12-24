"""Tox21 fingerprint and embedding score files: AUROC of each regenerated file in
predictions/Tox21/ (task 0, the labelled molecules of the test split). Unlabelled
molecules are excluded from training."""
import glob, os
import numpy as np
from sklearn.metrics import roc_auc_score
from cr_lib import Rows, HERE

R = Rows('cr_tox21.py')
vals = {}
for f in sorted(glob.glob(os.path.join(HERE, 'predictions', 'Tox21', '*.csv'))):
    a = np.loadtxt(f, delimiter=',', skiprows=1)
    k = os.path.basename(f)[:-4]; vals[k] = float(roc_auc_score(a[:, 1], a[:, 2]))
    R.add(f'tox21.auc.{k}', round(vals[k], 4), f'Tox21 {k} test AUROC ({len(a)} labelled molecules, {int(a[:, 1].sum())} positives)', f'artifact/predictions/Tox21/{k}.csv')
R.add('tox21.auc.min', round(min(vals.values()), 2), 'smallest of the four Tox21 fingerprint/embedding AUROCs', 'predictions/Tox21/*.csv')
R.add('tox21.auc.max', round(max(vals.values()), 2), 'largest of the four Tox21 fingerprint/embedding AUROCs', 'predictions/Tox21/*.csv')
assert 0.755 <= min(vals.values()) and max(vals.values()) < 0.785, vals
R.dump(aucs=vals)
