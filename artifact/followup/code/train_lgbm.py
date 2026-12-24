"""ECFP4 (2048 bits) + LightGBM per task: the cheap fingerprint baseline, same protocol and outputs."""
import argparse, os, json, numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import lightgbm as lgb
from data import split_for, write_preds, ROOT
from train_hf import mean_auc
ap = argparse.ArgumentParser(); ap.add_argument("--task"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--protocol", default="ogb"); ap.add_argument("--fold", type=int, default=None); a = ap.parse_args()
tag = f"seed{a.seed}" + (f"_fold{a.fold}" if a.fold is not None else "")
out = os.path.join(ROOT, "out", a.protocol, "ecfp_lgbm", a.task, tag + ".csv")
smiles, Y, ycols, tr, va, te = split_for(a.task, a.protocol, a.fold)
def fp(s):
    m = Chem.MolFromSmiles(s); v = np.zeros(2048, np.uint8)
    if m is not None:
        for b in AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048).GetOnBits(): v[b] = 1
    return v
X = np.stack([fp(s) for s in smiles]); P = np.zeros((len(te), len(ycols)))
for j in range(len(ycols)):
    m = ~np.isnan(Y[tr, j])
    if len(np.unique(Y[tr][m, j])) < 2: P[:, j] = 0.5; continue
    c = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, random_state=a.seed, verbose=-1, n_jobs=8)
    c.fit(X[tr][m], Y[tr][m, j].astype(int)); P[:, j] = c.predict_proba(X[te])[:, 1]   # column 1 = P(positive)
write_preds(out, te, Y[te], P, ycols)
json.dump(dict(model="ecfp_lgbm", task=a.task, protocol=a.protocol, fold=a.fold, seed=a.seed, test_auc=mean_auc(Y[te], P)), open(out.replace(".csv", ".json"), "w"))
print("DONE", a.task, a.protocol, a.fold, mean_auc(Y[te], P))
