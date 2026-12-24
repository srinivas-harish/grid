"""Uni-Mol v1 (unimol_tools) fine-tuned on the OGB train split, fixed README epochs (kfold=1: no internal split), test probabilities.
Tox21 is skipped (missing labels)."""
import argparse, os, json, shutil, numpy as np, pandas as pd
from data import split_for, write_preds, ROOT
from train_hf import mean_auc
HP = {"bace": (1e-4, 64, 60), "bbbp": (4e-4, 128, 40), "clintox": (5e-5, 256, 100), "sider": (5e-4, 32, 80), "hiv": (5e-5, 256, 5)}
ap = argparse.ArgumentParser(); ap.add_argument("--task"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--protocol", default="ogb"); ap.add_argument("--fold", type=int, default=None); a = ap.parse_args()
from unimol_tools import MolTrain, MolPredict
tag = f"seed{a.seed}" + (f"_fold{a.fold}" if a.fold is not None else ""); out = os.path.join(ROOT, "out", a.protocol, "unimol", a.task, tag + ".csv")
if os.path.exists(out): raise SystemExit("exists")
smiles, Y, ycols, tr, va, te = split_for(a.task, a.protocol, a.fold)
lr, bs, ep = HP[a.task]; bs = min(bs, int(os.environ.get("UNIMOL_BS_CAP", 64))); ep = int(os.environ.get("EPOCHS_OVERRIDE", ep)); cols = [f"TARGET_{j}" for j in range(len(ycols))]
mk = lambda idx: pd.DataFrame({"SMILES": [smiles[i] for i in idx], **{c: Y[idx, j] for j, c in enumerate(cols)}})
sd = os.path.join(ROOT, "work", "unimol", a.protocol, a.task, tag); shutil.rmtree(sd, ignore_errors=True)
task = "classification" if len(cols) == 1 else "multilabel_classification"
clf = MolTrain(task=task, data_type="molecule", epochs=ep, learning_rate=lr, batch_size=bs, early_stopping=ep, metrics="auc",
               split="random", kfold=1, save_path=sd, remove_hs=False, target_cols=cols)
clf.fit(data=mk(tr))
from rdkit import Chem
ok = np.array([Chem.MolFromSmiles(smiles[i]) is not None for i in te]); P = np.full((len(te), len(cols)), 0.5)
print("unparseable test molecules given 0.5:", int((~ok).sum()), flush=True)
P[ok] = np.asarray(MolPredict(load_model=sd).predict(mk(te[ok])), dtype=float).reshape(int(ok.sum()), -1)
write_preds(out, te, Y[te], P, ycols)
json.dump(dict(model="unimol", task=a.task, protocol=a.protocol, fold=a.fold, seed=a.seed, test_auc=mean_auc(Y[te], P)), open(out.replace(".csv", ".json"), "w"))
print("DONE unimol", a.task, a.seed, mean_auc(Y[te], P))
