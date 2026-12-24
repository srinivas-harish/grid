"""Summary of the modern-model runs. OGB protocol: seed mean/std, molecule-bootstrap covariance of task-mean AUROC
(r, SE, paired top-two test, MDE, flat-prior PCS). CV protocol: per-fold paired differences combined across the 10
scaffold folds, MDE versus the OGB protocol for the same pair. Prints one JSON object."""
import os, glob, json, itertools, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import norm
R = os.environ.get("REBUT", "/scratch/ssh9964/rebut"); O = os.path.join(R, "out")
TASKS = ["bace", "bbbp", "clintox", "sider", "tox21", "hiv"]; ZS = 2.80; rng = np.random.default_rng(0)

def load(path):
    d = pd.read_csv(path); ycols = [c[2:] for c in d.columns if c.startswith("y_")]
    return d["idx"].to_numpy(), d[[f"y_{c}" for c in ycols]].to_numpy(float), d[[f"p_{c}" for c in ycols]].to_numpy(float)

from scipy.stats import rankdata
def _auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def mauc(Y, P, idx=None):
    if idx is not None: Y, P = Y[idx], P[idx]
    a = [_auc(Y[m, j], P[m, j]) for j in range(Y.shape[1]) for m in [~np.isnan(Y[:, j])]]
    a = [x for x in a if not np.isnan(x)]
    return np.mean(a) if a else np.nan

def valid_runs(model, task, proto):
    fs = sorted(glob.glob(f"{O}/{proto}/{model}/{task}/*.csv")); js = [f[:-4] + ".json" for f in fs]
    secs = [json.load(open(j)).get("secs", 1.0) if os.path.exists(j) else 1.0 for j in js]
    med = np.median(secs) if secs else 0
    return [f for f, s in zip(fs, secs) if s >= 0.25 * med]   # drops a run trained far shorter than its siblings

def boot_cov(preds, Y, B):
    n = len(Y); A = np.array([[mauc(Y, P, i) for P in preds] for i in (rng.integers(0, n, n) for _ in range(B))])
    A = A[~np.isnan(A).any(1)]; return np.cov(A.T)

out = {"ogb": {}, "cv": {}}
MODELS = ["qwen3", "chemberta2", "molformer", "unimol", "ecfp_lgbm"]
for t in TASKS:
    runs = {m: valid_runs(m, t, "ogb") for m in MODELS}; runs = {m: f for m, f in runs.items() if f}
    if len(runs) < 2: continue
    stats, seed0 = {}, {}
    for m, fs in runs.items():
        aucs = [mauc(*load(f)[1:]) for f in fs]; stats[m] = dict(n_seeds=len(fs), mean=float(np.mean(aucs)), sd=float(np.std(aucs, ddof=1)) if len(fs) > 1 else None)
        idx, Y, P = load(fs[0]); seed0[m] = (idx, Y, P)
    ms = list(seed0); ref = seed0[ms[0]][0]
    assert all((seed0[m][0] == ref).all() for m in ms), "test index mismatch"
    Y = seed0[ms[0]][1]; C = boot_cov([seed0[m][2] for m in ms], Y, 1000); se = np.sqrt(np.diag(C)); Rm = C / np.outer(se, se)
    pair_r = {f"{a}|{b}": float(Rm[i, j]) for (i, a), (j, b) in itertools.combinations(enumerate(ms), 2)}
    order = sorted(ms, key=lambda m: -stats[m]["mean"]); i1, i2 = ms.index(order[0]), ms.index(order[1])
    sd = float(np.sqrt(C[i1, i1] + C[i2, i2] - 2 * C[i1, i2])); gap = stats[order[0]]["mean"] - stats[order[1]]["mean"]
    mu = np.array([stats[m]["mean"] for m in ms]); draws = rng.multivariate_normal(mu, C, 200000)
    out["ogb"][t] = dict(stats=stats, r=pair_r, se=dict(zip(ms, se.round(4).tolist())), top=order[:2], gap=gap, se_diff=sd,
                         z=gap / sd, p=float(2 * norm.sf(abs(gap) / sd)), mde=ZS * sd, pcs_flat_prior=float((draws.argmax(1) == ms.index(order[0])).mean()))
for t in ["bace", "bbbp", "clintox", "sider", "tox21"]:
    folds = {}
    for m in MODELS:
        fs = {int(f.split("fold")[1][:-4]): f for f in glob.glob(f"{O}/cv/{m}/{t}/*.csv")}
        if len(fs) == 10: folds[m] = fs
    if len(folds) < 2: continue
    res = {}
    for a, b in itertools.combinations(folds, 2):
        d, v = [], []
        for k in range(10):
            _, Y, Pa = load(folds[a][k]); _, _, Pb = load(folds[b][k]); n = len(Y)
            bs = np.array([mauc(Y, Pa, i) - mauc(Y, Pb, i) for i in (rng.integers(0, n, n) for _ in range(300))])
            d.append(mauc(Y, Pa) - mauc(Y, Pb)); v.append(np.nanvar(bs))
        D, SE = float(np.mean(d)), float(np.sqrt(np.sum(v)) / 10)
        og = out["ogb"].get(t, {}); ogse = None
        if og and a in og["se"] and b in og["se"]:
            key = f"{a}|{b}" if f"{a}|{b}" in og["r"] else f"{b}|{a}"; r = og["r"][key]
            ogse = float(np.sqrt(og["se"][a] ** 2 + og["se"][b] ** 2 - 2 * r * og["se"][a] * og["se"][b]))
        res[f"{a}|{b}"] = dict(delta=D, se_diff=SE, mde=ZS * SE, z=D / SE, resolvable=abs(D) >= ZS * SE,
                               ogb_mde=None if ogse is None else ZS * ogse, mde_ratio=None if ogse is None else ogse / SE)
    out["cv"][t] = res
print(json.dumps(out, default=float))
