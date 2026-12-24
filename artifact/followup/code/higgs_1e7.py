"""HIGGS order-reversal calibration out to n=1e7: 5 model families x 3 seeds trained on the first 1M events,
scored on the remaining 10M; predicted reversal Phi(-|D|/SE_diff(n)) (DeLong SE on an independent 1e5 subsample,
scaled by sqrt(1e5/n)) vs observed reversal rate over resamples of size n drawn with replacement from the 10M pool."""
import os, json, time, urllib.request, numpy as np, pandas as pd, torch
from scipy.stats import norm
import lightgbm as lgb, xgboost as xgb
from law import fast_delong
R = os.environ.get("REBUT", "/scratch/ssh9964/rebut"); D = os.path.join(R, "data", "higgs"); os.makedirs(D, exist_ok=True)
OUT = os.path.join(R, "out", "higgs_1e7.json"); npz = os.path.join(D, "higgs.npz")
if not os.path.exists(npz):
    gz = os.path.join(D, "HIGGS.csv.gz")
    if not os.path.exists(gz):
        for u in ["https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz",
                  "https://archive.ics.uci.edu/static/public/280/higgs.zip"]:
            try: urllib.request.urlretrieve(u, gz + ".part"); os.replace(gz + ".part", gz); break
            except Exception as e: print("download failed", u, e, flush=True)
    comp = "zip" if open(gz, "rb").read(2) == b"PK" else "gzip"
    a = pd.read_csv(gz, header=None, dtype=np.float32, compression=comp).to_numpy()
    np.savez(npz, y=a[:, 0].astype(np.int8), X=a[:, 1:]); del a
z = np.load(npz); y, X = z["y"], z["X"]; print("HIGGS", X.shape, y.mean(), flush=True)
Xtr, ytr, Xte, yte = X[:1_000_000], y[:1_000_000], X[1_000_000:], y[1_000_000:]
scores, names = [], []
for s in range(3):
    m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.1, num_leaves=127, subsample=0.8, subsample_freq=1, random_state=s, verbose=-1, n_jobs=12)
    m.fit(Xtr, ytr); scores.append(m.predict_proba(Xte)[:, 1].astype(np.float32)); names.append(f"lgbm_s{s}")
    m = xgb.XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.1, subsample=0.8, tree_method="hist", device="cuda", random_state=s)
    m.fit(Xtr, ytr); scores.append(m.predict_proba(Xte)[:, 1].astype(np.float32)); names.append(f"xgb_s{s}")
    for w in (64, 256, 1024):
        torch.manual_seed(s); net = torch.nn.Sequential(torch.nn.Linear(28, w), torch.nn.ReLU(), torch.nn.Linear(w, w), torch.nn.ReLU(),
                                                        torch.nn.Linear(w, w), torch.nn.ReLU(), torch.nn.Linear(w, 1)).cuda()
        opt = torch.optim.Adam(net.parameters(), 1e-3); xt = torch.tensor(Xtr).cuda(); yt = torch.tensor(ytr, dtype=torch.float32).cuda()
        for ep in range(8):
            perm = torch.randperm(len(xt), device="cuda")
            for i in range(0, len(xt), 2048):
                b = perm[i:i + 2048]; loss = torch.nn.functional.binary_cross_entropy_with_logits(net(xt[b]).squeeze(1), yt[b])
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): p = torch.cat([torch.sigmoid(net(torch.tensor(Xte[i:i + 1_000_000]).cuda())).squeeze(1).cpu() for i in range(0, len(Xte), 1_000_000)])
        scores.append(p.numpy().astype(np.float32)); names.append(f"mlp{w}_s{s}")
    print("trained seed", s, time.strftime("%T"), flush=True)
S = np.stack(scores); K, N = S.shape
def aucs(idx):
    yy = yte[idx]; n1 = int(yy.sum()); n0 = len(yy) - n1; out = np.empty(K)
    for k in range(K):
        r = np.empty(len(idx)); r[np.argsort(S[k, idx], kind="stable")] = np.arange(1, len(idx) + 1)
        out[k] = (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out
rng = np.random.default_rng(0); full = aucs(np.arange(N)); print("full AUCs", dict(zip(names, full.round(5))), flush=True)
n_ref = 100_000; ref = rng.choice(N, n_ref, replace=False); _, C = fast_delong(S[:, ref], yte[ref])
pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
res = {"names": names, "full_auc": full.tolist(), "n_pool": N, "rows": []}
for n, reps in [(152, 400), (1_000, 400), (10_000, 300), (100_000, 200), (1_000_000, 60), (10_000_000, 20)]:
    A = np.stack([aucs(rng.integers(0, N, n)) for _ in range(reps)])
    for i, j in pairs:
        d = full[i] - full[j]; se = np.sqrt(max(C[i, i] + C[j, j] - 2 * C[i, j], 1e-30) * n_ref / n)
        obs = float(np.mean(np.sign(A[:, i] - A[:, j]) != np.sign(d))); pred = float(norm.cdf(-abs(d) / se))
        res["rows"].append(dict(n=n, reps=reps, a=names[i], b=names[j], delta=float(d), se_diff=float(se), pred=pred, obs=obs))
    json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT); print("n", n, "done", time.strftime("%T"), flush=True)
r = pd.DataFrame(res["rows"]); m = r[(r.pred > 0.01) | (r.obs > 0.01)]
print("informative pairs", len(m), "slope", np.polyfit(m.pred, m.obs, 1)[0] if len(m) > 2 else None,
      "rmse", float(np.sqrt(((m.pred - m.obs) ** 2).mean())) if len(m) else None, flush=True)
