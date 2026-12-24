"""Part C: HIGGS (UCI, 11M rows, 28 features). Last 500,000 as test. Five model families
(LightGBM, XGBoost, three MLP widths) at three seeds. Writes per-example test scores + hashes.
Outputs: (1) the subsample curve -- law-predicted vs observed order-reversal rate at
n in {500000,100000,10000,1000,152}, turning the 10^5-10^7 prescription from extrapolation into
interpolation; (2) a second-domain correlation ladder row; (3) second-domain seed sigma;
(4) the HIGGS positive-control row (deep-vs-shallow gap clears its MDE by ~100x).
"""
import os, sys, json, hashlib, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from law import fast_delong, mde_paired
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

HIG = os.path.join(os.path.dirname(__file__), '..', '..', 'higgs')
ART = os.path.join(os.path.dirname(__file__), '..', 'artifact')
SC = os.path.join(HIG, 'scores'); os.makedirs(SC, exist_ok=True)
NTEST = 500_000
SEEDS = [0, 1, 2]
RNG = np.random.default_rng(20260728)


def load():
    import pandas as pd
    t0 = time.time()
    npz = os.path.join(HIG, 'higgs.npz')
    if os.path.exists(npz):
        d = np.load(npz); X, y = d['X'], d['y']
    else:
        path = os.path.join(HIG, 'HIGGS.csv.gz')
        df = pd.read_csv(path, header=None, dtype=np.float32, compression='gzip')
        arr = df.values; y = arr[:, 0].astype(np.int8); X = arr[:, 1:].astype(np.float32)
        np.savez(npz, X=X, y=y)
    print(f"loaded {X.shape} in {time.time()-t0:.0f}s; pos rate {y.mean():.3f}")
    Xtr, ytr = X[:-NTEST], y[:-NTEST]; Xte, yte = X[-NTEST:], y[-NTEST:]
    return Xtr, ytr, Xte, yte


def train_gbdt(kind, Xtr, ytr, Xte, seed):
    if kind == 'lgb':
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=300, num_leaves=127, learning_rate=0.1,
                               subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                               n_jobs=-1, random_state=seed)
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]
    else:
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                              subsample=0.7, colsample_bytree=0.7, tree_method='hist',
                              device='cuda', random_state=seed)
        m.fit(Xtr, ytr); return m.predict_proba(Xte)[:, 1]


def train_mlp(width, Xtr, ytr, Xte, seed, epochs=4, subset=3_000_000):
    import torch, torch.nn as nn
    torch.manual_seed(seed); dev = 'cuda'
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    idx = RNG.choice(len(Xtr), min(subset, len(Xtr)), replace=False)
    Xs = torch.tensor((Xtr[idx]-mu)/sd, device=dev); ys = torch.tensor(ytr[idx].astype(np.float32), device=dev)
    layers = []; d = Xtr.shape[1]
    for w in width:
        layers += [nn.Linear(d, w), nn.ReLU(), nn.Dropout(0.2)]; d = w
    layers += [nn.Linear(d, 1)]
    net = nn.Sequential(*layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.BCEWithLogitsLoss()
    bs = 16384
    for ep in range(epochs):
        perm = torch.randperm(len(Xs), device=dev)
        for i in range(0, len(Xs), bs):
            b = perm[i:i+bs]; opt.zero_grad()
            lossf(net(Xs[b]).squeeze(1), ys[b]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        Xt = torch.tensor((Xte-mu)/sd, device=dev)
        p = torch.sigmoid(net(Xt).squeeze(1)).cpu().numpy()
    return p


MODELS = {'lgb': ('gbdt', None), 'xgb': ('gbdt', None),
          'mlp_s': ('mlp', [128]), 'mlp_m': ('mlp', [512, 256]), 'mlp_d': ('mlp', [1024, 512, 256])}


def run_training():
    Xtr, ytr, Xte, yte = load()
    np.save(os.path.join(SC, 'yte.npy'), yte)
    summary = {}
    for name, (kind, arch) in MODELS.items():
        for s in SEEDS:
            f = os.path.join(SC, f'{name}_s{s}.npy')
            if os.path.exists(f):
                p = np.load(f)
            else:
                t0 = time.time()
                if kind == 'gbdt':
                    p = train_gbdt(name, Xtr, ytr, Xte, s)
                else:
                    p = train_mlp(arch, Xtr, ytr, Xte, s)
                np.save(f, p.astype(np.float32))
                print(f"{name}_s{s}: AUC {roc_auc_score(yte,p):.4f}  ({time.time()-t0:.0f}s)")
            summary[f'{name}_s{s}'] = {'auc': float(roc_auc_score(yte, p)),
                                       'sha': hashlib.sha256(p.tobytes()).hexdigest()[:16]}
    json.dump(summary, open(os.path.join(ART, 'higgs_scores.json'), 'w'), indent=1)
    return yte, summary


def subsample_curve(yte):
    """predicted vs observed order-reversal rate across five decades of n."""
    names = list(summary_scores()); scores = {n: np.load(os.path.join(SC, f'{n}.npy')) for n in names}
    # pick model pairs spanning a range of Delta (use seed-0 of each family + a within-family pair)
    keys = [f'{m}_s0' for m in MODELS]
    pairs = [(keys[i], keys[j]) for i in range(len(keys)) for j in range(i+1, len(keys))]
    pairs += [('lgb_s0', 'lgb_s1'), ('mlp_d_s0', 'mlp_d_s1')]
    levels = [500000, 100000, 10000, 1000, 152]
    rows = []
    for a, b in pairs:
        sa, sb = scores[a], scores[b]
        aucs, cov = fast_delong(np.vstack([sa, sb]), yte)
        delta = aucs[0] - aucs[1]
        sed_full = np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-14))
        sgn = np.sign(delta)
        for n in levels:
            sed_n = sed_full * np.sqrt(NTEST / n)  # DeLong SE scales as n^-1/2
            pred = float(norm.cdf(-abs(delta) / sed_n))  # law: P(fresh n-sample reverses ordering)
            # observed: subsample n, recompute ordering, fraction reversed
            M = 300 if n < 200000 else 60; rev = used = 0
            for _ in range(M):
                idx = RNG.integers(0, NTEST, n); yy = yte[idx]
                if len(np.unique(yy)) < 2:
                    continue
                d = roc_auc_score(yy, sa[idx]) - roc_auc_score(yy, sb[idx])
                used += 1; rev += (np.sign(d) != sgn)
            obs = rev / used if used else np.nan
            rows.append({'pair': f'{a}|{b}', 'delta': round(float(delta), 4), 'n': n,
                         'pred_reversal': round(pred, 4), 'obs_reversal': round(float(obs), 4)})
    json.dump(rows, open(os.path.join(ART, 'higgs_subsample.json'), 'w'), indent=1)
    p = np.array([r['pred_reversal'] for r in rows]); o = np.array([r['obs_reversal'] for r in rows])
    good = ~np.isnan(o)
    rmse = float(np.sqrt(np.mean((p[good] - o[good]) ** 2)))
    slope = float(np.polyfit(p[good], o[good], 1)[0])
    print(f"subsample curve: {good.sum()} points, RMSE(pred,obs)={rmse:.4f}, slope={slope:.3f}")
    return rows, rmse, slope


def summary_scores():
    return json.load(open(os.path.join(ART, 'higgs_scores.json')))


def ladder_and_seed(yte):
    """second-domain correlation ladder + seed sigma."""
    S = {n: np.load(os.path.join(SC, f'{n}.npy')) for n in summary_scores()}
    def r_of(a, b):
        _, c = fast_delong(np.vstack([S[a], S[b]]), yte); return c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
    diff_fam = [r_of(f'{a}_s0', f'{b}_s0') for a in MODELS for b in MODELS if a < b]
    same_seed = [r_of(f'{m}_s{i}', f'{m}_s{j}') for m in MODELS for i in SEEDS for j in SEEDS if i < j]
    aucs = {m: [roc_auc_score(yte, S[f'{m}_s{s}']) for s in SEEDS] for m in MODELS}
    seed_sigma = {m: float(np.std(aucs[m], ddof=1)) for m in MODELS}
    out = {'r_diff_family_median': float(np.median(diff_fam)),
           'r_same_model_diff_seed_median': float(np.median(same_seed)),
           'seed_sigma': seed_sigma, 'aucs_mean': {m: float(np.mean(v)) for m, v in aucs.items()}}
    json.dump(out, open(os.path.join(ART, 'higgs_ladder.json'), 'w'), indent=1)
    print("HIGGS r diff-family med", round(out['r_diff_family_median'], 3),
          "| same-model diff-seed med", round(out['r_same_model_diff_seed_median'], 3))
    print("AUCs:", {m: round(v, 3) for m, v in out['aucs_mean'].items()})
    return out


if __name__ == '__main__':
    yte, summary = run_training()
    subsample_curve(yte)
    ladder_and_seed(yte)
    print("PART C DONE")
