"""Leg 2 (measured r) + Leg 3 (seed variance), local, no new installs.
Diverse representations on the pinned OGB split: tuned fingerprint GBDT, fingerprint RF,
frozen ChemBERTa-MLM read-out, frozen MoLFormer read-out. Per-molecule test predictions
written to artifact/predictions/<dataset>/<model>.csv (harness schema). Pairwise DeLong r
(exact) + bootstrap r; seed variance for the stochastic learners.
"""
import os, sys, json, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from evalx2 import load_all, _X
from law import delong_r

OUT = os.path.join(os.path.dirname(__file__), '..')
DATASETS = ['BBBP', 'BACE', 'ClinTox', 'SIDER', 'Tox21', 'HIV']
EMAP = {'chemberta': 'chemberta_mlm', 'molformer': 'molformer'}
FP = ['morgan2c', 'morgan3c', 'maccs', 'avalon', 'rdkit2d']


def pw(y): return float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)


def fit_lgbm(Xtr, ytr, Xte, seed):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, min_child_samples=20, n_jobs=8,
        scale_pos_weight=1, verbosity=-1, random_state=seed, bagging_seed=seed, feature_fraction_seed=seed)
    m.fit(Xtr, ytr.astype(int)); return m.predict_proba(Xte)[:, 1]


def fit_rf(Xtr, ytr, Xte, seed):
    m = RandomForestClassifier(n_estimators=400, max_features='sqrt', min_samples_leaf=2,
        class_weight='balanced_subsample', n_jobs=8, random_state=seed)
    m.fit(Xtr, ytr.astype(int)); return m.predict_proba(Xte)[:, 1]


def fit_lr(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=1.0, max_iter=1500, class_weight='balanced', random_state=42)
    m.fit(sc.transform(Xtr), ytr.astype(int)); return m.predict_proba(sc.transform(Xte))[:, 1]


def task_auc(y, p, mask):  # single-task helper
    return roc_auc_score(y[mask], p[mask])


def main():
    r_records = []      # pairwise r per dataset (task-averaged for multitask via pooled first task set)
    seed_records = []   # seed variance per dataset/model
    for name in DATASETS:
        blocks, Y, tasks, dev, te = load_all(name)
        Xfp = _X(blocks, FP)
        # representative task for r/seed (task 0; for single-task it's the task)
        preds = {}
        # train only on labelled molecules: Tox21 task 0 has missing labels, and NaN.astype(int) created a
        # third class that put P(class 0) in predict_proba[:, 1] (the inverted Tox21 scores in the submission)
        dev = dev[~np.isnan(Y[dev, 0])]
        # deterministic representation-diverse readouts on task 0
        for key, ek in EMAP.items():
            Xe = blocks[ek]
            p = fit_lr(Xe[dev], Y[dev, 0], Xe[te]); preds['emb_' + key] = p
        # fingerprint GBDT + RF (seed 0 as the canonical prediction)
        preds['fp_lgbm'] = fit_lgbm(Xfp[dev], Y[dev, 0], Xfp[te], 0)
        preds['fp_rf'] = fit_rf(Xfp[dev], Y[dev, 0], Xfp[te], 0)
        yte = Y[te, 0]; mask = ~np.isnan(yte)
        # write predictions (harness schema)
        pdir = os.path.join(OUT, 'artifact', 'predictions', name); os.makedirs(pdir, exist_ok=True)
        for k, p in preds.items():
            np.savetxt(os.path.join(pdir, f'{k}.csv'),
                       np.column_stack([np.where(mask)[0], yte[mask], p[mask]]),
                       delimiter=',', header='test_idx,label,score', comments='', fmt=['%d', '%d', '%.6f'])
        # pairwise DeLong r + bootstrap r
        keys = list(preds)
        yb = yte[mask]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                pa, pbp = preds[keys[i]][mask], preds[keys[j]][mask]
                r_dl, aa, ab, _ = delong_r(pa, pbp, yb)
                # bootstrap r
                rng = np.random.default_rng(0); idx = np.arange(len(yb)); rs = []
                for _ in range(400):
                    b = rng.choice(idx, len(idx), True)
                    if len(np.unique(yb[b])) < 2: continue
                    a1 = roc_auc_score(yb[b], pa[b]); a2 = roc_auc_score(yb[b], pbp[b]); rs.append((a1, a2))
                rs = np.array(rs); r_bs = float(np.corrcoef(rs[:, 0], rs[:, 1])[0, 1])
                r_records.append({'dataset': name, 'pair': f'{keys[i]}~{keys[j]}',
                                  'r_delong': round(r_dl, 3), 'r_bootstrap': round(r_bs, 3),
                                  'auc_a': round(aa, 3), 'auc_b': round(ab, 3)})
        # seed variance (stochastic learners, 5 seeds)
        for mdl, fn in [('fp_lgbm', fit_lgbm), ('fp_rf', fit_rf)]:
            aucs = []
            for s in range(5):
                p = fn(Xfp[dev], Y[dev, 0], Xfp[te], s); aucs.append(task_auc(yte, p, mask))
            seed_records.append({'dataset': name, 'model': mdl, 'seed_aucs': [round(a, 4) for a in aucs],
                                 'mean': round(float(np.mean(aucs)), 4), 'std': round(float(np.std(aucs, ddof=1)), 4)})
        print(f"{name}: r pairs done ({len([x for x in r_records if x['dataset']==name])}), "
              f"seed std lgbm={[s['std'] for s in seed_records if s['dataset']==name and s['model']=='fp_lgbm'][0]}", flush=True)
    json.dump(r_records, open(os.path.join(OUT, 'artifact', 'measured_r.json'), 'w'), indent=2)
    json.dump(seed_records, open(os.path.join(OUT, 'artifact', 'seed_variance.json'), 'w'), indent=2)
    # pooled r summary
    allr = [x['r_delong'] for x in r_records]
    print(f"\nPOOLED measured r (DeLong): median={np.median(allr):.3f} "
          f"IQR=[{np.percentile(allr,25):.3f},{np.percentile(allr,75):.3f}] min={min(allr):.3f} max={max(allr):.3f}")
    print("seed std by model:",
          {m: round(float(np.mean([s['std'] for s in seed_records if s['model']==m])), 4) for m in ['fp_lgbm', 'fp_rf']})


if __name__ == '__main__':
    main()
