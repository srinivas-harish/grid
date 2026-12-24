"""End-to-end: fit base learners -> greedy ensemble selection on valid -> seal on
OGB test with bootstrap CI -> compare to incumbents. Writes artifacts/report.json.

Incumbents (Family-A deterministic Bemis-Murcko scaffold split, ROC-AUC):
  best_released  : best single reported model (the directive's win target)
  same_split     : MOLTOP's in-house re-runs on the EXACT OGB indices (true same-split)
  gnn_borrowed   : GEM / D-MPNN, borrowed by MOLTOP (same protocol, not same indices)
"""
import os, json, numpy as np
from evalx import fit_all, greedy_select, _weighted, mean_auc, LEARNERS
from seal import bootstrap_ci
import argparse

ARTDIR = os.path.join(os.path.dirname(__file__), '..', 'artifacts')

INCUMBENT = {
    # dataset: (best_released_auc, model, same_split_ECFP_RF, MOLTOP, GEM_borrowed, DMPNN_borrowed)
    'BBBP':    (0.729, 'Uni-Mol',  0.686, 0.689, 0.724, 0.710),
    'BACE':    (0.857, 'Uni-Mol',  0.838, 0.829, 0.856, 0.809),
    'ClinTox': (0.932, 'MolCLR',   0.717, 0.736, 0.901, 0.906),
    'SIDER':   (0.672, 'GEM',      0.671, 0.660, 0.672, 0.570),
    'Tox21':   (0.796, 'Uni-Mol',  0.728, 0.763, 0.781, 0.759),
    'HIV':     (0.808, 'Uni-Mol',  0.763, 0.808, 0.806, 0.771),
}


def run(name, rounds=60, n_boot=2000):
    preds, Y, (tr, va, te), tasks = fit_all(name)
    keys = list(LEARNERS)
    # per-learner valid & test single-model AUCs (diagnostics)
    solo = {k: (mean_auc(preds[k]['valid'], Y, va), mean_auc(preds[k]['test'], Y, te)) for k in keys}
    # greedy ensemble selection on validation
    weights, valid_score = greedy_select(preds, Y, va, keys, rounds=rounds)
    wsel = {k: w for k, w in zip(keys, weights) if w > 0}
    test_probs = _weighted(preds, keys, weights, 'test')     # [t]->prob vector on test
    # stack into [n_test, n_tasks] for bootstrap
    P = np.stack(test_probs, axis=1)
    Yte = Y[te]
    point, lo, hi, sd = bootstrap_ci(Yte, P, n_boot=n_boot, seed=0)
    inc = INCUMBENT[name]
    res = {
        'dataset': name, 'n_test': int(len(te)), 'n_tasks': int(Y.shape[1]),
        'point': point, 'ci_lo': lo, 'ci_hi': hi, 'boot_std': sd,
        'valid_score': valid_score,
        'weights': wsel,
        'solo_valid_test': solo,
        'incumbent_best': inc[0], 'incumbent_model': inc[1],
        'same_split_ecfp_rf': inc[2], 'moltop': inc[3], 'gem': inc[4], 'dmpnn': inc[5],
        'beats_best_point': point > inc[0],
        'beats_best_ci_floor': lo > inc[0],
        'beats_same_split_ci_floor': lo > inc[2],
        'beats_gem_point': point > inc[4],
    }
    return res


def fmt(r):
    flag = 'WIN(CI-floor)' if r['beats_best_ci_floor'] else ('win(point)' if r['beats_best_point'] else '—')
    return (f"{r['dataset']:8s} test={r['n_test']:5d}  "
            f"OURS={r['point']:.4f} [{r['ci_lo']:.4f},{r['ci_hi']:.4f}]  "
            f"| SOTA={r['incumbent_best']:.3f}({r['incumbent_model']})  GEM={r['gem']:.3f}  "
            f"ECFP+RF={r['same_split_ecfp_rf']:.3f}  DMPNN={r['dmpnn']:.3f}  -> {flag}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+',
                    default=['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV'])
    ap.add_argument('--rounds', type=int, default=60)
    a = ap.parse_args()
    os.makedirs(ARTDIR, exist_ok=True)
    allres = {}
    for name in a.datasets:
        r = run(name, rounds=a.rounds)
        allres[name] = r
        print(fmt(r), flush=True)
        print("   weights:", {k: r['weights'][k] for k in r['weights']}, flush=True)
    with open(os.path.join(ARTDIR, 'report.json'), 'w') as f:
        json.dump(allres, f, indent=2)
    print("\nsaved artifacts/report.json")
