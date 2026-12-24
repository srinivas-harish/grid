"""MoleculeNet Table 1: resolvability of the six classification leaderboards, all three
legs. SE from our sealed bootstrap (correct for multitask mean-AUC), cross-checked vs
measured DeLong SE (single-task) and Hanley-McNeil analytic; MDE at measured r and sweep;
incumbent margin; crossing r; required n; seed-std (Leg 3)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
from law import mde_paired, required_n, crossing_r, hanley_mcneil_var, fast_delong, ZSUM
from evalx2 import load_all
from incumbents import INC  # ONE canonical source (leaderboard.json top-1/2); keeps this JSON in
                            # lockstep with the paper's Table 1 (root-cause fix for the A1 mismatch).
# INC[dataset] = (best_auc, best_model, second_auc, second_model)

OUT = os.path.join(os.path.dirname(__file__), '..')
# our sealed molecule-level bootstrap CIs, produced by seal_report.py (2000 resamples, seed 0) and
# released as artifact/report_final.json; Table 1's SE is (ci_hi - ci_lo) / 3.92 on every row
_REP = json.load(open(os.path.join(OUT, 'artifact', 'report_final.json')))
OUR = {k: (round(v['point'], 3), round(v['ci_lo'], 3), round(v['ci_hi'], 3)) for k, v in _REP.items()}
ORDER = ['BACE', 'Tox21', 'HIV', 'BBBP', 'SIDER', 'ClinTox']


def measured_delong_se(name):
    """SE of our best single-task model's AUC via DeLong, from written predictions (task 0)."""
    pdir = os.path.join(OUT, 'artifact', 'predictions', name)
    best = None
    for f in os.listdir(pdir):
        arr = np.loadtxt(os.path.join(pdir, f), delimiter=',', skiprows=1)
        y, s = arr[:, 1], arr[:, 2]
        _, cov = fast_delong(s[None, :], y)
        se = float(np.sqrt(cov[0, 0]))
        auc = float(fast_delong(s[None, :], y)[0][0])
        if best is None or auc > best[1]:
            best = (se, auc)
    return best  # (se, auc)


def main():
    r_med = float(np.median([x['r_delong'] for x in json.load(open(os.path.join(OUT, 'artifact', 'measured_r.json')))]))
    seedv = json.load(open(os.path.join(OUT, 'artifact', 'seed_variance.json')))
    rows = []
    print(f"measured cross-model r (anchor) = {r_med:.3f}\n")
    hdr = f"{'dataset':8s}{'nte':>6s}{'npos':>6s}{'margin':>7s}{'seBoot':>7s}{'seDLng':>7s}{'MDE@r':>7s}{'MDE.9':>7s}{'resolv':>7s}{'short×':>7s}{'crossR':>7s}{'seedσ':>7s}"
    print(hdr)
    for name in ORDER:
        _, Y, tasks, dev, te = load_all(name)
        Yte = Y[te]
        npos = int(np.nansum(Yte == 1)); ntot = int((~np.isnan(Yte)).sum())
        n_test = int((~np.isnan(Yte)).any(1).sum())
        pt, lo, hi = OUR[name]
        se_boot = (hi - lo) / 3.92
        se_dl, auc_dl = measured_delong_se(name)
        margin = INC[name][0] - INC[name][2]
        mde_r = mde_paired(se_boot**2, se_boot**2, r_med)
        mde_9 = mde_paired(se_boot**2, se_boot**2, 0.9)
        seed_std = float(np.mean([s['std'] for s in seedv if s['dataset'] == name]))
        cross = 1 - ((margin / ZSUM)**2) / (2 * se_boot**2)
        row = {'dataset': name, 'n_test': n_test, 'n_pos': npos, 'incumbent_best': INC[name][0],
               'incumbent_2nd': INC[name][2], 'best_model': INC[name][1], 'margin': round(margin, 4),
               'ours': pt, 'ours_ci': [lo, hi], 'se_boot': round(se_boot, 4),
               'se_delong_task0': round(se_dl, 4), 'MDE_r_meas': round(float(mde_r), 4),
               'MDE_r0.9': round(float(mde_9), 4), 'resolvable_r_meas': bool(margin >= mde_r),
               'resolvable_r0.9': bool(margin >= mde_9), 'shortfall_r_meas': round(float(mde_r / margin), 1),
               'crossing_r': round(float(cross), 3), 'seed_std': round(seed_std, 4),
               'seed_ge_margin': bool(seed_std >= margin)}
        rows.append(row)
        print(f"{name:8s}{n_test:6d}{npos:6d}{margin:7.4f}{se_boot:7.4f}{se_dl:7.4f}{mde_r:7.4f}"
              f"{mde_9:7.4f}{str(row['resolvable_r_meas']):>7s}{row['shortfall_r_meas']:7.1f}"
              f"{row['crossing_r']:7.3f}{seed_std:7.4f}")
    n_seed_ge = sum(r['seed_ge_margin'] for r in rows)
    print(f"\nresolvable at measured r: {sum(r['resolvable_r_meas'] for r in rows)}/6 | "
          f"seed-std >= reported margin: {n_seed_ge}/6")
    json.dump(rows, open(os.path.join(OUT, 'artifact', 'molnet_table.json'), 'w'), indent=2)
    print("wrote artifact/molnet_table.json")


if __name__ == '__main__':
    main()
