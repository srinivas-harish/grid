"""Addition 4.3: the correlation ladder. r climbs as compared models grow more alike; the paired
MDE shrinks with it, but even at the top rung it exceeds today's MoleculeNet margins. Each rung's r
is measured from real per-molecule test scores (DeLong), not assumed. Emits ladder.json + ladder.tex.
"""
import os, glob, json, numpy as np
from law import fast_delong, mde_paired

HERE = os.path.dirname(__file__); ART = os.path.join(HERE, '..', 'artifact')
ORDER = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']
SE_REP = 0.025  # representative small-benchmark SE for the MDE column


def _preds(sub, name):
    out = {}
    for f in glob.glob(os.path.join(ART, sub, name, '*.csv')):
        arr = np.loadtxt(f, delimiter=',', skiprows=1)
        if arr.ndim == 2 and arr.shape[0] > 20:
            out[os.path.basename(f)[:-4]] = (arr[:, 1].astype(int), arr[:, 2])
    return out


def _r(y, a, b):
    y = y.astype(float); m = ~np.isnan(y)
    if len(np.unique(y[m])) < 2: return None
    _, cov = fast_delong(np.vstack([a[m], b[m]]), y[m].astype(int))
    den = np.sqrt(cov[0, 0] * cov[1, 1])
    return cov[0, 1] / den if den > 0 else None


def main():
    cross, deeparch, sameseed = [], [], []
    for name in ORDER:
        # rung: cross-representation (fingerprint / chemberta / molformer) from measured_r.json handled below
        dp = _preds('predictions_deep', name)
        s0 = {k[:-3]: v for k, v in dp.items() if k.endswith('_s0')}  # arch -> preds at seed 0
        archs = list(s0)
        for i in range(len(archs)):
            for j in range(i + 1, len(archs)):
                r = _r(s0[archs[i]][0], s0[archs[i]][1], s0[archs[j]][1])
                if r is not None: deeparch.append(r)
        # rung: same architecture, different seed
        byarch = {}
        for k, v in dp.items():
            a = k.rsplit('_s', 1)[0]; byarch.setdefault(a, []).append(v)
        for a, seeds in byarch.items():
            for i in range(len(seeds)):
                for j in range(i + 1, len(seeds)):
                    r = _r(seeds[i][0], seeds[i][1], seeds[j][1])
                    if r is not None: sameseed.append(r)
    cross = [x['r_delong'] for x in json.load(open(os.path.join(ART, 'measured_r.json')))
             if 'emb' in x['pair'] and 'fp' in x['pair']]
    rungs = [
        ('Independent (floor)', 0.0),
        ('Different representations', float(np.median(cross))),
        ('Different architectures', float(np.median(deeparch))),
        ('Same arch., different seed', float(np.median(sameseed))),
        ('Same model (limit)', 0.99),
    ]
    out = []
    for label, r in rungs:
        mde = mde_paired(SE_REP ** 2, SE_REP ** 2, min(r, 0.999))
        out.append({'rung': label, 'r': round(r, 3), 'mde_at_SE0.025': round(mde, 4)})
        print(f"{label:38s} r={r:.3f}  MDE={mde:.4f}")
    json.dump({'rungs': out, 'SE_rep': SE_REP, 'n_cross': len(cross), 'n_deeparch': len(deeparch),
               'n_sameseed': len(sameseed)}, open(os.path.join(ART, 'ladder.json'), 'w'), indent=1)
    # LaTeX table
    lines = [r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lcc}', r'\toprule',
             r'compared models & measured $r$ & MDE ($\mathrm{SE}{=}.025$) \\', r'\midrule']
    for row in out:
        rv = '---' if row['rung'].startswith('Independent') else f"{row['r']:.2f}"
        rv = '$\\to 1$' if row['rung'].startswith('Same model') else rv
        lines.append(f"{row['rung']} & {rv} & {row['mde_at_SE0.025']:.3f} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(HERE, '..', 'paper', 'ladder.tex'), 'w').write('\n'.join(lines))


if __name__ == '__main__':
    main()
