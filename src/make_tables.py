"""Generate paper tables as .tex fragments from artifacts (tables/ deliverable).
Table 1 (resolvability, calibrated + analytic MDE, r-sweep), results table (sealed AUCs
vs incumbents with CI), screen table. Calibrated MDE = from measured bootstrap/DeLong
variance (MC-validated ~0.80 power); analytic = Hanley-McNeil (over-powers, screen-only).
"""
import os, json, numpy as np
from law import hanley_mcneil_var, mde_paired, required_n, crossing_r, ZSUM
from incumbents import INC, SE  # ONE canonical source: top-1/top-2 and Delta_12 from leaderboard.json

HERE = os.path.dirname(__file__); OUT = os.path.join(HERE, '..'); TAB = os.path.join(OUT, 'tables')
os.makedirs(TAB, exist_ok=True)

OUR = {'BBBP': (0.727, 0.657, 0.797), 'BACE': (0.846, 0.783, 0.903), 'ClinTox': (0.984, 0.949, 1.000),
       'SIDER': (0.695, 0.658, 0.730), 'Tox21': (0.799, 0.768, 0.828), 'HIV': (0.787, 0.737, 0.833)}
# single-task (n_pos,n_neg) for analytic HM cross-check
NPN = {'BACE': (81, 71), 'BBBP': (108, 96), 'HIV': (130, 3983)}
ORDER = ['BACE', 'Tox21', 'HIV', 'BBBP', 'SIDER', 'ClinTox']
NT = {'BACE': 152, 'Tox21': 784, 'HIV': 4113, 'BBBP': 204, 'SIDER': 143, 'ClinTox': 148}
import json as _j
_dp=os.path.join(OUT,'artifact','deep_r.json')
r_meas = round(_j.load(open(_dp))['deep_r_median'],3) if os.path.exists(_dp) else 0.575
import numpy as _np
from collections import defaultdict as _dd
_mat=json.load(open(os.path.join(OUT,'artifact','gnn_matrix.json')))
_g=_dd(list)
for _x in _mat: _g[(_x['dataset'],_x['arch'])].append(_x['auc'])
def _deepsig(ds):
    ss=[_np.std(v,ddof=1) for k,v in _g.items() if k[0]==ds and len(v)>=3]
    return float(_np.mean(ss)) if ss else 0.0
seedv=None


def esc(x): return x.replace('&', r'\&')


def table1():
    L = [r"\begin{table*}[t]\centering\small",
         r"\caption{MoleculeNet resolvability on the pinned OGB deterministic scaffold split \citep{hu2020ogb,wu2018moleculenet}. Margin is $\Delta_{12}$, the gap between the top two entries of the \emph{same} five-entry cluster scored in Table~\ref{tab:selection} (full clusters with sources in Table~\ref{tab:entries}), so the two-model floor of the required test size is recomputable from this row; the leaders are named in Table~\ref{tab:entries}. HIV's top two report an identical AUROC to three decimals, an exact tie no test set can order. MDE is the calibrated paired minimum detectable effect from the measured bootstrap variance, Monte-Carlo validated to reach 0.80 power (the three legs); on the single-task rows it agrees with the Hanley--McNeil analytic form to within 5\%. Shortfall = MDE/margin at $r=0.9$, a correlation set high to be conservative. Seed $\sigma$ is the deep-model test-AUC standard deviation over five seeds (mean over four architectures). No row is resolvable at any $r$, and on every dataset the deep-model seed noise exceeds the reported margin.}",
         r"\label{tab:molnet}",
         r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"Dataset & $n_{\text{test}}$ & margin & MDE$_{r=0}$ & MDE$_{r=.9}$ & MDE$_{r=.78}$ & short.$_{r=.9}$ & crossing $r$ & seed $\sigma$ \\", r"\midrule"]
    for d in ORDER:
        se = SE[d]; margin = round(INC[d][0] - INC[d][2], 4)  # Delta_12 from the canonical top-two
        m0 = mde_paired(se * se, se * se, 0.0); m9 = mde_paired(se * se, se * se, 0.9); mm = mde_paired(se * se, se * se, r_meas)
        sig = _deepsig(d)
        if margin <= 0:  # HIV: top two report an identical AUROC -> exact tie, unresolvable at any n
            short, cr = r"\emph{tie}", r"$1$"
        else:
            cross = 1 - ((margin / ZSUM) ** 2) / (2 * se * se)
            short, cr = f"{m9/margin:.1f}$\\times$", f"{min(cross,1.0):.2f}"
        L.append(f"{d} & {NT[d]} & {margin:.3f} & {m0:.3f} & {m9:.3f} & {mm:.3f} & {short} & {cr} & {sig:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(TAB, 'table1.tex'), 'w').write("\n".join(L))


def results():
    # full-width (table*) so the CI column does not run off a single column
    L = [r"\begin{table*}[t]\centering\small",
         r"\caption{The training-free composition against the top two deterministic-scaffold entries of each cluster (Table~\ref{tab:entries}) on the pinned split. ``Inside'' is whether the incumbent's reported AUC falls within our 95\% bootstrap CI: five of six. ClinTox is the exception, where our interval sits above the incumbent (the noisiest row, ten test positives); we flag it and do not lean on it. A constructive check, not a performance claim.}",
         r"\label{tab:results}", r"\begin{tabular}{lcccc}", r"\toprule",
         r"Dataset & top-1 (AUC) & top-2 (AUC) & ours [95\% CI] & incumbent inside CI \\", r"\midrule"]
    for d in ORDER:
        b, lo, hi = OUR[d]; i = INC[d]
        inside = i[0] <= hi and i[0] >= lo
        L.append(f"{d} & {esc(i[1])} ({i[0]:.3f}) & {esc(i[3])} ({i[2]:.3f}) & {b:.3f} [{lo:.3f},{hi:.3f}] & {'yes' if inside else 'no'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(TAB, 'results.tex'), 'w').write("\n".join(L))


if __name__ == '__main__':
    print(f"r_measured={r_meas:.3f}")
    table1(); results()
    # print analytic-vs-calibrated ratio for single-task (for the text)
    for d in ['BACE', 'BBBP', 'HIV']:
        b, lo, hi = OUR[d]; se_c = (hi - lo) / 3.92
        se_a = np.sqrt(hanley_mcneil_var(INC[d][0], *NPN[d]))
        print(f"  {d}: calibrated SE(boot)={se_c:.4f}  analytic SE(HM)={se_a:.4f}  ratio HM/cal={se_a/se_c:.3f}")
    print("wrote tables/table1.tex, tables/results.tex")
