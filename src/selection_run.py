"""Addition 4.1 driver: selection analysis on the assembled Family-A leaderboards.
Exchangeability p, closed-form PCS + MC cross-check, E[rank of true best], and the leaderboard
required-n for PCS>=0.9 -- the last computed by the canonical req_n module and checked against the
two-model floor and five-entry ceiling as build-failing unit tests. Delta_12 and Delta_15 are printed
as columns so the floor is recomputable from the page. Single source: incumbents/leaderboard.json.
"""
import os, json, numpy as np
from selection import exchangeability_p, pcs_integral, pcs_mc, ranking_stats
from incumbents import SE, NT, ORDER, clusters
from req_n import compute as reqn_compute, run_unit_tests, ceiling_factor

HERE = os.path.dirname(__file__); ART = os.path.join(HERE, '..', 'artifact')
R_HEAD = 0.9
TOPK = 5


def main():
    rows, fac, t2, t5 = reqn_compute()
    run_unit_tests(rows, fac)   # BUILD FAILS if any req_n violates floor/ceiling
    C = clusters()
    out = {}
    for task in ORDER:
        topK = [a for _, a in C[task]['top5']]
        se = SE[task]; n0 = NT[task]; r = rows[task]
        ex = exchangeability_p(topK, se, R_HEAD)
        pcs = pcs_integral(topK, se, R_HEAD); pcsmc = pcs_mc(topK, se, R_HEAD)
        rk = ranking_stats(topK, se, R_HEAD)
        pcs_by_r = {str(rr): round(pcs_integral(topK, se, rr), 3) for rr in [0.5, 0.6, 0.7, 0.78, 0.9, 0.95]}
        reqn = r['reqn']
        out[task] = {'K': len(topK), 'top_aucs': [round(x, 3) for x in topK],
                     'd12': r['d12'], 'd15': r['d15'], 'floor': None if not np.isfinite(r['floor']) else int(round(r['floor'])),
                     'ceiling': None if not np.isfinite(r['ceil']) else int(round(r['ceil'])),
                     'pcs_by_r': pcs_by_r, 'max_pcs_over_r_0.5_0.95': max(pcs_by_r.values()),
                     'spread': ex['obs_spread'], 'expected_null_spread': ex['expected_null_spread'],
                     'p_exchangeable': ex['p_exchangeable'], 'narrower_than_null': ex['narrower_than_null'],
                     'PCS': round(pcs, 3), 'PCS_mc': round(pcsmc, 3),
                     'p_top3_correct': rk['p_top3_correct'], 'E_rank_true_best': rk['E_rank_true_best'],
                     'req_n_PCS90': None if not np.isfinite(reqn) else int(round(reqn)),
                     'req_n_is_tie': not np.isfinite(reqn), 'n_now': n0}
        rq = '∞(tie)' if not np.isfinite(reqn) else f"{int(round(reqn)):,}"
        print(f"{task:8s} d12={r['d12']:.3f} d15={r['d15']:.3f} p_exch={ex['p_exchangeable']:.2f} "
              f"PCS={pcs:.2f} rank_best={rk['E_rank_true_best']:.2f} req_n={rq} (now {n0})")
    json.dump(out, open(os.path.join(ART, 'selection_results.json'), 'w'), indent=1)
    print(f"ceiling factor (t5/t2)^2 = {fac:.3f}; UNIT TESTS PASS (floor<=req_n<=ceiling)")
    # LaTeX table: Delta_12, Delta_15 explicit so the two-model floor is checkable from the page
    L = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
         r'task & $\Delta_{12}$ & $\Delta_{15}$ & $p_{\text{exch}}$ & PCS & $\overline{\text{rank}}_{\text{best}}$ & $n$ for PCS$\ge$.9 \\',
         r'\midrule']
    for task in ORDER:
        o = out[task]
        req = r'$\infty$' if o['req_n_is_tie'] else f"{o['req_n_PCS90']:,}"
        L.append(f"{task} & {o['d12']:.3f} & {o['d15']:.3f} & {o['p_exchangeable']:.2f} & {o['PCS']:.2f} & "
                 f"{o['E_rank_true_best']:.1f} & {req} ({o['n_now']:,}) \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(HERE, '..', 'paper', 'selection.tex'), 'w').write('\n'.join(L))


if __name__ == '__main__':
    main()
