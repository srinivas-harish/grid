"""Table 4 (cross-domain screen) class counts, AUROC level, estimand and source of every row, and
the shortfall MDE/margin at r = 0.9, 0.95 and 0.99 recomputed from the artifact's scalars (screen_table.json:
n_pos, n_neg, best, margin) with the Hanley-McNeil paired MDE of src/law.py / src/screen.py:
MDE(r) = 2.80158 sqrt(2 V (1 - r)), V = Hanley-McNeil variance at the top entry's AUROC.
Checks: the r = 0.9 recomputation equals screen_table.json MDE and shortfall_x on all 14 rows; the 0.95 and 0.99
values are checked against the printed Table 4."""
import os, re
import numpy as np
from cr_lib import Rows, load, HERE, ZSUM

R = Rows('cr_table4.py')
S = load('screen_table.json'); E = load('screen_estimands.json')
SRC = {}
for ln in open(os.path.join(HERE, 'refs', 'cross_benchmark_screen.md')):
    if ln.strip() and not ln.startswith('#'):
        p = [c.strip() for c in ln.split('|')]
        SRC[p[0]] = {'source': p[9], 'caveat': p[10]}


def hm_var(a, n1, n2):
    q1 = a / (2 - a); q2 = 2 * a * a / (1 + a)
    return (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2)


tex = os.path.join(HERE, '..', '..', 'original', 'paper', 'screen.tex')
printed = {}
if os.path.exists(tex):
    for ln in open(tex):
        c = [x.strip() for x in ln.split('&')]
        if len(c) == 7 and 'times' in ln:
            nums = [float(re.sub(r'[^0-9.]', '', x.replace('$\\times$', ''))) for x in c[4:7]]
            printed[c[0]] = nums
NAME = {'molhiv': 'OGB ogbg-molhiv', 'chexpert': 'CheXpert', 'camelyon16': 'CAMELYON16', 'mimic_ihm': 'MIMIC-III IHM',
        'isic2017': 'ISIC 2017', 'herg': 'TDC hERG', 'ames': 'TDC Ames', 'bbb': 'TDC BBB', 'dili': 'TDC DILI',
        'pgp': 'TDC Pgp', 'bioav': 'TDC Bioavailabil', 'hia': 'TDC HIA', 'criteo': 'Criteo', 'higgs': 'HIGGS'}
src = 'artifact/screen_table.json:rows_at_r0.9[id]'
out, mism = [], []
for x in S['rows_at_r0.9']:
    k = x['id']; v = hm_var(x['best'], x['n_pos'], x['n_neg'])
    sh = {r: ZSUM * np.sqrt(2 * v * (1 - r)) / x['margin'] for r in (0.9, 0.95, 0.99)}
    m9 = ZSUM * np.sqrt(2 * v * 0.1)
    assert round(m9, 4) == x['MDE'] and round(sh[0.9], 1) == x['shortfall_x'], (k, m9, x['MDE'], sh[0.9], x['shortfall_x'])
    pr = printed.get(NAME[k])
    if pr:
        for r, val in zip((0.9, 0.95, 0.99), pr):
            if abs((round(sh[r], 1) if sh[r] >= 1 else round(sh[r], 2)) - val) > 1e-9:
                mism.append((k, r, sh[r], val))
    row = {'id': k, 'name': x['name'], 'domain': x['domain'], 'n_test': x['n_test'], 'n_pos': x['n_pos'], 'n_neg': x['n_neg'],
           'auroc_top': x['best'], 'auroc_second': x['second'], 'margin': x['margin'], 'mde_r09': m9,
           'short_r090': sh[0.9], 'short_r095': sh[0.95], 'short_r099': sh[0.99], 'estimand': E[k],
           'scalar_source': SRC[k]['source'], 'caveat': SRC[k]['caveat'], 'printed_screen_tex': pr}
    out.append(row)
    s_ = f'{src}; scalars from {SRC[k]["source"]}'
    R.add(f'T4.{k}.n_pos', x['n_pos'], f'{x["name"]} test positives', s_)
    R.add(f'T4.{k}.n_neg', x['n_neg'], f'{x["name"]} test negatives', s_)
    R.add(f'T4.{k}.auroc', x['best'], f'{x["name"]} AUROC level (top entry; second {x["second"]})', s_)
    R.add(f'T4.{k}.margin', x['margin'], f'{x["name"]} top-two margin', s_)
    R.add(f'T4.{k}.estimand', E[k], f'{x["name"]} estimand', 'artifact/screen_estimands.json (from refs/cross_benchmark_screen.md)')
    R.add(f'T4.{k}.source', SRC[k]['source'], f'{x["name"]} primary source of n_test, n_pos, n_neg, best, second, margin', 'artifact/refs/cross_benchmark_screen.md:source column')
    for r in (0.9, 0.95, 0.99):
        val = round(sh[r], 1) if sh[r] >= 1 else round(sh[r], 2)
        R.add(f'T4.{k}.short_r{int(round(r * 100)):03d}', val, f'{x["name"]} shortfall MDE/margin at r={r} ({sh[r]:.3f}; >1 = unresolvable)', src + ' n_pos,n_neg,best,margin; Hanley-McNeil (src/law.py)')
twelve = [o for o in out if o['domain'] not in ('recsys', 'physics')]
for r in (0.9, 0.95, 0.99):
    R.add(f'T4.n_unresolvable.r{int(round(r * 100)):03d}', int(sum(bool(o[f'short_r{int(round(r * 100)):03d}'] > 1) for o in twelve)), f'of the 12 screened leaderboards, number unresolvable at r={r}', src)
R.dump(rows=out, mismatches_vs_screen_tex=mism, n_unresolvable_non_control=int(sum(bool(o['short_r090'] > 1) for o in twelve)))
