"""Top-two gaps restricted to entries on the OGB deterministic scaffold split.
Entries marked chirality_free in split_provenance.json (MolCLR, KPGT) and unverified entries are dropped; the
top two of the remaining board give the gap; shortfall = MDE(r=0.9) / gap with the Table 1 SE (same SE as the
full-board Table 1). Also prints the per-entry split of every five-entry cluster (Table 3 / entries.tex)."""
from cr_lib import TASKS, Rows, load, se_table1, top_two, mde

R = Rows('cr_ogb_only.py')
SE = se_table1(); LB = load('leaderboard.json'); SP = load('split_provenance.json')
OGB = set(SP['ogb'])
out = {}
src = 'artifact/leaderboard.json; artifact/split_provenance.json; report_final.json (SE)'
for t in TASKS:
    ent = sorted([(e['model'], e['auc']) for e in LB[t]], key=lambda x: -x[1])
    og = [e for e in ent if e[0] in OGB]
    gap = round(og[0][1] - og[1][1], 4)
    m9 = float(mde(SE[t], SE[t], 0.9))
    short = None if gap <= 0 else round(m9 / gap, 1)
    cluster = [(m, a, 'OGB' if m in OGB else ('chirality-free' if m in SP['chirality_free'] else 'unverified')) for m, a in top_two()[t]]
    out[t] = {'top_two_ogb': og[:2], 'gap': gap, 'mde_r09': round(m9, 4), 'shortfall_r09': short, 'cluster_split': cluster}
    R.add(f'ogb.gap.{t.lower()}', gap, f'{t} OGB-split-only top-two gap ({og[0][0]} {og[0][1]} vs {og[1][0]} {og[1][1]})', src)
    R.add(f'ogb.short_r09.{t.lower()}', 'tie' if short is None else short, f'{t} OGB-split-only shortfall at r=0.9 (MDE {m9:.4f})', src)
sh = [v['shortfall_r09'] for v in out.values() if v['shortfall_r09'] is not None]
R.add('ogb.short_r09.min', min(sh), 'smallest OGB-split-only shortfall at r=0.9 (paper: 1.3x)', src)
R.add('ogb.short_r09.max', max(sh), 'largest OGB-split-only shortfall at r=0.9 (paper: 38x)', src)
assert all(s > 1 for s in sh)
ov = SP['molclr_test_overlap_with_ogb']
for t, (a, b) in ov.items():
    R.add(f'split.molclr_overlap.{t.lower()}', round(100 * a / b, 1), f'MolCLR chirality-free test set: % of molecules shared with the OGB test set on {t} ({a}/{b})', 'the test-set sizes stated in each source paper (transcribed in split_provenance.json)')
R.dump(detail=out)
