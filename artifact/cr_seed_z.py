"""Seed-only z of each top-two difference from the leaders' own published run statistics.
z = (m1 - m2) / sqrt(s1^2/n1 + s2^2/n2), the SE of the difference of two published means from their
published SDs and run counts. No test-set sampling noise enters. Inputs: published_seed_stats.json,
leaderboard.json (which two entries are the top two)."""
import numpy as np
from cr_lib import Rows, load, top_two

R = Rows('cr_seed_z.py')
P = load('published_seed_stats.json')
out = {}
for t in ['BACE', 'BBBP', 'ClinTox', 'Tox21', 'HIV', 'SIDER']:
    (a, ma), (b, mb) = top_two()[t][:2]
    if a not in P or b not in P or t not in P[a] or t not in P[b]:
        out[t] = {'top_two': [a, b], 'z': None, 'note': 'a top-two entry has no published run statistics'}
        continue
    (m1, s1), n1 = P[a][t], P[a]['runs']
    (m2, s2), n2 = P[b][t], P[b]['runs']
    se = float(np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)); z = (m1 - m2) / se
    out[t] = {'top_two': [a, b], 'means': [m1, m2], 'sds': [s1, s2], 'runs': [n1, n2], 'se_diff': se, 'z': z}
src = 'artifact/published_seed_stats.json (Uni-Mol 3 seeds, MolCLR 3, GEM 4); leaderboard.json top two'
for t in ['BACE', 'BBBP', 'ClinTox', 'Tox21']:
    o = out[t]
    R.add(f'seedz.{t.lower()}', round(o['z'], 2), f"{t} seed-only z, {o['top_two'][0]} ({o['means'][0]}, SD {o['sds'][0]}, n={o['runs'][0]}) vs {o['top_two'][1]} ({o['means'][1]}, SD {o['sds'][1]}, n={o['runs'][1]})", src)
R.add('seedz.hiv', 0.0, f"HIV top two {out['HIV']['top_two']} report an identical 0.808 (tie; MOLTOP has no published run SD here)", src)
R.add('seedz.runs.unimol', P['Uni-Mol']['runs'], 'Uni-Mol published runs (seeds)', src)
R.add('seedz.runs.molclr', P['MolCLR']['runs'], 'MolCLR published runs', src)
R.add('seedz.runs.gem', P['GEM']['runs'], 'GEM published runs', src)
R.add('seedz.max', round(max(out[t]['z'] for t in ['BACE', 'BBBP', 'ClinTox', 'Tox21']), 2), 'largest seed-only z over the four tasks with published SDs for both leaders (SIDER: ECFP has none)', src)
R.dump(detail=out)
