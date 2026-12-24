"""Ten-fold scaffold pooling against the single OGB split, from followup/analysis_final2.json:cv.
For each model pair on each task: pooled paired difference over 10 scaffold folds with SE = sqrt(sum fold var)/10,
MDE = 2.80 SE; ogb_mde = 2.80 * SE_diff on the OGB split from the same models' bootstrap SEs and r.
mde_ratio = OGB SE_diff / pooled SE (shrinkage); predicted sqrt(10)."""
import numpy as np
from cr_lib import Rows, load

R = Rows('cr_pooling.py')
C = load('followup/analysis_final2.json')['cv']
src = 'artifact/followup/analysis_final2.json:cv.<task>.<pair>'
rows = [(t, k, x) for t, v in C.items() for k, x in v.items()]
ratios = [x['mde_ratio'] for _, _, x in rows]
res = [x for _, _, x in rows if x['resolvable']]
res_ogb = [x for _, _, x in rows if abs(x['delta']) >= x['ogb_mde']]
small = [x for _, _, x in rows if abs(x['delta']) < 0.01]
R.add('pool.n_pairs', len(rows), f'model pairs with ten complete folds over tasks {sorted(C)}', src)
R.add('pool.mde_ratio.median', round(float(np.median(ratios)), 1), f'median shrinkage of the paired MDE, OGB single split / ten pooled folds ({np.median(ratios):.3f}; IQR {np.percentile(ratios,25):.2f}-{np.percentile(ratios,75):.2f})', src + '.mde_ratio')
R.add('pool.mde_ratio.predicted', round(float(np.sqrt(10)), 1), 'predicted shrinkage sqrt(10) (= sqrt(N_pooled/n_test) for ten equal folds)', 'arithmetic')
R.add('pool.resolvable.pooled', len(res), 'pairs resolvable with ten folds pooled (|delta| >= pooled MDE)', src + '.resolvable')
R.add('pool.resolvable.ogb', len(res_ogb), 'same pairs and deltas resolvable at the single-OGB-split MDE', src + '.ogb_mde')
R.add('pool.resolvable.min_gap', round(min(abs(x['delta']) for x in res), 3), f'smallest |gap| among pooled-resolvable pairs ({min(abs(x["delta"]) for x in res):.4f})', src + '.delta')
R.add('pool.small.n', len(small), 'pairs with |gap| < 0.01', src + '.delta')
R.add('pool.small.resolvable', sum(x['resolvable'] for x in small), 'pairs with |gap| < 0.01 that become resolvable when pooled', src + '.resolvable')
models = sorted({m for _, k, _ in rows for m in k.split('|')})
R.dump(models=models, per_task={t: len(v) for t, v in C.items()})
