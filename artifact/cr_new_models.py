"""New-model measurements on the OGB split, from followup/analysis_final2.json. Pretrained models: Uni-Mol, MoLFormer-XL ('molformer'),
ChemBERTa-2 ('chemberta2'), Qwen3-0.6B ('qwen3'); 'ecfp_lgbm' is the fingerprint baseline.
r = molecule-bootstrap correlation of task-mean AUROC between two models' seed-0 test predictions.
Transformer seed SD = SD over seeds for qwen3, chemberta2, molformer (Uni-Mol is unseeded; it enters r only)."""
import numpy as np
from cr_lib import Rows, load

R = Rows('cr_new_models.py')
D = load('followup/analysis_final2.json')['ogb']
PRE = ['unimol', 'molformer', 'chemberta2', 'qwen3']; TR = ['qwen3', 'chemberta2', 'molformer']
src = 'artifact/followup/analysis_final2.json:ogb'
rs, rs_all, sds, cover = [], [], [], {}
for t, v in D.items():
    cover[t] = {m: v['stats'][m]['n_seeds'] for m in v['stats']}
    for k, r in v['r'].items():
        a, b = k.split('|'); rs_all.append(r)
        if a in PRE and b in PRE: rs.append(r)
    sds += [v['stats'][m]['sd'] for m in TR if m in v['stats']]
R.add('new.r.median', round(float(np.median(rs)), 2), f'median pairwise r among the four pretrained models over the tasks each ran on ({len(rs)} task-pairs; {np.median(rs):.4f})', src + '.<task>.r')
R.add('new.r.min', round(min(rs), 2), f'smallest pretrained-pair r ({min(rs):.4f})', src + '.<task>.r')
R.add('new.r.max', round(max(rs), 2), f'largest pretrained-pair r ({max(rs):.4f})', src + '.<task>.r')
R.add('new.r.n_pairs', len(rs), 'number of pretrained task-pairs behind the median r (Uni-Mol on 4 tasks x 6 pairs + 2 tasks x 3 pairs)', src + '.<task>.r')
R.add('new.r.median_incl_ecfp', round(float(np.median(rs_all)), 2), f'median r including the ECFP-LightGBM baseline ({len(rs_all)} task-pairs; range {min(rs_all):.2f}-{max(rs_all):.2f})', src + '.<task>.r')
R.add('new.seed_sd.median', round(float(np.median(sds)), 3), f'median seed SD of the three transformers over six tasks ({len(sds)} values; {np.median(sds):.4f}; range {min(sds):.3f}-{max(sds):.3f})', src + '.<task>.stats.<model>.sd')
zs = {t: v['z'] for t, v in D.items()}
tmax = max(zs, key=lambda t: abs(zs[t]))
R.add('new.z.max', round(abs(zs[tmax]), 2), f'largest top-two z among the new models, {tmax} ({D[tmax]["top"][0]} vs {D[tmax]["top"][1]}, gap {D[tmax]["gap"]:.4f}, p {D[tmax]["p"]:.3f})', src + f'.{tmax}.z')
for t, v in D.items():
    R.add(f'new.gap.{t}', round(v['gap'], 4), f'{t} new-model top-two gap ({v["top"][0]} vs {v["top"][1]})', src + f'.{t}.gap')
    R.add(f'new.z.{t}', round(v['z'], 2), f'{t} new-model top-two paired z (p {v["p"]:.3f}; MDE {v["mde"]:.3f}; resolvable {v["gap"] >= v["mde"]})', src + f'.{t}.z')
    R.add(f'new.pcs.{t}', round(v['pcs_flat_prior'], 2), f'{t} new-model flat-prior PCS of the observed leader', src + f'.{t}.pcs_flat_prior')
assert all(v['gap'] < v['mde'] for v in D.values())
cl = {k: r for k, r in D['clintox']['r'].items() if 'unimol' in k}
R.add('new.clintox.unimol_r.min', round(min(cl.values()), 2), 'ClinTox: smallest r between Uni-Mol and any other model', src + '.clintox.r')
R.add('new.clintox.unimol_r.max', round(max(cl.values()), 2), 'ClinTox: largest r between Uni-Mol and any other model', src + '.clintox.r')
uni = [t for t in D if 'unimol' in D[t]['stats']]
R.add('new.unimol.tasks', ','.join(uni), 'tasks with a Uni-Mol run (unseeded: SD 0 on BACE/ClinTox; BBBP runs at two batch sizes; SIDER 1 run)', src + '.<task>.stats.unimol')
R.dump(coverage=cover, unimol_tasks=uni, unimol_stats={t: D[t]['stats']['unimol'] for t in uni}, clintox_unimol_r=cl,
       all_resolvable=False)
