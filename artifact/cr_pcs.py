"""PCS read as a posterior, and the selection bias of plug-in PCS.

Model (src/selection.py): observed top-K AUROCs X = mu + SE (sqrt(r) Z + sqrt(1-r) eps), equicorrelated, r = 0.9,
SE = Table 1 SE. PCS = P(argmax X = argmax mu) = int phi(e) prod_j Phi((mu_1-mu_j)/(SE sqrt(1-r)) + e) de.
1. Posterior check: under a flat prior, mu | x ~ N(x, Sigma); Monte Carlo P(argmax mu = observed leader) is
   compared with the PCS integral evaluated at the observed AUROCs (they are equal by symmetry of the noise).
2. Plug-in bias: take the published board as the truth, redraw a board, select its top five by the redrawn
   scores, and evaluate plug-in PCS on the redrawn top five. Its average is compared with the true PCS.
Monte Carlo seeds are fixed. Inputs: leaderboard.json, report_final.json (SE), selection_results.json (published PCS)."""
import numpy as np
from scipy.stats import norm
from cr_lib import Rows, load, se_table1

R = Rows('cr_pcs.py')
SE = se_table1(); LB = load('leaderboard.json'); SEL = load('selection_results.json')
r = 0.9
E = np.linspace(-8, 8, 4001); W = norm.pdf(E) * (E[1] - E[0])


def pcs_vec(M, se):
    """PCS integral for each row of M (rows = boards of top-K AUROCs, any order)."""
    M = -np.sort(-np.atleast_2d(M), axis=1)
    d = (M[:, :1] - M[:, 1:]) / (se * np.sqrt(1 - r))           # [B, K-1]
    P = np.prod(norm.cdf(d[:, :, None] + E[None, None, :]), axis=1)   # [B, len(E)]
    return P @ W


out = {}
for t, seed in (('BACE', 1), ('HIV', 2), ('BBBP', 3), ('SIDER', 4), ('Tox21', 5), ('ClinTox', 6)):
    rng = np.random.default_rng(seed); se = SE[t]
    board = np.array(sorted([e['auc'] for e in LB[t]], reverse=True)); top5 = board[:5]
    integ = float(pcs_vec(top5, se)[0])
    N = 2_000_000
    zc = rng.standard_normal((N, 1)); eps = rng.standard_normal((N, 5))
    mu = top5[None, :] - se * (np.sqrt(r) * zc + np.sqrt(1 - r) * eps)
    post = float(np.mean(np.argmax(mu, 1) == 0)); post_se = float(np.sqrt(post * (1 - post) / N))
    res = {'pcs_integral': integ, 'pcs_published': SEL[t]['PCS'], 'posterior_mc': post, 'posterior_mc_se': post_se}
    for name, truth in (('top5', top5), ('full', board)):
        B = 20000; K = len(truth)
        X = truth[None, :] + se * (np.sqrt(r) * rng.standard_normal((B, 1)) + np.sqrt(1 - r) * rng.standard_normal((B, K)))
        sel = -np.sort(-X, axis=1)[:, :5]
        vals = np.concatenate([pcs_vec(sel[i:i + 2000], se) for i in range(0, B, 2000)])
        res[f'plugin_mean_{name}'] = float(vals.mean()); res[f'plugin_mean_{name}_se'] = float(vals.std() / np.sqrt(B))
        res[f'K_{name}'] = K
    out[t] = res
src = 'artifact/leaderboard.json; report_final.json (SE); src/selection.py model at r=0.9'
for t in ('BACE', 'HIV'):
    o = out[t]
    R.add(f'pcs.{t.lower()}.integral', round(o['pcs_integral'], 3), f'{t} PCS integral at the observed top-five AUROCs (published {o["pcs_published"]})', src + f'; selection_results.json:{t}.PCS')
    R.add(f'pcs.{t.lower()}.posterior_mc', round(o['posterior_mc'], 3), f'{t} flat-prior posterior P(observed leader is truly best), Monte Carlo 2e6 draws (MC SE {o["posterior_mc_se"]:.4f})', src)
o = out['BACE']
R.add('pcs.bace.plugin_mean', round(o['plugin_mean_full'], 2), f'BACE plug-in PCS averaged over redrawn boards (truth = published board of {o["K_full"]} entries, top five reselected; {o["plugin_mean_full"]:.3f} +- {o["plugin_mean_full_se"]:.3f})', src)
R.add('pcs.bace.plugin_mean_top5truth', round(o['plugin_mean_top5'], 2), f'BACE plug-in PCS averaged over redrawn boards, truth = published top five only ({o["plugin_mean_top5"]:.3f} +- {o["plugin_mean_top5_se"]:.3f})', src)
R.add('pcs.bace.true', round(o['pcs_integral'], 2), 'BACE true PCS when the published board is the truth (= PCS integral, 0.354)', src)
R.add('pcs.hiv.plugin_mean', round(out['HIV']['plugin_mean_full'], 2), f'HIV plug-in PCS averaged over redrawn boards (true {out["HIV"]["pcs_integral"]:.3f})', src)
pubs = {t: SEL[t]['PCS'] for t in SEL}
near = {t: v for t, v in pubs.items() if v < 0.9}
R.add('pcs.range.min', round(min(pubs.values()), 2), f'smallest published PCS among the six tasks ({min(pubs, key=pubs.get)})', 'artifact/selection_results.json:<task>.PCS')
R.add('pcs.range.near_tied_max', round(max(pubs[t] for t in ('BACE', 'HIV')), 2), 'PCS on the two tasks whose top five are near-tied and not rejected as a tie (BACE 0.354, HIV 0.271)', 'artifact/selection_results.json:<task>.PCS,p_exchangeable')
R.add('pcs.n_tasks_below_0.9', len(near), f'tasks whose published PCS < 0.9 (reported as ties under the PCS<0.9 rule): {sorted(near)}', 'artifact/selection_results.json:<task>.PCS')
R.dump(detail=out, published_pcs=pubs)
