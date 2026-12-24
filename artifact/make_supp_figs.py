"""Supplement figures S1 to S3 (power, seed SD, required test size) from the result files in artifact/.
Usage: python3 make_supp_figs.py OUTDIR
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
PLAIN = FuncFormatter(lambda v, _: f'{v/1e6:g}M' if v >= 1e6 else f'{v/1e3:g}K' if v >= 1e5 else f'{v:,.0f}' if v >= 1 else f'{v:g}')


def plain_log(ax, axes='xy'):
    for a in axes:
        axis = ax.xaxis if a == 'x' else ax.yaxis
        axis.set_major_formatter(PLAIN); axis.set_minor_formatter(NullFormatter())

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC = os.path.join(REPO, 'src')
sys.path.insert(0, SRC)
from law import mde_paired, required_n
from incumbents import INC as _INC

ART = os.path.join(REPO, 'artifact')
OUT = sys.argv[1]
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'figure.dpi': 150,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'serif',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
CB = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#000000', '#F0E442']
INC = {d: (v[0], v[2]) for d, v in _INC.items()}
MARGIN_FLOOR = 5e-4
NT = {'BBBP': 204, 'BACE': 152, 'ClinTox': 148, 'SIDER': 143, 'Tox21': 784, 'HIV': 4113}
ORDER = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name)); plt.close(fig)


def f2():  # required test size against target gap
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    deltas = np.logspace(-3.3, -1.3, 100)
    se, n0 = 0.03, 200
    for r, c in [(0.0, CB[0]), (0.9, CB[1])]:
        req = [required_n(n0, mde_paired(se * se, se * se, r), dl) for dl in deltas]
        ax.plot(deltas, req, color=c, lw=1.4, label=f'$r={r}$')
    # construction check: sigma 0.03 at n 200
    assert abs(required_n(200, mde_paired(0.03**2, 0.03**2, 0.9), 0.005) - 200 * (2.80158 * 0.03 * np.sqrt(0.2) / 0.005)**2) < 50
    ymult = {'BACE': 0.8, 'BBBP': 1.15, 'HIV': 1.15}
    vas = {'BACE': 'top', 'BBBP': 'bottom', 'HIV': 'bottom'}
    for d in ['BACE', 'BBBP', 'HIV']:
        ax.axhline(NT[d], color='gray', ls=':', lw=0.6)
        ax.text(5.2e-4, NT[d] * ymult[d], f'{d} $n$={NT[d]}', fontsize=7, color='gray', ha='left', va=vas[d])
    ax.set_ylim(25, None)
    ax.axvspan(0.001, 0.005, alpha=0.08, color='red')
    ax.set_xscale('log'); ax.set_yscale('log')
    plain_log(ax)
    ax.set_xlabel('target AUROC gap $\\Delta$'); ax.set_ylabel('required test size')
    ax.legend(frameon=False, loc='upper right')
    save(fig, 'fig_required_n.pdf')


def f4():  # power of the paired test at the MDE
    d = json.load(open(os.path.join(ART, 'mc_power.json')))
    assert len(d) == 30 and min(c['power'] for c in d if c['npos'] == 10) == 0.536
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    small = [c for c in d if c['npos'] <= 12]; big = [c for c in d if c['npos'] > 12]
    ax.scatter([c['r_real'] for c in big], [c['power'] for c in big], s=14, color=CB[0], label='36 to 152 positives', zorder=3)
    ax.scatter([c['r_real'] for c in small], [c['power'] for c in small], s=16, color=CB[3], marker='x', label='10 positives', zorder=3)
    ax.axhline(0.80, color='k', ls='--', lw=0.8); ax.text(0.05, 0.81, 'nominal 0.80', fontsize=7)
    ax.set_xlabel('correlation $r$'); ax.set_ylabel('power at the MDE')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.14))
    save(fig, 'fig_power.pdf')


def f5():  # published gap against MDE, other test sets
    rows = json.load(open(os.path.join(ART, 'screen_table.json')))['rows_at_r0.9']
    assert sum(1 for r in rows if r['domain'] not in ('recsys', 'physics') and not r['resolvable']) == 10
    DOM = {'molecular': CB[0], 'imaging': CB[1], 'clinical': CB[4], 'histopath': CB[3]}
    NAME = {'molecular': 'molecular', 'imaging': 'imaging', 'clinical': 'clinical', 'histopath': 'histopathology'}
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    seen = set()
    label_pts = {'OGB ogbg-molhiv': 'OGB molhiv', 'CAMELYON16': 'CAMELYON16',
                 'TDC DILI': 'DILI', 'MIMIC-III IHM': 'MIMIC-III', 'CheXpert (Atelectasi': 'CheXpert'}
    for row in rows:
        if row['domain'] not in DOM:
            continue  # Criteo and HIGGS lie outside the plotted range
        m = row['margin']; mde = row['MDE']; dom = row['domain']
        ax.scatter(mde, m, s=26, color=DOM[dom], edgecolor='white', lw=0.4, zorder=3,
                   label=NAME[dom] if dom not in seen else None); seen.add(dom)
        key = row['name'][:20]
        if key in label_pts:
            ax.annotate(label_pts[key], (mde, m), fontsize=7, xytext=(4, 2), textcoords='offset points')
    lim = [3e-4, 0.1]
    ax.plot(lim, lim, 'k--', lw=0.9); ax.fill_between(lim, [1e-5, 1e-5], lim, alpha=0.06, color='red')
    ax.text(0.03, 5e-4, 'gap below MDE', fontsize=7, color='#a00', ha='center')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(3e-4, 0.05)
    ax.set_xlabel('MDE at $r{=}0.9$ (AUROC)'); ax.set_ylabel('published top-two gap')
    ax.legend(frameon=False, loc='upper left', fontsize=7, handletextpad=0.2)
    save(fig, 'unused_other_test_sets.pdf')


def f6():  # seed SD against published gap
    mat = json.load(open(os.path.join(ART, 'gnn_matrix.json')))
    assert len(mat) == 120
    from collections import defaultdict
    g = defaultdict(list)
    for x in mat: g[(x['dataset'], x['arch'])].append(x['auc'])
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    seen = set()
    for (dset, arch), v in g.items():
        if len(v) < 3 or dset not in INC: continue
        margin = max(INC[dset][0] - INC[dset][1], MARGIN_FLOOR)
        dodge = {'BACE': 0.9, 'SIDER': 1.1}.get(dset, 1.0)   # BACE and SIDER share a gap of 0.001; side by side, not on top
        ax.scatter(margin * dodge, np.std(v, ddof=1), s=14, color=CB[ORDER.index(dset)], zorder=3, clip_on=False,
                   label=dset if dset not in seen else None); seen.add(dset)
    lim = [3.5e-4, 0.05]; ax.plot(lim, lim, 'k--', lw=0.8)
    ax.fill_between(lim, lim, [0.05, 0.05], alpha=0.06, color=CB[2])
    ax.text(3.8e-4, 2.6e-3, 'seed SD above gap', fontsize=7, color=CB[2], va='bottom')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(1e-3, 0.05)
    plain_log(ax)
    ax.set_xlabel('published top-two gap'); ax.set_ylabel('seed SD (5 seeds)')
    ax.legend(ncol=2, frameon=False, fontsize=7, loc='lower right', columnspacing=0.6, handletextpad=0.1)
    save(fig, 'fig_seed.pdf')


def f7():  # reversal calibration on 240 pairs
    rows = json.load(open(os.path.join(ART, 'calibration.json')))
    summ = json.load(open(os.path.join(ART, 'calibration_summary.json')))
    assert summ['n_pairs'] == 240 and summ['calibration_slope'] == 1.058 and summ['rmse_pred_vs_obs'] == 0.0571
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for i, d in enumerate(ORDER):
        ok = [r for r in rows if r['dataset'] == d and r['obs_flip_halfsplit'] == r['obs_flip_halfsplit']]
        ax.scatter([r['pred_flip'] for r in ok], [r['obs_flip_halfsplit'] for r in ok], s=12, color=CB[i],
                   alpha=0.55, edgecolor='none', zorder=2, label=d)
    for b in summ['binned']:
        ax.scatter(b[1], b[2], s=42, color='k', marker='D', zorder=4)
    ax.plot([0, 0.5], [0, 0.5], 'k--', lw=0.9, zorder=1)
    ax.set_xlabel('predicted reversal probability')
    ax.set_ylabel('observed reversal rate')
    ax.text(0.49, 0.02, f"slope {summ['calibration_slope']:.2f}, RMSE {summ['rmse_pred_vs_obs']:.3f}",
            fontsize=7, va='bottom', ha='right')
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 0.5)
    ax.legend(ncol=2, frameon=False, fontsize=7, loc='upper left', columnspacing=0.7, handletextpad=0.2)
    save(fig, 'unused_calibration.pdf')


if __name__ == '__main__':
    for f in (f2, f4, f6):
        f(); print('wrote', f.__name__)
