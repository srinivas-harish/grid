"""ONE canonical incumbent source for Tables 2, 3, 4. Derives top-1/top-2, Delta_12, Delta_15 and the
top-five clusters directly from the primary-sourced leaderboard.json, so Table 3's margin column and
Table 4's cluster are Delta_12 from the SAME entry set (root-cause fix for the A1 inconsistency).
"""
import os, json

HERE = os.path.dirname(__file__); ART = os.path.join(HERE, '..', 'artifact')
SE = {'BBBP': 0.0357, 'BACE': 0.0306, 'ClinTox': 0.0130, 'SIDER': 0.0184, 'Tox21': 0.0153, 'HIV': 0.0245}
NT = {'BBBP': 204, 'BACE': 152, 'ClinTox': 148, 'SIDER': 143, 'Tox21': 784, 'HIV': 4113}
ORDER = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']

_LB = json.load(open(os.path.join(ART, 'leaderboard.json')))


def top5(task):
    """[(model, auc), ...] top five by AUC, order-stable for ties (source order)."""
    ent = [(e['model'], e['auc']) for e in _LB[task]]
    ent = sorted(ent, key=lambda x: -x[1])
    return ent[:5]


def clusters():
    out = {}
    for t in ORDER:
        c = top5(t)
        d12 = round(c[0][1] - c[1][1], 4)
        d15 = round(c[0][1] - c[4][1], 4)
        out[t] = {'top5': c, 't1': c[0], 't2': c[1], 'd12': d12, 'd15': d15,
                  'se': SE[t], 'n0': NT[t]}
    return out


# Table-2/3 compatibility: INC[task] = (top1_auc, top1_name, top2_auc, top2_name)
_C = clusters()
INC = {t: (_C[t]['t1'][1], _C[t]['t1'][0], _C[t]['t2'][1], _C[t]['t2'][0]) for t in ORDER}


if __name__ == '__main__':
    for t in ORDER:
        c = _C[t]
        print(f"{t:8s} top1={c['t1'][0]}({c['t1'][1]:.3f}) top2={c['t2'][0]}({c['t2'][1]:.3f}) "
              f"d12={c['d12']:.3f} d15={c['d15']:.3f}")
