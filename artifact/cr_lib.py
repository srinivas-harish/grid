"""Shared helpers for the number scripts (cr_*.py).

Every cr_*.py script reads existing result files only (no training, no model runs) and prints one JSON
object whose "numbers" list holds rows {id, number, meaning, source, script}. cr_build_numbers.py runs
them all and writes NUMBERS.tsv.

Inputs, all relative to this directory:
  report_final.json, leaderboard.json, deep_r.json, ladder.json, selection_results.json,
  screen_table.json, higgs_subsample.json, predictions/          (main runs)
  followup/analysis_final2.json, followup/higgs_1e7.json          (follow-up runs: new models, pooling, HIGGS at 1e7)
  published_seed_stats.json, split_provenance.json                 (transcribed from the cited sources)
"""
import json, os, sys
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['BACE', 'BBBP', 'ClinTox', 'SIDER', 'Tox21', 'HIV']
Z_A = norm.ppf(1 - 0.05 / 2)          # 1.95996
Z_B = norm.ppf(0.80)                  # 0.84162
ZSUM = Z_A + Z_B                      # 2.80158, as in src/law.py

# Table 1 standard errors as hard-coded in src/incumbents.py (SE dict) and used by src/make_tables.py.
# se_table1() re-derives them from report_final.json and asserts equality.
SE_INCUMBENTS_PY = {'BBBP': 0.0357, 'BACE': 0.0306, 'ClinTox': 0.0130, 'SIDER': 0.0184, 'Tox21': 0.0153, 'HIV': 0.0245}


def load(name):
    return json.load(open(os.path.join(HERE, name)))


def r3(x):
    """Round half up to 3 decimals (how the CI bounds were rounded into src/make_tables.py OUR)."""
    return float(Decimal(repr(x)).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP))


def se_table1():
    """Table 1 SE = (ci_hi - ci_lo)/3.92 with the bootstrap CI bounds of report_final.json rounded half-up
    to 3 decimals, then rounded to 4 decimals. Asserted equal to the SE dict that make_tables.py uses."""
    rep = load('report_final.json')
    se = {t: round((r3(rep[t]['ci_hi']) - r3(rep[t]['ci_lo'])) / 3.92, 4) for t in TASKS}
    for t in TASKS:
        assert abs(se[t] - SE_INCUMBENTS_PY[t]) < 1e-12, (t, se[t], SE_INCUMBENTS_PY[t])
    return se


def se_bootstrap_unrounded():
    rep = load('report_final.json')
    return {t: (rep[t]['ci_hi'] - rep[t]['ci_lo']) / 3.92 for t in TASKS}


def top_two():
    """Top-two (model, auc) per task from leaderboard.json, order-stable for ties, as src/incumbents.py."""
    lb = load('leaderboard.json')
    out = {}
    for t in TASKS:
        ent = sorted([(e['model'], e['auc']) for e in lb[t]], key=lambda x: -x[1])
        out[t] = ent[:5]
    return out


def margin(t):
    c = top_two()[t]
    return round(c[0][1] - c[1][1], 4)


def mde(se_a, se_b, r):
    return ZSUM * np.sqrt(max(se_a ** 2 + se_b ** 2 - 2 * r * se_a * se_b, 0.0))


class Rows:
    def __init__(self, script):
        self.script = script
        self.rows = []

    def add(self, id_, number, meaning, source):
        self.rows.append({'id': id_, 'number': number, 'meaning': meaning, 'source': source, 'script': self.script})
        return number

    def dump(self, **extra):
        out = {'script': self.script, 'numbers': self.rows}
        out.update(extra)
        print(json.dumps(out, indent=1, default=float))


def fmt(x, nd=3):
    return f"{x:.{nd}f}"
