"""Run every cr_*.py number script, save each full JSON output to cr_out/<script>.json, and write ../NUMBERS.tsv (id, number, meaning, source_file:key, script), atomically.
Usage: python3 cr_build_numbers.py [out_path]"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'NUMBERS.tsv')
SCRIPTS = ['cr_table1_pvalues.py', 'cr_seed_z.py', 'cr_new_models.py', 'cr_pooling.py', 'cr_higgs.py', 'cr_pcs.py',
           'cr_ogb_only.py', 'cr_hiv_bounds.py', 'cr_table4.py', 'cr_tox21.py', 'cr_misc.py', 'cr_calibration.py']
rows, seen = [], set()
for s in SCRIPTS:
    res = subprocess.run([sys.executable, os.path.join(HERE, s)], cwd=HERE, capture_output=True, text=True, check=True)
    d = json.loads(res.stdout)
    os.makedirs(os.path.join(HERE, 'cr_out'), exist_ok=True)
    t = os.path.join(HERE, 'cr_out', s[:-3] + '.json.tmp'); open(t, 'w').write(res.stdout); os.replace(t, t[:-4])
    for r in d['numbers']:
        assert r['id'] not in seen, r['id']; seen.add(r['id'])
        rows.append(r)
    print(f'{s}: {len(d["numbers"])} numbers', file=sys.stderr)


def clean(x):
    return str(x).replace('\t', ' ').replace('\n', ' ')


tmp = OUT + '.tmp'
with open(tmp, 'w', encoding='utf-8') as f:
    f.write('id\tnumber\tmeaning\tsource_file:key\tscript\n')
    for r in rows:
        f.write('\t'.join(clean(r[k]) for k in ('id', 'number', 'meaning', 'source', 'script')) + '\n')
os.replace(tmp, OUT)
n = sum(1 for _ in open(OUT, encoding='utf-8')) - 1
assert n == len(rows)
print(f'wrote {OUT}: {n} rows', file=sys.stderr)
