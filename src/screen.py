"""Apply the admissibility law across the cross-benchmark screen (Table 2) and to the
six MoleculeNet rows. HM-analytic MDE (prediction-free screen), reported at r=0 (anchor),
r=0.9 (realistic), and r=r_measured (from Leg 2 median) where available.
"""
import os, json, numpy as np
from law import hanley_mcneil_var, mde_from_auc, required_n, crossing_r

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, '..')


def load_screen():
    rows = []
    for ln in open(os.path.join(OUT, 'refs', 'cross_benchmark_screen.md')):
        ln = ln.strip()
        if not ln or ln.startswith('#'):
            continue
        p = [c.strip() for c in ln.split('|')]
        rows.append(dict(id=p[0], name=p[1], domain=p[2], n_test=int(p[3]), n_pos=int(p[4]),
                         n_neg=int(p[5]), best=float(p[6]), second=float(p[7]), margin=float(p[8])))
    return rows


def r_measured_median():
    p = os.path.join(OUT, 'artifact', 'measured_r.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return float(np.median([x['r_delong'] for x in d]))


def screen_row(row, r):
    v = hanley_mcneil_var(row['best'], row['n_pos'], row['n_neg'])
    mde = mde_from_auc(row['best'], row['n_pos'], row['n_neg'], r)
    return {
        **row, 'r': r, 'MDE': round(float(mde), 4),
        'resolvable': bool(row['margin'] >= mde),
        'shortfall_x': round(float(mde / row['margin']), 1) if row['margin'] > 0 else None,
        'required_n': int(required_n(row['n_test'], mde, row['margin'])) if row['margin'] > 0 else None,
        'crossing_r': round(crossing_r(row['best'], row['n_pos'], row['n_neg'], row['margin']), 3),
    }


def main():
    rm = r_measured_median()
    r_anchor = rm if rm is not None else 0.9
    print(f"measured-r median anchor = {rm} (fallback 0.9 if None)\n")
    rows = load_screen()
    print(f"{'benchmark':22s}{'n_test':>7s}{'margin':>8s}{'MDE@.9':>8s}{'resolv':>7s}{'short×':>7s}{'req_n':>10s}{'cross_r':>8s}")
    out = []
    n_unres = 0
    for row in rows:
        s = screen_row(row, 0.9)
        out.append(s)
        if not s['resolvable']:
            n_unres += 1
        print(f"{row['name'][:22]:22s}{row['n_test']:7d}{row['margin']:8.4f}{s['MDE']:8.4f}"
              f"{str(s['resolvable']):>7s}{s['shortfall_x']:7.1f}{s['required_n']:10d}{s['crossing_r']:8.3f}")
    print(f"\nunresolvable at r=0.9: {n_unres}/{len(rows)} across {len(set(r['domain'] for r in rows))} domains")
    # also compute at r=0 and r=measured for the band
    band = {}
    for r in ([0.0, 0.9, 0.95] + ([round(rm, 3)] if rm is not None else [])):
        band[str(r)] = sum(1 for row in rows if not screen_row(row, r)['resolvable'])
    print("unresolvable count by r:", band)
    json.dump({'r_measured_median': rm, 'rows_at_r0.9': out, 'unresolvable_by_r': band},
              open(os.path.join(OUT, 'artifact', 'screen_table.json'), 'w'), indent=2)
    print("\nwrote artifact/screen_table.json")
    emit_latex(rows)


def _fmtn(n):
    return f"{n/1e6:.1f}M" if n >= 1e6 else f"{n:,}"


def emit_latex(rows):
    """Full-width screen table with shortfall at r=0.9/0.95/0.99 (sensitivity; scales as sqrt(1-r))."""
    CONTROLS = {'criteo', 'higgs'}  # large-n positive controls, shown separately from the twelve
    def short(row, r):
        m = mde_from_auc(row['best'], row['n_pos'], row['n_neg'], r)
        return m / row['margin'] if row['margin'] > 0 else None
    screen12 = sorted([r for r in rows if r['id'] not in CONTROLS], key=lambda x: -short(x, 0.9))
    controls = sorted([r for r in rows if r['id'] in CONTROLS], key=lambda x: -short(x, 0.9))
    L = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{5pt}",
         r"\caption{Cross-benchmark screen, every scalar primary-sourced. Shortfall is the paired MDE against the "
         r"reported top-two margin; columns give it at $r=0.9$, $0.95$, and $0.99$ (it scales as $\sqrt{1-r}$), "
         r"so the verdict is shown across the correlation an imaging or clinical backbone-fine-tune might reach, "
         r"not imposed at one $r$. A shortfall above $1$ is unresolvable. Ten of the twelve leaderboards fail at "
         r"$r=0.9$; every non-molecular failing row is still unresolvable at $r=0.95$ and only MIMIC-III flips at "
         r"$r=0.99$. Criteo is a positive control: at $8.4$M test rows a $0.001$ margin clears its MDE by $4\times$, "
         r"so the instrument returns admissible when the test set supports the claim.}",
         r"\label{tab:screen}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Benchmark & domain & $n_{\text{test}}$ & margin & short.$_{.9}$ & short.$_{.95}$ & short.$_{.99}$ \\",
         r"\midrule"]
    def cell(x):
        return f"{x:.1f}$\\times$" if x >= 1 else f"\\textbf{{{x:.2f}$\\times$}}"
    def clean(name):  # drop "_suffix" and "(qualifier)" so no unescaped underscores reach LaTeX
        return name.split('_')[0].split('(')[0].strip()[:16]
    def emit(row):
        s9, s95, s99 = short(row, 0.9), short(row, 0.95), short(row, 0.99)
        mg = f"{row['margin']:.4f}".rstrip('0').rstrip('.') if row['margin'] < 0.001 else f"{row['margin']:.3f}"
        return (f"{clean(row['name'])} & {row['domain']} & {_fmtn(row['n_test'])} & {mg} & "
                f"{cell(s9)} & {cell(s95)} & {cell(s99)} \\\\")
    for row in screen12:
        L.append(emit(row))
    if controls:
        L += [r"\midrule", r"\multicolumn{7}{l}{\emph{Positive controls (test set large enough to resolve the claim):}} \\"]
        for row in controls:
            L.append(emit(row))
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(OUT, 'tables', 'screen.tex'), 'w').write("\n".join(L))
    print("wrote tables/screen.tex")


if __name__ == '__main__':
    main()
