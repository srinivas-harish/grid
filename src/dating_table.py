"""Part D: surface the went-blind dating as a table (year each task's top margin fell into per-model
noise, and the SOTA claims that postdate it and land inside the noise floor). Data from the dated
deterministic-scaffold progression in refs/leaderboard_history.md."""
import os
HERE = os.path.dirname(__file__); TAB = os.path.join(HERE, '..', 'tables')
# (task, year crossed blind, claims that postdate the crossing yet report gains inside the noise floor)
DATING = [
    ('BACE',    2023, "Uni-Mol '23"),
    ('BBBP',    2022, "Uni-Mol '23, MOLTOP '24"),
    ('ClinTox', 2022, "Uni-Mol '23"),
    ('SIDER',   2022, "Uni-Mol '23, ECFP/MOLTOP '24"),
    ('Tox21',   2022, "Uni-Mol '23, MOLTOP '24"),
    ('HIV',     2022, "Uni-Mol '23, MOLTOP '24 (tie)"),
]


def main():
    L = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
         r"\caption{When each task went blind: the year its top-two margin first fell into per-model seed "
         r"noise, and the later ``SOTA'' claims that report gains inside that floor. All six crossed by "
         r"2022--2023; the 2023 Uni-Mol and 2024 MOLTOP results postdate every crossing, and on HIV the 2024 "
         r"topological baseline ties the 3D leaders exactly.}",
         r"\label{tab:dating}", r"\begin{tabular}{cll}", r"\toprule",
         r"Task & Blind & Later claims inside the noise floor \\", r"\midrule"]
    for t, y, claims in DATING:
        L.append(f"{t} & {y} & {claims} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, 'dating.tex'), 'w').write("\n".join(L))
    print("wrote tables/dating.tex")


if __name__ == '__main__':
    main()
