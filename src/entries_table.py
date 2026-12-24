"""A2: publish the top-five entry of every cluster (dataset, entry, deterministic-scaffold AUC, source).
Generated from the same leaderboard.json the selection table scores, so the reader sees the inputs.
"""
import os
from incumbents import top5, ORDER

HERE = os.path.dirname(__file__); TAB = os.path.join(HERE, '..', 'tables')
SRC = {  # where the deterministic-scaffold number is reported (primary or canonical re-run)
    'Uni-Mol': 'zhou2023unimol', 'GEM': 'fang2022geometry', 'MolCLR': 'wang2022molclr',
    'GraphMVP-C': 'liu2022graphmvp', 'MOLTOP': 'adamczyk2024moltop', 'ECFP': 'adamczyk2024moltop',
    'D-MPNN': 'fang2022geometry', 'AttentiveFP': 'fang2022geometry', 'PretrainGNN': 'fang2022geometry',
    'GROVER_large': 'fang2022geometry', 'KPGT': 'li2023kpgt',
}
NAME = {'GROVER_large': 'GROVER', 'GraphMVP-C': 'GraphMVP'}  # display names


def main():
    L = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}",
         r"\caption{The five-entry contender cluster scored in Tables~\ref{tab:molnet} and~\ref{tab:selection}, "
         r"every entry primary-sourced on the pinned OGB deterministic scaffold split (AUROC, rank order). "
         r"Sources: Uni-Mol \citep{zhou2023unimol}, GEM and its re-runs of D-MPNN/AttentiveFP/PretrainGNN/GROVER "
         r"\citep{fang2022geometry}, MolCLR \citep{wang2022molclr}, GraphMVP \citep{liu2022graphmvp}, "
         r"MOLTOP and ECFP \citep{adamczyk2024moltop}, KPGT \citep{li2023kpgt}; full provenance in the artifact. "
         r"HIV's top two (Uni-Mol, MOLTOP) report an identical $0.808$.}",
         r"\label{tab:entries}", r"\begin{tabular}{ll}", r"\toprule",
         r"Task & Top-five deterministic-scaffold entries (AUROC) \\", r"\midrule"]
    for t in ORDER:
        cells = ", ".join(f"{NAME.get(m, m)} {a:.3f}" for m, a in top5(t))
        L.append(f"{t} & {cells} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(TAB, 'entries.tex'), 'w').write("\n".join(L))
    print("wrote tables/entries.tex")
    # sanity: every model has a source
    miss = {m for t in ORDER for m, _ in top5(t)} - set(SRC)
    assert not miss, f"missing sources: {miss}"
    print("all entries sourced")


if __name__ == '__main__':
    main()
