# How Fine Is the Grid? Model Improvements Below the Resolution of Their Test Sets

**Srinivas Harish**, New York University

Accepted to the main conference of AAAI-27, the 41st AAAI Conference on Artificial Intelligence.

This repository holds the paper (`main.pdf`), its supplementary material (`supplement.pdf`, cited in the paper by section), and the code and result files behind both.

## The paper in brief

Most choices between two models are made from a score difference measured on a fixed test set, and these differences are cited, ranked, and built upon. The paper asks the question that comes before which model wins. Can the benchmark resolve the difference at all?

A fixed test set can only tell two models apart if their score difference is larger than the noise in the test set itself. For AUROC we compute the smallest difference a test set can resolve, from its numbers of positives and negatives, the AUROC level and how correlated the two models' errors are. Inverting the formula gives the number of test items a target difference needs. The prediction agrees with measured error correlations, seed variance and the rate at which pairs of models swap order under resampling, on test sets of 143 to 10 million examples.

Applied to published results, every gap between the two best models on the MoleculeNet classification tasks (at most 0.013 AUROC) is below the resolution of its test set, and so are the top-two gaps on 10 of 12 further AUROC test sets in 4 domains. Among the 5 leading entries on a task, the top score belongs to the best model with probability as low as 0.27.

## Regenerating the numbers

```
cd artifact
python3 cr_build_numbers.py ../NUMBERS.tsv
```

This runs each `cr_*.py` script on the stored result files, with no training, and writes `NUMBERS.tsv`. Each row gives a number from the paper, what it means, the file and key it comes from, and the script that computes it. The full output of each script is in `artifact/cr_out/`. `python3 artifact/make_supp_figs.py OUTDIR` redraws Figures S1 to S3 of the supplement from the same files. You need Python 3 with numpy, scipy, scikit-learn and matplotlib.

## What is here

- `src/` has the resolution formulas (`law.py` for the paired minimum detectable difference and the required test size, `selection.py` for the probability of correct selection), the measurement of error correlations and seed variance (`measure_r_seed.py`, `gnn_train.py`), the calibration of predicted against observed ranking reversals (`calibrate.py`, `calib_mc.py`), and the scripts that build the MoleculeNet tables (`seal.py`, `seal_report.py`, `incumbents.py`, `molnet_table.py`, `make_tables.py`, `entries_table.py`, `dating_table.py`) and the cross-domain table (`screen.py`).
- `artifact/` has the result files. These include the published leaderboard entries with their sources (`leaderboard.json`), per-molecule test predictions (`predictions/`, `predictions_deep/`), measured correlations, calibration rows and the HIGGS runs. `followup/` holds the runs on recent pretrained models, scaffold-fold pooling and HIGGS at 10^7 events, with their code in `followup/code/`.
- `NUMBERS.tsv` is the output of the command above.

The data are public. They are the MoleculeNet tasks on the OGB scaffold split, the TDC ADMET tasks, and the HIGGS dataset from the UCI Machine Learning Repository.

## Citation

```bibtex
@inproceedings{harish2027grid,
  title     = {How Fine Is the Grid? Model Improvements Below the Resolution of Their Test Sets},
  author    = {Harish, Srinivas},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {41},
  year      = {2027}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The paper and supplement are published by AAAI under CC-BY.
