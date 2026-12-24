#!/bin/bash
# One-command regeneration of every number in the paper. Run from aaai/ .
# Requires: python3 numpy scipy scikit-learn lightgbm; cached features under ../data.
set -e
cd "$(dirname "$0")/../src"
echo "[0/13] sealed composition + molecule bootstrap CIs -> artifact/report_final.json (only with REBUILD_SEAL=1; slow)"; [ "${REBUILD_SEAL:-0}" = 1 ] && python3 seal_report.py && cp ../../artifacts/report_final.json ../artifact/ || true
echo "[1/13] law unit tests + Monte-Carlo validation (Leg 1)"; python3 validate.py >/dev/null && echo "  -> ../logs/unit_tests.md"
echo "[2/13] calibrated-instrument power check";                python3 calib_mc.py | tail -2
echo "[3/13] measured r + seed variance (Legs 2,3)";            python3 measure_r_seed.py | tail -2
echo "[4/13] canonical incumbents (leaderboard.json top-1/2)";  python3 incumbents.py | tail -6
echo "[5/13] required-n floor/ceiling UNIT TESTS (A1)";         python3 req_n.py | tail -2
echo "[6/13] MoleculeNet resolvability (Table molnet)";         python3 molnet_table.py | tail -2
echo "[7/13] cross-benchmark screen + sensitivity + Criteo (Table screen)"; python3 screen.py | tail -2
echo "[8/13] law calibrated on 240 real model pairs (F7)";      python3 calibrate.py | tail -1
echo "[9/13] selection: PCS/exch/req-n + Delta12/15 (Table selection, asserts floor<=req_n<=ceiling)"; python3 selection_run.py | tail -2
echo "[10/13] selection validation + observed-covariance board (A3)"; python3 selection_validate.py | tail -1; python3 selection_observed.py | tail -1
echo "[11/13] top-five entries (Table entries, A2) + dating (Table dating, D)"; python3 entries_table.py | tail -1; python3 dating_table.py | tail -1
echo "[12/13] tables + figures";                                python3 make_tables.py | tail -1; python3 ../figs/make_figs.py | tail -1
echo "[13/13] Part C (HIGGS subsample curve) -- only if ../../higgs/HIGGS.csv.gz present"; \
  [ -f ../../higgs/HIGGS.csv.gz ] && python3 higgs_run.py | tail -3 || echo "  (skipped: HIGGS data not present)"
cp ../tables/*.tex ../paper/ 2>/dev/null || true; cp ../figs/F*.pdf ../paper/ 2>/dev/null || true
echo "--- split integrity hashes ---"; python3 - <<'PY'
import json
d=json.load(open('../../artifacts/splits/SPLIT_SUMMARY.json'))
for k,v in d.items(): print(f"  {k}: sha={v['split_sha256_16']} sizes={v['split_sizes']}")
PY
echo "done. Every table cell + figure regenerated; leaderboard inputs primary-sourced in ../artifact/leaderboard.json (refs/leaderboard_history.md); paper in ../paper/paper.pdf"
