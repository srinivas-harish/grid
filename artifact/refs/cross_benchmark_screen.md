# Cross-benchmark AUROC screen data (verified 2026-07-26; every scalar primary-sourced)
# columns: id, name, domain, n_test, n_pos, n_neg, best, second, margin, source, caveat
molhiv    | OGB ogbg-molhiv       | molecular | 4113 | 130 | 3983 | 0.8476 | 0.8475 | 0.0001 | ogb.stanford.edu leaderboard | -
chexpert  | CheXpert (Atelectasis)| imaging   | 500  | 153 | 347  | 0.930  | 0.930  | 0.001  | stanfordmlgroup CheXpert LB  | mean-over-5-conditions; using Atelectasis condition
camelyon16| CAMELYON16            | histopath | 129  | 49  | 80   | 0.9935 | 0.9763 | 0.0172 | camelyon16 grand-challenge   | -
mimic_ihm | MIMIC-III IHM         | clinical  | 3236 | 428 | 2808 | 0.8629 | 0.8571 | 0.0058 | Harutyunyan 2019 arXiv1703.07771 | n_pos from stated 13.23%; authors: "most differences not significant... small test set"
isic2017  | ISIC 2017 (melanoma)  | imaging   | 600  | 117 | 483  | 0.911  | 0.910  | 0.001  | Codella 2017 arXiv1710.05006 | mean-over-2-tasks; using melanoma
herg      | TDC hERG              | molecular | 132  | 97  | 35   | 0.880  | 0.875  | 0.005  | tdcommons.ai admet_group     | -
ames      | TDC Ames              | molecular | 1457 | 870 | 587  | 0.871  | 0.870  | 0.001  | tdcommons.ai admet_group     | -
bbb       | TDC BBB_Martins       | molecular | 406  | 328 | 78   | 0.924  | 0.920  | 0.004  | tdcommons.ai admet_group     | -
dili      | TDC DILI              | molecular | 96   | 50  | 46   | 0.956  | 0.925  | 0.031  | tdcommons.ai admet_group     | largest margin in screen
pgp       | TDC Pgp_Broccatelli   | molecular | 245  | 124 | 121  | 0.938  | 0.935  | 0.003  | tdcommons.ai admet_group     | -
bioav     | TDC Bioavailability_Ma| molecular | 128  | 97  | 31   | 0.942  | 0.938  | 0.004  | tdcommons.ai admet_group     | -
hia       | TDC HIA_Hou           | molecular | 117  | 90  | 27   | 0.993  | 0.990  | 0.003  | tdcommons.ai admet_group     | -
criteo    | Criteo (CTR)          | recsys    | 8400000 | 2184000 | 6216000 | 0.814 | 0.813 | 0.001 | BARS/FuxiCTR openbenchmark.github.io/BARS | positive control; 0.001 is the field's stated significance convention; ~26% click rate
higgs     | HIGGS (deep vs shallow)| physics   | 500000 | 265000 | 235000 | 0.840 | 0.786 | 0.0535 | UCI HIGGS; Baldi 2014 arXiv1402.4735 | positive control; deep MLP vs shallow MLP, 5 families x 3 seeds trained here
