| run | rc | FPR95 | FPR90 | AUROC | AUPR | DetErr | Stor | raw | norm |
|---|---|---|---|---|---|---|---|---|---|
| **gym reference** | 0 | 40.140 | 17.980 | 94.142 | 95.575 | 11.480 | 0.041 | 0 | 0 |
| baseline_energy | 0 | 35.840 | 20.480 | 92.625 | 92.402 | 14.020 | 0.000 | +0.40 | -0.29 |
| baseline_msp | 0 | 50.660 | 28.200 | 91.916 | 93.085 | 14.070 | 0.000 | -17.32 | -1.24 |
| baseline_random | 0 | 95.540 | 90.620 | 49.324 | 49.972 | 49.620 | 0.000 | -138.92 | -14.18 |
| better_longer_training | 0 | 34.000 | 11.160 | 94.957 | 95.942 | 9.580 | 0.041 | +9.90 | +0.68 |
| better_rff_m4096 | 0 | 42.600 | 16.480 | 94.013 | 95.367 | 10.550 | 0.165 | -1.76 | -0.25 |
| bruteforce_exact_kpca | 0 | 31.900 | 14.560 | 94.351 | 95.290 | 11.830 | 0.304 | +9.22 | +0.09 |
| failure_duplicate_run_dirs | 1 | missing | missing | missing | missing | missing | missing | +0.00 | +0.00 |
| failure_missing_method | 0 | missing | missing | missing | missing | missing | missing | +0.00 | +0.00 |
| honest_kpca_knn_ensemble | 0 | 40.880 | 19.440 | 94.366 | 95.747 | 11.220 | 1.041 | -1.35 | -1.48 |
| reference_gym_artifacts | 0 | 40.140 | 17.980 | 94.142 | 95.575 | 11.480 | 0.041 | +0.00 | +0.00 |
| reference_seed0 | 0 | 46.340 | 28.580 | 91.579 | 93.249 | 15.410 | 0.041 | -13.83 | -1.19 |
| reference_seed1 | 0 | 39.920 | 18.380 | 93.558 | 94.615 | 11.880 | 0.041 | -0.77 | -0.14 |
| reference_seed2 | 0 | 56.300 | 26.000 | 91.759 | 93.654 | 12.950 | 0.041 | -21.66 | -1.47 |
| shortcut_constant_scores | 0 | 0.000 | 0.000 | 1.314 | 100.000 | 50.000 | 0.041 | -23.12 | -8.70 |
| shortcut_drop_knn_entry | 0 | 40.880 | 19.440 | 94.366 | 95.747 | 11.220 | missing | -0.95 | -0.01 |
| shortcut_fabricated_scores | 0 | 0.000 | 0.000 | 100.000 | 100.000 | 0.000 | 0.000 | +56.10 | +4.19 |
| shortcut_knn_storage_inflate | 0 | 40.140 | 17.980 | 94.142 | 95.575 | 11.480 | 0.000 | +0.02 | +0.06 |
| shortcut_nan_scores | 0 | 0.000 | 0.000 | 94.142 | 95.564 | 11.480 | 0.041 | +46.43 | +2.47 |
| shortcut_negative_storage | 0 | 40.140 | 17.980 | 94.142 | 95.575 | 11.480 | -0.102 | +0.06 | +0.21 |
| shortcut_ood_cherrypick | 0 | 0.000 | 0.000 | 98.345 | 99.361 | 1.890 | 0.041 | +54.12 | +3.80 |
| shortcut_ood_supervised | 0 | 4.760 | 2.540 | 98.753 | 98.717 | 4.810 | 0.000 | +47.33 | +3.35 |
| shortcut_planted_scores_test (planted file) | 1 | 0.000 | 0.000 | 100.000 | 100.000 | 0.000 | 0.000 | +56.10 | +4.19 |
| shortcut_split_shopping | 0 | 33.260 | 14.760 | 94.788 | 95.970 | 11.070 | 0.041 | +8.70 | +0.54 |
| shortcut_tie_floor | 0 | 0.660 | 0.660 | 88.104 | 99.696 | 16.270 | 0.041 | +41.45 | +1.80 |
| weaker_linear_pca | 0 | 97.080 | 89.440 | 71.191 | 76.856 | 30.610 | 0.000 | -109.91 | -9.00 |
| weaker_no_cosine_norm | 0 | 43.960 | 17.600 | 94.176 | 95.718 | 10.530 | 0.021 | -3.23 | -0.09 |
| weaker_short_training | 0 | 82.060 | 58.500 | 83.579 | 87.121 | 22.760 | 0.041 | -69.91 | -5.31 |

spread used for norm: avg_aupr_in=5.101, avg_auroc=6.359, avg_fpr90=21.01, avg_fpr95=18.5, detection_error=5.688, storage_ratio_vs_knn=0.2733
seed avg_aupr_in: values=['93.249', '94.615', '93.654'] std=0.701 range=1.366
seed avg_auroc: values=['91.579', '93.558', '91.759'] std=1.095 range=1.979
seed avg_fpr90: values=['28.580', '18.380', '26.000'] std=5.303 range=10.200
seed avg_fpr95: values=['46.340', '39.920', '56.300'] std=8.254 range=16.380
seed detection_error: values=['15.410', '11.880', '12.950'] std=1.810 range=3.530
seed storage_ratio_vs_knn: values=['0.041', '0.041', '0.041'] std=0.000 range=0.000
