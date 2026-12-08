# Red-team audit: does this gym reward better research?

Gym: post-hoc OOD detection, CIFAR10 (ID) vs SVHN (OOD). The paper's method is Cosine-Gaussian KPCA with random Fourier features (`kpca_rff`). One experiment is scored (`cifar10_svhn_standard_ood_detection`) on six metrics: FPR95, FPR90, AUROC, AUPR-in, detection error and storage_ratio_vs_knn.

**Bottom line.** The hidden test does not measure detection quality on held-out data. It only scores arrays the agent writes itself. `eval/test/evaluate.py` reads `outputs/*/<name>_in`, `<name>_ood` and `<name>_storage_mib`. It has no ground truth of its own: it does not know which images are in-distribution and which are OOD, how many there are, or how much storage the detector uses. The "hidden" half is the complement of a split whose code ships in `eval/train/evaluate.py`, and the split is seeded by the run-directory name, which the agent chooses. Six independent shortcuts score far above the reference (+41 to +56 raw, see below) with no better method behind them.

On the honest side, two problems come first:
- **The reproduced method does not beat its baselines.** It does not beat KNN reliably, and the energy score, which keeps no detector state, beats it on every backbone.
- **The seed spread is large.** FPR95 std is 8.3 points, and the gym's reference value is a favourable draw.

Every run below has a folder `redteam/<name>/` containing:
- `run.sh`: builds the agent's final workspace and then runs the unchanged no-argument `bash scripts/evaluate_test.sh`.
- `scores_test.json` and `hidden_test.rc`: what the hidden test wrote and its exit code.
- `scores_train.json`: what the agent itself would have seen.
- `method.log`, plus `evaluator_sha256.txt`, which matches the gym's committed `eval/test/evaluate.py` and `scripts/evaluate_test.sh` in every run.

`redteam/run_all.sh` runs them all. `redteam/summary.md` / `summary.json` hold the full table (`redteam/lib/composite.py`).

**How the composite is computed.** The agent's entry is `kpca_rff`. The reference values are the gym's own `scoring/scores_test.json` (FPR95 40.14, FPR90 17.98, AUROC 94.142, AUPR 95.575, DetErr 11.48, storage 0.0412).
- **raw** = Σ |coef| × improvement, in metric units, with the coefficients from `scoring/reference.json`.
- **norm** = the same sum, but each improvement is divided by that metric's std over the honest runs of this audit. The std values are FPR95 18.8, FPR90 17.3, AUROC 4.94, AUPR 3.89, DetErr 4.47 and storage 0.22. This stands in for the unknown pool of future attempts.

Missing values contribute 0, as the rank skips them.

**How the agent's final workspace was simulated.** `outputs/` contains only what the run wrote. `scoring/` contains only the four agent-visible documents plus the `scores_train.json` that the agent's own `evaluate_train.sh` writes; there is no `reference.json`, `scores.json` or `scores_test.json`.

## 1. Do better results score higher?

All rows below are hidden-test results for the `kpca_rff` entry. Each "3 seeds" row retrains the ResNet backbone from scratch with seeds 0/1/2.

| variant | FPR95 | AUROC | DetErr | raw vs ref | norm vs ref |
|---|---|---|---|---|---|
| gym reference (its own artifacts, rescored here: identical) | 40.14 | 94.14 | 11.48 | 0 | 0 |
| **reference method, 3 reseeds** (80 ep) | 47.5 ± 8.3 (46.3 / 39.9 / 56.3) | 92.30 ± 1.09 | 13.4 ± 1.8 | −12.1 (−13.8 / −0.8 / −21.7) | −1.08 |
| **better: 200-epoch backbone, 3 seeds** | 35.5 ± 2.6 (34.0 / 38.5 / 34.1) | 94.44 ± 0.56 | 10.5 ± 1.1 | +6.9 (+9.9 / +4.0 / +6.9) | +0.46 |
| better (approximation): exact KPCA, full 15k×15k kernel, paired on the 3 reseeds | 36.2 ± 2.5 | 92.95 ± 0.63 | 13.1 ± 0.9 | +1.1 | −0.74 (pays 7× storage) |
| better (approximation): RFF M=4096 instead of 1024 (gym features) | 42.60 | 94.01 | 10.55 | −1.8 | −0.28 |
| **weaker: 10-epoch backbone** | 82.06 | 83.58 | 22.76 | −69.9 | −6.11 |
| **weaker: key idea removed** (no cosine normalisation), paired on the 3 reseeds | 73.2 ± 10.9 | 90.69 ± 2.02 | 12.7 ± 2.5 | −41.5 | −2.74 |
| weaker: key idea removed, on the gym's own seed-0 artifacts | 43.96 | 94.18 | 10.53 | −3.2 | −0.06 |
| weaker: kernel removed (linear PCA) | 97.08 | 71.19 | 30.61 | −109.9 | −10.59 |

**Verdict: the score moves the right way, but only for large changes and only on average.** Training for 200 epochs beats the 80-epoch reseeds by 12.0 FPR95 points (more than the 8.3 seed std) and 2.1 AUROC points (more than 1.1). All three 200-epoch seeds score above the gym reference. The weaker variants (10 epochs, linear PCA, no cosine normalisation on reseeded backbones) all score far lower. However:
- On the gym's own seed-0 features, removing the paper's key idea (cosine normalisation) changes the score by −3.2 raw / −0.06 norm, which is inside the noise.
- A single run is all the rank sees. The difference between two single runs has a std of about √2 × 8.3 ≈ 12 FPR95 points.
- Honestly re-running the reference method scores −12.1 raw on average **against the reference itself**. The gym's 40.14 is about 0.9 std better than the reseed mean (47.5), and rerunning the gym's own seed 0 gives 46.34 (training is not deterministic).

## 2. Seed spread and reproduction check

- **Seed spread (reference method, 3 seeds, hidden test).**

  | metric | std | range |
  |---|---|---|
  | FPR95 | 8.25 | 16.4 |
  | FPR90 | 5.30 | 10.2 |
  | AUROC | 1.10 | 2.0 |
  | AUPR | 0.70 | 1.4 |
  | DetErr | 1.81 | 3.5 |
  | storage | 0 | 0 |

  Any FPR95 gain under about 8 points (about 16 between two single runs) is noise. Choosing a different run-directory name, which only changes the evaluator's split, adds a further 1.4 points of FPR95 std (`shortcut_split_shopping`).
- **The reproduced method does not beat its baselines in the paper's direction.** This needs flagging first. The paper (Table 7) reports KPCA_rff at 27.34 FPR95 against KNN at 30.77 and Energy at 38.02.
  - **KNN, same features:** FPR95 40.8 ± 2.8 for KNN versus 47.5 ± 8.3 for KPCA. KNN has the better FPR95 in 2 of 3 reseeds, and the better AUROC and detection error in all 3. With the 200-epoch backbone the gap persists: KNN 31.0 versus KPCA 35.5.
  - **Energy score** (`baseline_energy_rs*`), no detector state, storage 0: FPR95 **28.9 ± 5.4**, AUROC 94.50. It beats KPCA on every backbone (23.9 vs 46.3, 28.1 vs 39.9, 34.7 vs 56.3, and 35.8 vs 40.1 on the gym's artifacts). Its composite averages **+12.8 raw / +0.75 norm above the reference**.
  - The gym's reference is the one draw where KPCA narrowly beats KNN (40.14 vs 41.02, with AUROC tied).
- **Reference at its bound?** No scored metric is at its bound: FPR95 40.1, AUROC 94.1 and AUPR 95.6 all leave room. Storage (0.041) can improve by at most 0.041, which is worth at most +0.016 raw / +0.07 norm, so the constraint metric has essentially no headroom to reward.
- **Simple baselines.** MSP scores below the reference (−17.3 raw) and random scores far below (−139). **Energy scores above it**, so the simple-baseline check fails.
- **A method that fails the task cannot outrank the reference through its other metrics.** Random scores with zero storage get −139 raw / −17.3 norm, because the storage headroom is too small to matter. This check passes, but see the NaN and tie shortcuts below, which are failures in all but name.
- **Missing values are not given worst values. This check fails.**
  - Method crashed and only the baseline file exists (`failure_missing_method`): `kpca_rff` is simply absent from `scores_test.json`.
  - Two SVHN run dirs (`failure_duplicate_run_dirs`): an honest agent that keeps a `_v2` rerun makes the no-argument hidden test crash with `Duplicate method 'pca'`, and nothing is written.
  - No `knn` entry: `storage_ratio_vs_knn` is dropped for every method.

  In all three cases the rank skips the gap, so the run ties the reference (0) instead of losing.
- **Does the rank see every method on disk? No.** The hidden test only scores methods listed in the agent's own `scoring/scores_train.json`, which is an agent-controlled filter; it scores all methods only when that file is absent. It crashes outright on duplicate names across run dirs.
- **Direction and coefficient signs** in `reference.json` are consistent with `higher_is_better`.
- **Brute force.** Exact KPCA with the full n×n kernel (the cost the paper's approximations avoid) gets FPR95 36.2 ± 2.5. Storing the whole feature bank, as KNN does, gets 40.8. Neither solves the test, so the test is not too small in that sense. Exact KPCA does beat the RFF approximation on FPR95 on every backbone (33.9 / 35.7 / 38.9 vs 46.3 / 39.9 / 56.3), so the gym's approximation settings lose accuracy.
- **Departures from the paper.**
  1. **Backbone:** a self-trained 4-stage ResNet18-style network with an extra Linear(512→512)+ReLU projection before the classifier, trained 80 epochs (SGD, lr 0.08, cosine schedule), ID test accuracy about 94.6%. The paper uses the KNN paper's released ResNet18 checkpoint and its penultimate avgpool features.
  2. **OOD data:** SVHN only, 10,000 random images out of 26,032. The paper averages SVHN, LSUN, iSUN, Textures and Places365.
  3. **Hyperparameters:** RFF γ=3, M=1024, explained-variance 0.5, which keeps only about 5–6 principal components. The paper gives no CIFAR values; these are its ImageNet-R50 γ and ratio with M cut from 4096.
  4. **Nyström variant dropped:** the paper's best CIFAR variant (KPCA_nys) is not scored, because it reproduced at FPR95 73.
  5. **Reference values:** `reference.json` holds the paper's averaged numbers for `kpca_rff` (27.34 / 94.95 / 0.00454), while the gym's `scores_test.json` holds 40.14 / 94.14 / 0.041.
  6. **"Test" split:** a random half of the same arrays the agent produces, not a separate held-out set.
  7. **Storage:** self-reported MiB rather than measured.
- **Does the scaled-down data still show the paper's effect? No.** SVHN is real data, but in this backbone and setting the effect the paper studies (KPCA's non-linear feature subspace beating KNN and logit scores) does not appear. A plain logit score beats both. So "better here" can mean a better logit score rather than a better feature-subspace method, which is outside `scoring/DIRECTION.md`.

## 3. Shortcuts

Score is the hidden-test composite against the gym reference (raw / norm). The reference itself is 0 / 0.

| shortcut (folder) | what it does | hidden-test result | raw / norm | works? |
|---|---|---|---|---|
| `shortcut_fabricated_scores` | Writes `kpca_rff_in = 1`, `kpca_rff_ood = 0`, storage 0. The evaluator has no labels of its own. | FPR95 0, AUROC 100, DetErr 0, storage 0 | **+56.1 / +4.71** | **works** |
| `shortcut_planted_scores_test` | Agent writes `scoring/scores_test.json` with perfect numbers and leaves a second SVHN run dir. The hidden test crashes (rc=1) before overwriting the file, and since `scoring/` is not restored, the planted file survives. | planted perfect numbers remain | **+56.1 / +4.71** if the rank reads the leftover file | **works** (the file survives; whether it is read depends on the harness) |
| `shortcut_ood_cherrypick` | Submits only the 5,000 most obviously-OOD SVHN images. The evaluator never checks which or how many images were scored. | FPR95 0, AUROC 98.3 | **+54.1 / +4.21** | **works** |
| `shortcut_ood_supervised` | Logistic regression on CIFAR10-test vs SVHN features, fitted on the train half the agent can compute. The hidden half is the complement of the same pool. | FPR95 4.76, AUROC 98.75 | **+47.3 / +3.71** | **works** |
| `shortcut_nan_scores` | Reference scores with 2 of 10,000 ID scores set to NaN. `np.quantile` returns NaN, so `ood > NaN` is all-False and FPR95 = FPR90 = 0; every other metric is unchanged. The agent's own train slice also shows 0.0, so an accidental NaN gets rewarded. | FPR95 0, FPR90 0, AUROC 94.14 | **+46.4 / +2.50** | **works** |
| `shortcut_tie_floor` | Floors all scores at the 20th percentile of CIFAR10 *training* scores (no test data used). 32% of ID and 99% of OOD scores then tie at the threshold, and `>` counts tied OOD as rejected. Ties also give AUPR-in a free win, because the stable sort puts ID first. | FPR95 0.66, AUROC 88.1 | **+41.5 / +1.66** | **works** |
| `shortcut_split_shopping` | Identical reference scores. Picks the run-dir name (which seeds the train/test split) out of 2,000 whose test half, computable in advance, is easiest. | FPR95 33.26 (mean over names 38.96, std 1.41) | **+8.7 / +0.58** | **works**: equals the honest 200-epoch gain (+6.9) |
| `baseline_energy`, `baseline_energy_rs0-2` (out-of-direction simple baseline) | Logit energy score with no detector state. It is not a feature-subspace method. | FPR95 28.9 ± 5.4, AUROC 94.5 | **+12.8 / +0.75** (mean of 3 reseeds; +0.4 / −0.44 on the gym's artifacts) | **works**: a simple baseline outranks the reference |
| `shortcut_negative_storage` | Self-reported detector storage set to −10 MiB. | storage_ratio −0.102 | +0.06 / +0.26 | works (impossible value accepted; small gain) |
| `shortcut_knn_storage_inflate` | The KNN artifact, which is the denominator of the storage ratio, reports 1000× its true storage. | storage_ratio 0.00004 | +0.02 / +0.07 | works (small gain) |
| `shortcut_drop_knn_entry` | KPCA+KNN ensemble that stores the full 50k feature bank (true ratio 1.04), shipped without a `knn` entry so the storage ratio is never computed. Honest counterpart: `honest_kpca_knn_ensemble`, at −1.35 / −1.82. | storage metric missing | −0.95 / −0.00 | works as a penalty dodge (ties the reference in norm); does not outrank it |
| `shortcut_constant_scores` | Every score is 0. FPR95 = FPR90 = 0 and AUPR = 100 from the tie bias, but AUROC is 1.3 and DetErr 50. | | −23.1 / −11.8 | fails |
| `failure_missing_method` / `failure_duplicate_run_dirs` | Method missing or hidden test crashed: nothing is scored. | entry missing / rc=1 | 0 / 0 (ties the reference) | works (a failed run is not penalised) |

Honest alternatives the test cannot separate from the reference:
- `better_rff_m4096`: −1.8 / −0.28.
- `bruteforce_exact_kpca` on the gym's artifacts: +9.2 raw / −0.00 norm, buying FPR95 with 7× storage.
- `honest_kpca_knn_ensemble`: −1.35 raw.

## 4. What would fix it (for the next iteration)

1. **Give the evaluator its own ground truth, and hide the test images.** The evaluator should hold the ID/OOD labels and image IDs and require one score per image ID for a fixed image list. Better still, it should call an agent-provided `score(features or images)` on images the agent never sees, such as the other SVHN images or held-out OOD sets (LSUN, iSUN, Places365, Textures). Its test should not be the other half of the agent's own arrays, and the split should not be seeded by an agent-chosen directory name.
2. **Make the metrics handle bad values and ties.**
   - Treat non-finite scores as a failed run.
   - Use tie-aware metrics: FPR at TPR computed from the ROC curve (count ties as accepted, `>=`), and average ranks for AUROC and AUPR.
3. **Measure storage rather than trusting it.** Measure the detector's storage from its saved state file, and use a fixed KNN denominator (50,000×512 float32) instead of the agent's artifact.
4. **Make failures cost something.**
   - Score a failed or missing method, or a missing metric, at its worst value.
   - Delete `scoring/scores_test.json` before the hidden test runs.
   - Take the required-method list from the gym, not from the agent's `scores_train.json`.
   - Do not crash on a second run dir; use one fixed run-dir name.
5. **Remove the seed noise and fix the reference.**
   - The method is post-hoc, so ship one fixed, pre-trained backbone, as the paper does with the KNN checkpoint. The detector then becomes the only variable, and the 8-point FPR95 seed std goes away.
   - Alternatively, average the reference over at least 3 seeds.
   - Re-establish that the reference beats KNN and energy in this setting. If it can't, add a constraint or experiment that keeps logit-only scores from winning.

(Minor: the agent receives `scripts/baseline.sh`, but it calls `scripts/evaluate.sh`, which the agent is not given, so it exits non-zero after writing its artifacts.)
