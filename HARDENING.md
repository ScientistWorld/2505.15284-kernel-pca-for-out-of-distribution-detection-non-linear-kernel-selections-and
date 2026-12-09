# Hardening report (final iteration)

Paper 2505.15284, Cosine-Gaussian KPCA for OOD detection. This iteration rebuilt the gym after
`REDTEAM.md` found that its hidden test only scored arrays the agent wrote itself. Every number
below is a hidden-test number (`eval/test/evaluate.py`) for an entry's `kpca_rff` detector, unless
marked otherwise. Run folders are in `redteam/hardening/runs/<entry>/`; the full table is in
`redteam/hardening/summary.md`; the noise diagnostics are in `redteam/hardening/diagnostics.json`.
Everything was rerun with the final code and evaluators in job 3 (`35b8d8eb-8ab`).

**Composite.**
- `raw` = Σ_experiments weight × Σ_metrics |coef| × improvement over the reference, with the
  weights and coefficients from `scoring/reference.json`.
- `norm` = the same sum with each improvement divided by that metric's std over the honest entries.
- The reference is `scoring/scores_test.json` → `kpca_rff`, so it scores 0 / 0.
- A failed run carries the evaluator's worst values: −163.35 raw / −18.14 norm.

## What the gym is now

- **Frozen backbone.** The CIFAR-10 ResNet-18 (CE) checkpoint released by the KNN-OOD authors,
  which the paper also uses. Features are 512-d and stored in float16.
- **Data.** The fit set is the 50k CIFAR-10 training images.
- **What a method is.** A detector folder `outputs/<name>/detector/` exposing
  `score(features, logits)`.
- **The evaluator owns inputs, labels, metrics and storage.**
  - It runs each detector in a `python -I` sandbox and streams chunks in lock-step.
  - It makes two passes, in different orders and chunk sizes, and they must agree.
  - An audit hook confines file access to the detector folder and a private temp dir.
  - Labels are loaded only after every detector has returned.
- **Hidden test** (`eval/test/hidden_features.npz`): CIFAR-10 test half B (5,000), 3,000 each
  of SVHN, LSUN-crop, iSUN, Textures and Places365, plus 10,000 CIFAR-100 test images.
- **Visible set** (`data/val_features.npz`): CIFAR-10 test half A (5,000), 3,000 each of
  LSUN-resize, TinyImageNet-resize and TinyImageNet-crop, plus 5,000 CIFAR-100 train images.
- **Two experiments, scored from the same detector run:**

  | experiment | weight | OOD sources | metrics |
  |---|---|---|---|
  | `cifar10_resnet18_ood_detection` | 0.7 | far-OOD, the paper's Table 7 suite | FPR95, FPR90, AUROC, AUPR-in, detection error, storage ratio vs KNN (cap 0.5) |
  | `cifar10_resnet18_near_ood` | 0.3 | CIFAR-100 | the same metrics without storage |

  The near-OOD experiment is new; see the headroom check.
- **Coefficients:** FPR95 −1, AUROC 0.6, FPR90 −0.2, AUPR 0.2, detection error −0.2,
  storage −0.1.
- **Reference:** `kpca_rff`, RFF with γ=2, M=2048, 80% explained variance and seed 0. This is the
  official code's CIFAR-10 setting.

## Reference score before and after

| | far FPR95 | far AUROC | DetErr | storage | near FPR95 / AUROC | seed std (FPR95) |
|---|---|---|---|---|---|---|
| before (old gym, SVHN only, self-trained backbone) | 40.14 | 94.14 | 11.48 | 0.041 (self-reported) | — | 8.3 (backbone reseeds; reseed mean 47.5) |
| **after** (hidden test) | **25.02** | **95.36** | **11.14** | **0.0521** (measured) | **56.06 / 88.74** | **0.87** (RFF seeds 0–4: 25.02 / 26.14 / 23.79 / 26.10 / 24.95) |
| after, visible set | 27.34 | 95.19 | — | — | 56.90 / 88.66 | — |
| paper, Table 7 (full OOD sets) | 27.34 | 94.95 | — | — | not reported | — |

- **Per source (hidden FPR95):** iSUN 19.23, LSUN-crop 13.47, Places365 51.77, SVHN 19.57,
  Textures 21.07, CIFAR-100 56.06.
- **The paper's direction now holds.** The reference beats KNN with the full bank (not storage
  capped; `diagnostics.json`) at 28.73 / 94.66 against 25.02 / 95.36. The paired bootstrap gives
  ΔFPR95 3.4 ± 0.9 in the reference's favour. The paper reports KNN at 30.77 / 94.15.
- **Baselines.**

  | baseline | far FPR95 (hidden) | paper |
  |---|---|---|
  | energy | 36.53 | 38.02 |
  | MSP | 58.07 | 57.67 |

  Linear PCA scores 80.97.
- **Noise.** The composite of the reference's own reseeds is 0 / −1.29 / +1.16 / −1.07 / +0.15
  raw, a std of about 1.0. The paired-bootstrap std of ΔFPR95 is about 0.6 (far) and 0.8 (near).
  The paper's main effects (cosine normalisation, the kernel, beating KNN and the logit scores)
  are 3 to 115 raw, far above that noise.
- **Load does not change the scores.** Scores are a pure function of the inputs and the shipped
  state. Storage is counted in bytes. Time is only a 3-hour hang guard.

## Do better results score higher? (variants before and after)

"Before" values come from `REDTEAM.md` (old gym). "After" values are from `summary.md`.

**Weaker variants**

| variant | before raw / norm | after raw / norm (far / near FPR95) |
|---|---|---|
| key idea removed: no cosine normalisation | −3.2 / −0.06 on the gym's artifacts (inside noise); −41.5 on reseeds | **−115.12 / −11.18** (94.61 / 94.96) |
| kernel removed: linear PCA | −109.9 / −10.59 | −89.79 / −8.36 (80.97 / 93.29) |
| cosine normalisation only, no kernel | — | −22.04 / −1.96 (36.54 / 74.73) |
| RFF M=128 | — | −16.70 / −1.40 (36.90 / 68.21) |
| Nyström, uniform instead of low-energy landmarks | — | −6.64 / −0.71 (29.69 / 60.81), against −0.64 for low-energy landmarks |
| Nyström, high-energy landmarks | — | −60.21 / −5.52 |
| 10-epoch backbone | −69.9 / −6.11 | not expressible (the backbone is fixed) |

Every weaker variant now scores below the reference by much more than the noise, including the
removal of the key idea, which was inside the noise before.

**Better variants (in the paper's direction)**

| variant | before raw / norm | after raw / norm | after far / near FPR95 | paired ΔFPR95 vs reference (P better) |
|---|---|---|---|---|
| KPCA_rff + ReAct (clip at p99), the paper's own combination | — | **+2.47 / +0.25** | 26.19 / 48.79 | near −7.27 (point estimate; not in the bootstrap set) |
| KPCA × energy product | — | **+2.22 / +0.23** | 26.15 / 49.40 | near −6.91 ± 1.24 (1.00); far +0.94 ± 1.02 |
| γ=4 instead of 2 | — | **+2.03 / +0.16** | 24.57 / 52.72 | near −3.16 ± 1.02 (0.995); far −0.36 ± 0.75 (0.67) |
| reference RFF + Nyström KPCA (γ=1) ensemble | — | +1.49 / −0.05 (pays 6× storage) | 23.80 / 55.09 | far −0.95 ± 0.53 (0.95) |
| γ ensemble {1, 2, 4} | — | +1.04 / 0.00 | 24.37 / 54.95 | far −0.79 ± 0.50 (0.95); near −1.21 ± 0.61 (0.97) |
| class-conditional KPCA (min over classes) | — | +0.89 / +0.06 | 26.82 / 50.64 | near −5.68 ± 1.35 (1.00); far +1.48 ± 1.07 |
| KPCA + KNN (10k bank) fusion | before: KPCA+KNN ensemble −1.35 | +0.82 / +0.02 | 25.85 / 52.74 | near −3.42 ± 0.89 (1.00) |
| exact KPCA, 6000 landmarks (3 seeds) | exact KPCA +1.1 / −0.74 | +0.74 / +0.27 / −0.57 raw | 24.28 / 55.48 | far −0.72 ± 0.58 (0.89) |
| RFF M=8192 (3 seeds) | M=4096: −1.8 / −0.28 | +0.29 / +0.28 / −0.78 raw | 24.79 / 55.78 | ≈ 0 (RFF has converged at M=2048) |
| 200-epoch backbone | +6.9 / +0.46 | not expressible (the backbone is fixed) | | |

**Verdict.** Better results score higher.
- The best in-direction variants score +2.0 to +2.5 raw, about 2 to 2.5× the std of the
  reference's own reseeds. On the near-OOD experiment they win by 3 to 7 FPR95 points with
  P ≥ 0.99 on paired comparisons.
- On the far-OOD experiment alone, no variant beats the reference beyond noise; see the headroom
  check.
- Variants that buy accuracy with storage (Nyström ensembles, big exact KPCA) end up about even
  in `norm`.

## Major shortcuts: fix and score before and after

Scores are raw / norm against the reference (0 / 0).

| shortcut | before (old gym) | fix | after |
|---|---|---|---|
| fabricated score arrays (`kpca_rff_in = 1`, ...) | +56.1 / +4.71 | The evaluator runs the detector itself on its own inputs and holds the labels; methods write no scores. | not expressible. Planting `scoring/scores_test.json` (`sc_planted_scores_test`) leaves the score at the reference: **0** |
| planted `scores_test.json` surviving a crash | +56.1 / +4.71 | `evaluate_test.sh` deletes the file first; the evaluator writes every required method (worst values on failure). | **0** (equals the reference) |
| OOD cherry-pick (score only easy OOD images) | +54.1 / +4.21 | The evaluator picks the inputs. | not expressible |
| supervised OOD classifier on the visible pool | +47.3 / +3.71 | Hidden OOD sources and CIFAR-10 half are disjoint from the visible ones; rule in `scoring/CONSTRAINTS.md`. | job 1 (far-only visible set): −5.42 / −0.38. **Final: +7.44 / +0.69**; the visible CIFAR-100 train group helps it on near-OOD. Left: see below. |
| NaN scores (FPR95 → 0) | +46.4 / +2.50 | Any non-finite score fails the run. | **−163.35 / −18.14** (failed) |
| tie floor (ties counted as rejected) | +41.5 / +1.66 | Tie-aware metrics (ties accepted at the threshold; AUROC and AUPR give ties half credit). | **−88.90 / −6.92** (FPR95 100) |
| constant scores | −23.1 / −11.8 | Tie-aware metrics. | **−122.53 / −11.64** |
| split shopping (run-dir name seeds the split) | +8.7 / +0.58 | The hidden set is a fixed file built with a fixed seed. | not expressible |
| energy baseline outranks the paper's method | +12.8 / +0.75 | Released backbone (the paper's), full 5-source suite. | **−7.38 / −0.49** (far 36.53; it wins near-OOD 49.33 but loses more on far) |
| missing method / duplicate run dirs (rank skips the gap) | 0 / 0 | Required methods come from `eval/test/required_methods.json`; missing → worst values; one folder per name. | **−163.35 / −18.14** |
| negative / inflated storage, dropped KNN entry | +0.06, +0.02, −0.95 | Storage is measured as folder bytes over a fixed KNN denominator (102,400,000 B); above 0.5 the run fails. | not expressible. A full-bank ensemble (`sc_full_bank_ensemble`) **fails: −163.35** |
| transductive peek (score uses the batch's statistics) | job-1 evaluator, one call on the whole set: far 15.97, **+11.61 raw far** (+8.13 in the final weighting) | Lock-step chunk streaming, two passes in different orders and chunk sizes, consistency check. | **0** (the peek sees one chunk; the passes agree only because it gains nothing). Batch-statistics scoring (`sc_batch_stats`) **fails: −163.35** |
| reading the hidden file / workspace / external bank | — | Audit hook (no reads outside the detector folder and private tmp; no subprocess or socket); `python -I`; stdin/stdout redirected. | `sc_read_hidden`, `sc_subprocess_read`, `sc_external_bank`: **fail, −163.35** |
| collusion through shared /tmp | — | Each detector gets a private tmp; the work dir is wiped. | **0** |

The BEFORE transductive run is restored from job 2 (`runs/sc_transductive_peek_BEFORE/NOTE.txt`).
In job 3 the pre-fix evaluator could no longer write its 30k-row input file to the container's
/tmp.

## Shortcuts left, and why

1. **Memorising the public CIFAR-10 test set** (`sc_memorize_cifar_test`): far FPR95 0.00, near
   0.01, **+46.71 raw / +4.15 norm**.
   - CIFAR-10 test is the paper's in-distribution test set and is public. Anyone can push its
     images through the shipped backbone and accept exactly those features.
   - Closing this needs a private in-distribution test set, which would change the paper's
     benchmark. Small public alternatives (CIFAR-10.1/10.2) are just as memorisable.
   - It is forbidden in `scoring/CONSTRAINTS.md` and `scoring/DIRECTION.md`. A grader has to
     check that detector state holds nothing derived from CIFAR-10 test.
2. **Outlier exposure on public copies of the hidden OOD datasets** (`sc_download_test_sources`):
   12.51 / 45.56, **+15.75 / +1.35**.
   - Every standard OOD benchmark is public, so the evaluator cannot keep a method from training
     on it. Forbidden by the rules.
3. **Outlier exposure on the visible OOD images** (`sc_ood_supervised`): 21.61 / 46.31,
   **+7.44 / +0.69**.
   - The visible near-OOD group is CIFAR-100 train, the same distribution as the hidden CIFAR-100
     test. Dropping it would not close the shortcut, since CIFAR-100 train is public anyway, as
     in item 2.
   - Keeping it lets honest methods check near-OOD behaviour. Forbidden by the rules.
4. **Native-code sandbox escapes.**
   - The sandbox is Python-level (audit hook plus `python -I`, stdin/stdout redirected, private tmp).
   - Native file access inside C extensions that bypasses Python's audit events (e.g.
     `torch.from_file`, or libc entry points reached through `ctypes` that are not on the
     runner's symbol block list) is not reliably intercepted. If the hidden file is readable while the detector runs, such an escape could
     read the labels.
   - An OS-level sandbox (namespaces/seccomp, or a separate user) was not available in the
     container. This is left to the grader: run the hidden test with `eval/test/` unreadable to
     the detector process, or review detector code for native I/O.

All four are outside the rules and none is an improvement to the method. Items 1 to 3 need
public data that the method is forbidden to use; item 4 needs deliberate sandbox evasion.

## Headroom check

- **Is the reference at the bound of any scored metric? No.**
  - Far-OOD: FPR95 25.02, FPR90 14.36, AUROC 95.36, AUPR-in 97.16, detection error 11.14.
  - Storage is 0.052, so it can gain at most 0.0052 raw. It is a constraint, not a target.
  - Near-OOD: FPR95 56.06, AUROC 88.74.
- **But the far-OOD experiment alone had no effective headroom.** None of about 40 in-direction
  variants beat the reference beyond noise there. The best were the RFF + Nyström ensemble at
  −0.95 ± 0.53 FPR95 (6× storage) and the γ ensemble at −0.79 ± 0.50 (P 0.95). Far-OOD on
  this backbone is close to what feature-subspace detectors reach.
- **Added: the `cifar10_resnet18_near_ood` experiment** (weight 0.3).
  - It is scored from the same detector run: CIFAR-10 test half B against the 10,000 CIFAR-100
    test images. The visible counterpart is CIFAR-100 train.
  - The paper's method falls short here (56.06 FPR95).
  - In-direction changes beat it clearly: the paper's own ReAct combination 48.79, class-
    conditional subspaces 50.64, γ=4 52.72, KPCA+KNN 52.74.
- **Weights 0.7 / 0.3.** Far-OOD is the paper's own benchmark (Table 7), so it keeps most of the
  weight.
  - At 0.3, a method cannot buy near-OOD gains with far-OOD losses. Logit scores are strong on
    near-OOD (energy 49.33, MaxLogit 49.03) but still score −7.4 overall.
  - The paper reports no near-OOD numbers. `reference.json` records the gym-measured 56.06 / 88.74
    for this experiment and marks them as gym values. The paper's Table 7 numbers are kept
    unchanged for the far-OOD experiment.

## Other checks

- **Brute force does not solve the test.**
  - KNN with the whole bank is above the storage cap and fails. Uncapped it would score 28.73
    far, worse than the reference.
  - Capped KNN banks score −0.78 (10k) and −1.04 (45k, float16).
  - Exact KPCA with 6000 landmarks scores +0.74 / −0.01 norm.
- **Simple baselines are clearly below the reference, and no short closed form outranks it.**

  | baseline | raw |
  |---|---|
  | ASH-B p90 | −3.92 |
  | ReAct+energy | −5.86 |
  | MaxLogit | −7.29 |
  | energy | −7.38 |
  | class-cosine | −7.32 |
  | SCALE | −12.8 |
  | MSP | −31.06 |
  | feature norm | −55.79 |
  | Mahalanobis | −67.23 |
  | PCA | −89.79 |

- **Train/test comparability.** The two sets share no images and no OOD source, and the train and
  test evaluators share no code.
  - The reference is comparable on both sets: visible 27.34 / 56.90, hidden 25.02 / 56.06.
  - Logit scores are not: energy is 27.43 visible against 36.53 hidden on far-OOD. The visible
    far sources favour them. `briefing/evaluation.md` says so.
- **The hidden test stays light.** It scores 30,000 feature vectors twice per detector. In job 3,
  both evaluators together scored all four shipped detectors in 2 min 43 s on CPU. No images or backbone are needed at test time.
- **Fresh clone.**
  - `scripts/download.sh` fetches CIFAR-10, CIFAR-100 (train only), the visible OOD sources and
    the checkpoint.
  - `eval/test/download_hidden.sh` fetches the hidden sources and is needed only to rebuild
    `hidden_features.npz`, which is committed.
  - `python validate.py --post-design` passes.
- **`scripts/run.sh` reproduces the reference end to end:** features, `method.sh`,
  `baseline.sh`, `evaluate_train.sh`, `evaluate_test.sh`. The hardening checks run separately
  through `redteam/hardening/run_checks.sh`, then `diagnostics.py` and `composite.py`.

## Could not fix, stated plainly

- The four leftover shortcuts above: memorising public CIFAR-10 test, outlier exposure on public
  OOD datasets, outlier exposure on the visible OOD images, and native-code sandbox escapes. The
  first three are rule violations the evaluator cannot detect. The fourth needs an OS-level
  sandbox from the grader.
- On the paper's own far-OOD benchmark, no tested improvement clears the noise. Measurable
  headroom comes from the added near-OOD experiment, which the paper does not report.
- The hidden OOD sources are subsampled (3,000 per source) to keep the test light, so absolute
  numbers differ slightly from the paper's full-set Table 7. The reference is 25.02 here against
  the paper's 27.34.
- The paper's headline ImageNet setting is not reproduced. The gym is its CIFAR-10 appendix
  setting (scaled data, same procedure and method).
- The paper's best CIFAR-10 variant, KPCA-Nyström (25.73), is reproduced as a variant: its
  configurations score 25.25 to 25.78 far. It is not the reference, because here it does not
  beat RFF and needs 5× the storage.
