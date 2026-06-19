# Train/Test Evaluation Design Notes

## What I checked

- Confirmed `scripts/evaluate_train.sh` invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Confirmed `scripts/evaluate_test.sh` invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded `METHOD_NAME=` defaults and did not find any.
- Checked for train/test cross-imports and did not find any.
- Checked for paper-agreement metric names such as `deviation_from_paper`, `fit_to_published`, and `vs_paper`; none were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test wrapper scripts.
- Parsed `scoring/reference.json` after edits.

## What changed

- Added three artifact-only OOD metrics to both train and test slices:
  - `avg_fpr90`, to catch methods tuned only to the FPR95 operating point.
  - `avg_aupr_in`, to add precision-recall ranking pressure with in-distribution samples as positives.
  - `detection_error`, to measure the best balanced threshold error and penalize score distributions that only work at a single fixed threshold.
- Added required `description` fields to every nonzero metric in `scoring/reference.json`.
- Added the new metric definitions and coefficients to both existing experiments in `scoring/reference.json`, without changing the paper/result values under `results`.
- Fixed default run discovery in both slice evaluators so it returns all matching output directories instead of keeping only one directory per experiment. This prevents future methods emitted in separate output directories from being silently skipped.
- Added top-level `_slice` metadata to generated train/test score artifacts so train and test outputs are visibly distinct.
- Tightened both wrapper scripts with `set -euo pipefail`.

## Runtime concerns for the runner iteration

- The new metrics are computed from existing `*_scores.npz` artifacts and do not rerun method inference. The runner should verify that current output archives contain enough per-sample scores for both halves of the deterministic split.
- `detection_error` uses sorted arrays and `searchsorted`, so it should remain lightweight, but the runner should still watch for unexpectedly huge score arrays.
- Existing `scoring/scores.json` was not regenerated in this design-only iteration, so it does not include the newly added train/test metrics. That is expected here; the next runner iteration should regenerate train/test score files through the dedicated wrappers.
- The split remains a deterministic 50/50 per-sample split within each OOD dataset. This is appropriate for detecting visible-slice overfit, but it does not create a new hidden OOD family beyond the existing SVHN and Textures experiments.
