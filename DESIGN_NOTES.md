# Train/Test Evaluation Design Notes

Current design (hardening iteration); full rationale and numbers in `HARDENING.md`.

- **Train side** (`scripts/evaluate_train.sh` -> `eval/train/evaluate.py`): visible set
  `data/val_features.npz` (CIFAR-10 test half A; LSUN-resize, TinyImageNet-resize/crop;
  CIFAR-100 train). Writes `scoring/scores_train.json` (and `scripts/evaluate.sh` writes
  `scoring/scores.json` from the same set).
- **Test side** (`scripts/evaluate_test.sh` -> `eval/test/evaluate.py`, no arguments): hidden set
  `eval/test/hidden_features.npz` (CIFAR-10 test half B; SVHN, LSUN-crop, iSUN, Textures,
  Places365; CIFAR-100 test). Deletes and rewrites `scoring/scores_test.json`; scores every
  `outputs/<name>/detector/` on disk plus the required methods in
  `eval/test/required_methods.json` (worst values if missing or failed).
- Train and test share no images, no OOD source and no code (`eval/train/` is a separate copy).
- Both run each detector in a `python -I` sandbox with lock-step chunk streaming, two passes in
  different orders/chunk sizes, an audit hook limiting file access to the detector folder and a
  private tmp, and load labels only after all detectors have returned.
- Metrics are tie-aware; non-finite scores, inconsistent passes, crashes, time-outs and folders
  above 0.5x the KNN bank fail the run at the worst value of every metric in both experiments.
- `eval/test/build_splits.py` rebuilds both feature files from public data (only needed if they
  are missing; both are committed).
