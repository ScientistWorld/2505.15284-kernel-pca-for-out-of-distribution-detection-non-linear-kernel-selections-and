# Verification Report

## Initial Assessment

The workspace started at `core_claim` with a working, scaled CIFAR10 OoD reproduction. The claimed milestone is justified in the narrow sense documented by the prior agents: the implemented paper method runs end-to-end and the packaged scores show a compact detector beating KNN on the SVHN setting while reporting the storage constraint. The broader paper result is not reproduced: the Textures extension is negative and the Nyström variant underperformed in the recorded runs.

## Issues Found

- **Minor:** `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` leaked method-specific wording into files that must stay method-agnostic for from-scratch scientist agents.
- **Minor:** Generated job logs under `jobs/` and trajectory JSONL files were tracked by git. These are not reusable gym assets.
- **Minor:** `scripts/evaluate*.sh` cannot run under the login-node Python because NumPy is not installed there. This is not a packaging blocker because `environment/setup.sh` installs NumPy and the existing scores were produced in the compute container.
- **Cosmetic/known:** `validate.py` emits heuristic warnings for `eval/train/evaluate.py` and `eval/test/evaluate.py` because they use deterministic random splits. Manual inspection confirmed they read `*_scores.npz` artifacts and do not import or rerun `method/`.

## Fixes Applied

- Rewrote the strict method-agnostic documentation so `briefing/evaluation.md` and `scoring/EXPERIMENTS.md` describe only the task, metrics, datasets, and benchmark purpose.
- Added `jobs/` to `.gitignore` and removed `jobs/` plus `trajectory/` artifacts from git tracking.
- Verified all URLs in `scripts/download.sh` with `curl -I -L --max-time 15`; all resolved to HTTP 200.
- Re-ran `python validate.py --compare`; all checks pass, with only the known false-positive train/test evaluator warnings.

## Final Judgment

The workspace is ready to serve as a research gym for this paper at the `core_claim` milestone. From-scratch agents get method-agnostic problem, evaluation, data, target, constraint, and experiment descriptions. Improve-mode agents get the implemented paper method, baseline, scripts, and recorded scores. The scoring includes both the benefit metrics and the storage constraint, and the additional Textures setting makes the gym harder to overfit to SVHN.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled CIFAR10 reproduction with a narrow positive SVHN result; the stronger Nyström and broader multi-dataset claims remain unreproduced.
