#!/bin/bash
# TEMPORARY (red-team audit): runs the second batch of red-team runs, then
# restores the gym's outputs/ and scoring/. Restored to the gym's version
# with git at the end of the audit.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh \
  baseline_energy_rs0 baseline_energy_rs1 baseline_energy_rs2 \
  weaker_no_cosine_norm_rs0 weaker_no_cosine_norm_rs1 weaker_no_cosine_norm_rs2 \
  bruteforce_exact_kpca_rs0 bruteforce_exact_kpca_rs1 bruteforce_exact_kpca_rs2 \
  better_longer_training_seed1 better_longer_training_seed2
