#!/bin/bash
# TEMPORARY (red-team audit): runs every red-team run, then restores the
# gym's outputs/ and scoring/. Restored to the gym's version with git at the end.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
