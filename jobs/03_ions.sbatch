#!/bin/bash
#SBATCH --job-name=optimil2-ions
#SBATCH --partition=normal
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/03_ions_%j.out
#SBATCH --error=logs/03_ions_%j.out
#
# Apply the pretraining rules, then encode what passes as 2D graphs.
#
# Two strictness levels are built. Level 0 (broad) is the repo's
# recommendation and the one to pretrain on. Level 1 (counterion) keeps only
# anions that have served as the counter-ion of an organic cation, which is
# the anion question docs/ideas.md leaves open; it is cheap to produce once
# the inventory exists and lands in its own folder, so both are available
# without waiting for another job.
#
# The ion vocabulary begins with the real ILs' atom and bond classes in the
# real ILs' order, so job 01 must have finished first.

source "${OPTIMIL2_REPO:-$SLURM_SUBMIT_DIR}/jobs/common.sh"

python "$REPO/scripts/data/smoke_test.py"
python "$REPO/scripts/run/build_data.py" --stage ions
