#!/bin/bash
#SBATCH --job-name=optimil2-ils
#SBATCH --partition=normal
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/01_ils_%j.out
#SBATCH --error=logs/01_ils_%j.out
#
# The ionic liquids themselves: the target distribution.
#
#   Retrieve NIST property datasets and the pinned CEMP exports.
#   Build the catalogue once before encoding graphs and SMILES.

source "${OPTIMIL2_REPO:-$SLURM_SUBMIT_DIR}/jobs/common.sh"

python "$REPO/scripts/run/build_data.py" --stage il
