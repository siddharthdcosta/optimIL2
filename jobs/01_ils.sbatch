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

echo "=== 1/3  NIST ILThermo ==="
python "$REPO/scripts/data/get_ils.py" --delay 0.5
python "$REPO/scripts/data/process_ils.py"

echo
echo "=== 2/3  IL pair graphs ==="
python "$REPO/scripts/data/build_graphs.py"

echo
echo "=== 3/3  IL SMILES baseline ==="
python "$REPO/scripts/data/build_strings.py"

echo
echo "finished       $(date -Is)"
