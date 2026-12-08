#!/bin/bash
#SBATCH --job-name=optimil2-pubchem
#SBATCH --partition=normal
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/02_pubchem_%j.out
#SBATCH --error=logs/02_pubchem_%j.out
#
# Download PubChem and inventory every singly charged ion in it.
#
# Two passes over 125 M compounds: a text pass that never calls RDKit, then
# RDKit in parallel on the distinct ion strings only. No chemistry rules are
# applied here; this is the raw material the rules are then applied to, so
# that changing a rule costs a minute instead of another scan.
#
# Cache the inventory here so job 03 can reuse it across filter settings.

source "${OPTIMIL2_REPO:-$SLURM_SUBMIT_DIR}/jobs/common.sh"

df -h "$OPTIMIL2_DATA" | tail -1
echo

python "$REPO/scripts/data/get_ions.py"
python "$REPO/scripts/data/filter_ions.py" --inventory-only --processes "${SLURM_CPUS_PER_TASK:-8}"

echo
du -sh "$OPTIMIL2_DATA"/raw/pubchem/* 2>/dev/null || true
echo "finished       $(date -Is)"
