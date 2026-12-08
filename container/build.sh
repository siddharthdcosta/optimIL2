#!/bin/bash
#SBATCH --job-name=optimil2-container
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -euo pipefail

if [[ $(hostname -s) =~ ^sh[0-9]+-ln[0-9]+$ ]]; then
    echo "Submit with sbatch container/build.sh from the checkout on Sherlock." >&2
    exit 1
fi

# Slurm executes a spooled copy of the script. Submit from the checkout root.
if [[ -f "$(dirname "$0")/optimil2.def" ]]; then
    repo=$(cd "$(dirname "$0")/.." && pwd)
else
    repo=${SLURM_SUBMIT_DIR:?Submit from the checkout root}
fi
cd "${OPTIMIL2_REPO:-$repo}"
repo=$PWD
image=${OPTIMIL2_IMAGE:-$repo/optimil2.sif}

work=$(mktemp -d "${L_SCRATCH_JOB:-${TMPDIR:-/tmp}}/optimil2-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$work/cache}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$work/tmp}
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# Single-threaded packing also works with Sherlock's squashfs-tools.
apptainer build --mksquashfs-args "${OPTIMIL2_MKSQUASHFS_ARGS:--processors 1}" \
    "$work/optimil2.sif" container/optimil2.def
apptainer exec --bind "$repo:/workspace" --env PYTHONPATH=/workspace/src \
    "$work/optimil2.sif" python -c "
from optimil2.data.molgraph import read_il, read_ion
assert read_il('CCCCn1cc[n+](C)c1.F[B-](F)(F)F').num_atoms == 15
assert read_ion('CCCCn1cc[n+](C)c1').sign == 1
"
mkdir -p "$(dirname "$image")"
# Stage beside the destination so a failed copy preserves the previous image.
stage=$(mktemp -d "$(dirname "$image")/.optimil2-image.XXXXXXXX")
trap 'rm -rf -- "$work" "$stage"' EXIT
cp "$work/optimil2.sif" "$stage/image.sif"
mv -fT "$stage/image.sif" "$image"
echo "Built $image"
