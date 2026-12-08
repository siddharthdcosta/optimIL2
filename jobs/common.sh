# Shared setup for every job in this folder. Source it, do not run it.
#
# Makes the interpreter explicit, as Sherlock's software guidance asks: purge
# the module environment, load the Python module the venv was built against,
# then activate the venv. Caches are pointed at $SCRATCH so they stay off the
# NFS-backed home filesystems.
#
# The project's conda environment (CLAUDE.md) does not exist on Sherlock and
# there is no rdkit module here (`ml spider rdkit` finds nothing), so the
# cluster uses a Python 3.12 venv instead, which is the other route CLAUDE.md
# documents. Same pyproject.toml, same versions.

set -euo pipefail

PYTHON_MODULE=python/3.12.1
ENV_DIR=${OPTIMIL2_ENV:-$GROUP_HOME/$USER/envs/optimil2}
REPO=${OPTIMIL2_REPO:-$SLURM_SUBMIT_DIR}

# Large, regenerable data lives on $SCRATCH; the repo's data/ is a symlink to
# it. Heavy job I/O must stay off $GROUP_HOME (NFS, limited IOPS), and every
# byte under here can be rebuilt by re-running scripts/data/.
export OPTIMIL2_DATA=${OPTIMIL2_DATA:-$SCRATCH/optimIL2/data}

export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SCRATCH/pip_cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SCRATCH/cache}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

module purge
module load "$PYTHON_MODULE" system x11/7.7 devel java/17.0.4

# The python module provides `python3`, NOT `python`: a bare `python` falls
# through to /usr/bin/python, which is 2.7.5. Only the venv supplies `python`,
# so before it exists everything must go through python3.
# OPTIMIL2_NEED_ENV=0 is set by the job that builds the venv; every other job
# cannot work without it and should say so rather than quietly running 2.7.5.
if [ -f "$ENV_DIR/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$ENV_DIR/bin/activate"
    PY="$ENV_DIR/bin/python"
elif [ "${OPTIMIL2_NEED_ENV:-1}" = "0" ]; then
    PY=$(command -v python3)   # NOT `python`: that is /usr/bin/python, 2.7.5
    echo "note: no venv at $ENV_DIR yet; building it with $PY"
else
    echo "ERROR: no venv at $ENV_DIR. Run jobs/00_env.sbatch first." >&2
    exit 1
fi
export PY

echo "host           $(hostname)"
echo "slurm job      ${SLURM_JOB_ID:-none}"
echo "cpus           ${SLURM_CPUS_PER_TASK:-?}"
echo "started        $(date -Is)"
echo "repo           $REPO"
echo "data           $OPTIMIL2_DATA"
echo "env            $ENV_DIR"
echo "python         $PY ($("$PY" --version 2>&1))"
echo
