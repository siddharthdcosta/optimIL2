#!/bin/bash
#SBATCH --job-name=optimil2-env
#SBATCH --partition=normal
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/00_env_%j.out
#SBATCH --error=logs/00_env_%j.out
#
# Build the project's Python environment. Runs in a job, not on a login node,
# because installing torch and rdkit is a heavy install.
#
# The environment is a Python 3.12 venv in $GROUP_HOME, which is where
# Sherlock wants large ML environments. Dependencies come from
# pyproject.toml, the single source of truth named in CLAUDE.md.

export OPTIMIL2_NEED_ENV=0   # this job is the one that creates the venv
source "${OPTIMIL2_REPO:-$SLURM_SUBMIT_DIR}/jobs/common.sh"


if [ ! -f "$ENV_DIR/bin/activate" ]; then
    echo "[env] creating venv at $ENV_DIR"
    "$PY" -m venv "$ENV_DIR"
fi
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel   # the venv supplies `python`
echo
# Dependencies come from jobs/requirements-sherlock.txt, not from
# pyproject.toml: CentOS 7's glibc 2.17 cannot use the manylinux_2_28 wheels
# that pyproject's floors imply, and building them from source fails on the
# system assembler. That file explains each version. The project is then
# installed with --no-deps so pip does not re-resolve and override them.
echo "[env] installing the dependency versions CentOS 7 can use"
python -m pip install --only-binary=:all: -r "$REPO/jobs/requirements-sherlock.txt"
echo
echo "[env] installing optimil2 itself (--no-deps; see jobs/requirements-sherlock.txt)"
python -m pip install -e "$REPO" --no-deps

echo
echo "[env] versions in use"
python - <<'PY'
import importlib
for name in ("numpy", "rdkit", "torch", "torch_geometric", "optimil2"):
    try:
        module = importlib.import_module(name)
        print(f"  {name:16s} {getattr(module, '__version__', 'installed')}")
    except Exception as error:
        print(f"  {name:16s} FAILED: {error}")
PY

echo
echo "[env] creating the data folders"
python "$REPO/scripts/setup/folders.py"
python "$REPO/scripts/setup/opsin.py"

echo
echo "[env] self-check: the graph format round-trips a known IL and a single ion"
python - <<'PY'
from optimil2.data.molgraph import Vocab, encode, decode_il, decode_ion, read_il, read_ion
from optimil2.data.build.il_graphs import derive_vocab

il = read_il("CCCCn1cc[n+](C)c1.F[B-](F)(F)F")
vocab = derive_vocab([il], 56)
x, e = encode(il, vocab)
assert decode_il(x, e, vocab).smiles == il.smiles, "IL round-trip failed"
print(f"  IL   {il.smiles}  ({il.num_atoms} heavy atoms)")

ion = read_ion("CCCCn1cc[n+](C)c1")
ion_vocab = Vocab(sorted({*ion.atom_classes()}), sorted({*ion.bond_names()}), 38)
x, e = encode(ion, ion_vocab)
back = decode_ion(x, e, ion_vocab)
assert back is not None and back.smiles == ion.smiles and back.sign == 1, "ion round-trip failed"
print(f"  ion  {ion.smiles}  (sign {back.sign}, {ion.num_atoms} heavy atoms)")
print("  both round-trip")
PY

echo
echo "finished       $(date -Is)"
