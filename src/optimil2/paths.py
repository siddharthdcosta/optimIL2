"""Locations of the project's top-level folders.

Import these instead of building paths by hand, so scripts work from any
working directory and on any machine.

The data folder defaults to `data/` inside the repo. Set OPTIMIL2_DATA to put
it somewhere else, which is how a cluster run keeps large downloads off a
quota-limited home filesystem:

    OPTIMIL2_DATA=$SCRATCH/optimil2-data python scripts/data/get_ions.py

See README.md for the layout under data/.
"""

import os
from pathlib import Path

# src/optimil2/paths.py -> repo root is two levels above the package folder.
# This relies on the editable install (`pip install -e .`) described in CLAUDE.md.
ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("OPTIMIL2_DATA") or ROOT / "data").resolve()
RAW_DATA = DATA / "raw"
PROCESS_DATA = DATA / "process"

# Ionic liquid data, the target distribution, kept apart from the much larger
# general-chemistry pools it is compared with.
RAW_IL = RAW_DATA / "IL"
PROCESS_IL = PROCESS_DATA / "IL"
IL_PAIRS = PROCESS_IL / "pairs.csv"
BUILD_DATA = DATA / "build"

# ILGen, an optional second collection of real ILs. Same stages, its own folders
# (see optimil2.data.raw.ilgen for why it is kept apart). Never committed: no licence.
RAW_ILGEN = RAW_DATA / "ILGen"
PROCESS_ILGEN = PROCESS_DATA / "ILGen"
ILGEN_PAIRS = PROCESS_ILGEN / "pairs.csv"

# PubChem, the pretraining source.
RAW_PUBCHEM = RAW_DATA / "pubchem"
PROCESS_PUBCHEM = PROCESS_DATA / "pubchem"

REPOS = ROOT / "repos"
DOCS = ROOT / "docs"


def display(path: Path) -> str:
    """Path relative to the repo root when it is inside it, else the full path.

    For printing and for the "source" field of a stats file, so that output
    does not depend on where the data folder happens to live.
    """
    for base in (ROOT, DATA):
        if path.is_relative_to(base):
            return str(path.relative_to(base.parent))
    return str(path)
