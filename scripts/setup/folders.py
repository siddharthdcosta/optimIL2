"""Create the gitignored folders that a fresh clone of this repo is missing.

Usage:
    python scripts/setup/folders.py

Safe to re-run: existing folders are left untouched. When a new gitignored
folder is needed, add its path to optimil2/paths.py and to FOLDERS below.

The data folder is `data/` in the repo unless OPTIMIL2_DATA says otherwise,
so run this with the same environment the data scripts will use.
"""

from optimil2.paths import (
    DATA,
    PROCESS_DATA,
    PROCESS_IL,
    PROCESS_PUBCHEM,
    BUILD_DATA,
    RAW_DATA,
    RAW_IL,
    RAW_PUBCHEM,
    REPOS,
    display,
)

FOLDERS = [
    DATA,
    RAW_DATA,
    RAW_IL,  # NIST ILThermo source records
    RAW_PUBCHEM,  # CID-SMILES.gz and PubChem name lookups
    PROCESS_DATA,
    PROCESS_IL,
    PROCESS_PUBCHEM,
    BUILD_DATA,
    REPOS,
]


def main() -> None:
    for folder in FOLDERS:
        existed = folder.exists()
        folder.mkdir(parents=True, exist_ok=True)
        status = "exists" if existed else "created"
        print(f"[{status}] {display(folder)}/")


if __name__ == "__main__":
    main()
