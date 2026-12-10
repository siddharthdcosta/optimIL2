"""Unpack archives made by export_data.py into the data folder.

Usage:
    python scripts/run/import_data.py --from /path/to/export
    python scripts/run/import_data.py --from /path/to/export --parts runs ilgen

Every archive is checked against manifest.json first. Files land in the data
folder (`data/` in the repo, or OPTIMIL2_DATA) exactly where the code reads
them. Nothing already there is overwritten unless --replace is given.
"""

import argparse
from pathlib import Path

from optimil2.data.bundle import PARTS, import_parts
from optimil2.paths import DATA


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", type=Path, required=True, help="folder holding the archives and manifest.json")
    parser.add_argument("--parts", nargs="+", choices=list(PARTS), help="what to unpack (default: everything in the export)")
    parser.add_argument("--replace", action="store_true", help="overwrite runs and data folders that are already there")
    args = parser.parse_args()
    import_parts(args.source, args.parts, args.replace)
    print(f"Data folder: {DATA}")


if __name__ == "__main__":
    main()
