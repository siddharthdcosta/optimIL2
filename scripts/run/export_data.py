"""Pack parts of the data folder into archives to hand to someone else.

Usage:
    python scripts/run/export_data.py --to /path/to/export
    python scripts/run/export_data.py --to /path/to/export --parts runs ilgen

Writes one <part>.tar.gz per part and manifest.json into --to. Transfer that
whole folder, then unpack it with scripts/run/import_data.py. The archives hold
ILGen structures, which have no licence: share them directly, never publicly.
"""

import argparse
from pathlib import Path

from optimil2.data.bundle import PARTS, export_parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--to", type=Path, required=True, help="folder the archives and manifest.json are written to")
    parser.add_argument("--parts", nargs="+", choices=list(PARTS), default=["runs", "ilgen", "pubchem"],
                        help="what to pack (default: the trained runs and the data they were trained on)")
    args = parser.parse_args()
    print(f"Saved to {export_parts(args.parts, args.to).parent}")


if __name__ == "__main__":
    main()
