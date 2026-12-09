"""Inventory PubChem once, then select training ions and observed pairs at the requested strictness."""

import argparse

from optimil2.data.process.pubchem import build_inventory
from optimil2.data.process.filtration import LEVELS, filter_ions
from optimil2.data.build.il_molecules import IL_SOURCES, add_molecule_arguments, add_source_argument, config_from_arguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strictness", default="0",
                        help=", ".join(f"{level.level}={level.name}" for level in LEVELS))
    parser.add_argument("--similarity", type=float, default=0.3,
                        help="Tanimoto cut of strictness 3; ignored at lower levels")
    parser.add_argument("--keep-val-ions", action="store_true",
                        help="do NOT remove the held-out validation cations (leaks the split; for probes only)")
    parser.add_argument("--processes", type=int, default=0, help="worker processes (default: all cores but one)")
    parser.add_argument("--inventory-only", action="store_true", help="cache the inventory and stop before IL-dependent filters")
    add_molecule_arguments(parser)
    add_source_argument(parser)  # the real ILs the rules are measured against
    args = parser.parse_args()

    build_inventory(processes=args.processes or None)
    if args.inventory_only:
        return
    folder = filter_ions(
        level=args.strictness,
        similarity=args.similarity,
        keep_val_ions=args.keep_val_ions,
        config=config_from_arguments(args),
        source=IL_SOURCES[args.source][0],
        processes=args.processes or None,
    )
    print(f"Saved to {folder}")


if __name__ == "__main__":
    main()
