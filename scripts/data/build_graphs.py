"""Turn the real ILs into graph tensors with a train/val split.

Usage:
    python scripts/data/build_graphs.py
    python scripts/data/build_graphs.py --n-max 64 --min-class-molecules 20
    python scripts/data/build_graphs.py --source ilgen     # data/process/ILGen -> data/build/ILGen/graphs/

Needs data/process/IL/pairs.csv (run scripts/data/process_ils.py first). Writes
data/build/IL/graphs/: train.pt, val.pt, vocab.json, stats.json,
molecules.csv and dropped.csv. Takes about 15 seconds. Safe to re-run: the
output is overwritten and is identical for the same options.

The options choose which ILs are kept and how they are split; what each one
trades off is explained in src/optimil2/data/build/il_molecules.py.
scripts/data/build_strings.py takes the same options. To compare the graph
and string models, build both with the same ones.
"""

import argparse

from optimil2.data.build.il_graphs import build_il_graphs
from optimil2.data.build.il_molecules import IL_SOURCES, add_molecule_arguments, add_source_argument, config_from_arguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_molecule_arguments(parser)
    add_source_argument(parser)
    args = parser.parse_args()

    pairs, build = IL_SOURCES[args.source]
    folder = build_il_graphs(config_from_arguments(args), pairs, build / "graphs")
    print(f"Saved to {folder}")


if __name__ == "__main__":
    main()
