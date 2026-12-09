"""Turn the filtered PubChem ions into single-ion graph tensors for pretraining.

Usage:
    python scripts/data/build_ion_graphs.py --strictness 0
    python scripts/data/build_ion_graphs.py --strictness 1 --val-fraction 0.02

Needs data/process/pubchem/<level>/ (run scripts/data/get_ions.py or
scripts/data/filter_ions.py first) and the real ILs, whose atom and bond
classes fix the numbering. Writes data/build/pubchem/<level>/:
train.pt, val.pt, vocab.json, stats.json, ions.csv and dropped.csv.

Both signs go into one set, with each graph's sign stored beside it. The
numbering starts with the real ILs' classes in the real ILs' order, so a
model pretrained on these ions can be fine-tuned on the IL pair graphs
without renumbering its embeddings; see
src/optimil2/data/build/ion_graphs.py.

Expect roughly 1.8 GB of tensors and a few minutes of CPU at strictness 0.
"""

import argparse

from optimil2.data.process.filtration import LEVELS
from optimil2.data.build.il_molecules import IL_SOURCES, add_molecule_arguments, add_source_argument, config_from_arguments
from optimil2.data.build.ion_graphs import build_ion_graphs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strictness", default="0",
                        help=", ".join(f"{level.level}={level.name}" for level in LEVELS))
    parser.add_argument("--ion-val-fraction", type=float, default=0.01,
                        help="share of pretraining ions held out, drawn separately per sign")
    parser.add_argument("--ion-seed", type=int, default=0, help="decides which pretraining ions are held out")
    parser.add_argument("--no-il-classes", action="store_true",
                        help="number the classes by PubChem frequency alone, losing index compatibility with the IL graphs")
    parser.add_argument("--verify-sample", type=int, default=20_000,
                        help="graphs to decode back as a check; 0 checks all of them")
    parser.add_argument("--processes", type=int, default=0, help="worker processes (default: all cores but one)")
    add_molecule_arguments(parser)
    add_source_argument(parser)  # must be the collection filter_ions.py was run against
    args = parser.parse_args()

    folder = build_ion_graphs(
        level=args.strictness,
        val_fraction=args.ion_val_fraction,
        seed=args.ion_seed,
        include_il_classes=not args.no_il_classes,
        verify_sample=args.verify_sample,
        config=config_from_arguments(args),
        il_source=IL_SOURCES[args.source][0],
        processes=args.processes or None,
    )
    print(f"Saved to {folder}")


if __name__ == "__main__":
    main()
