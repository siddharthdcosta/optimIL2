"""Evaluate what a checkpoint generates from nothing: validity, variety, novelty, similarity to training ions.

Usage:
    python scripts/evaluation/generation.py --name il_finetune --source ilgen
    python scripts/evaluation/generation.py --name il_finetune --source ilgen --tag rules --constrain --connect --valence
    python scripts/evaluation/generation.py --name il_finetune --source ilgen --recover 8

Needs the checkpoint data/model/<name>_<key>/ and the graph build of the real ILs
it was trained for (--source). Writes data/model/<name>_<key>/eval/generation[_<tag>].json
and prints it. What it reports is described in optimil2.evaluation.generation.

Use the same --draws, --seed and sampler flags for every checkpoint that is
compared: they are then asked for the same sizes under the same rules.
"""

import argparse
import csv
import json

import torch

from optimil2.data.build.il_molecules import add_source_argument
from optimil2.data.build.ion_graphs import ION_GRAPHS_DIR
from optimil2.evaluation.generation import evaluate_generation, partner_recovery, salt_pairs
from optimil2.evaluation.report import save_report
from optimil2.model.config import add_sampler_flags, sampler_settings
from optimil2.model.data import load_salts
from optimil2.model.flow import open_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, or its full folder name under data/model/ if several runs share the name")
    parser.add_argument("--tag", default="", help="suffix of the report file, to keep several sampler settings apart")
    parser.add_argument("--draws", type=int, default=1000, help="salts to generate; invalid ones count")
    parser.add_argument("--recover", type=int, default=0, metavar="N",
                        help="also generate the partner of each held-out salt's ions N times and count the true ones")
    parser.add_argument("--pretraining-ions", default="broad", help="PubChem ion build whose ions count as seen; '' for none")
    add_source_argument(parser)
    add_sampler_flags(parser)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, graphs = open_checkpoint(args.name, args.source, args.device)
    seen: set[str] = set()
    ions_table = ION_GRAPHS_DIR / args.pretraining_ions / "ions.csv"
    if args.pretraining_ions and ions_table.exists():
        with ions_table.open(newline="") as file:
            seen = {row["smiles"] for row in csv.DictReader(file) if row["split"] == "train"}

    report = {"checkpoint": args.name, "source": args.source}
    report |= evaluate_generation(
        model, load_salts(graphs, "train"), salt_pairs(graphs, "train"), salt_pairs(graphs, "val"),
        draws=args.draws, seed=args.seed, seen_ions=seen, **sampler_settings(args),
    )
    if args.recover:
        held_out = load_salts(graphs, "val").to(args.device)
        report["recovery"] = partner_recovery(model, held_out, repeats=args.recover, **sampler_settings(args, given=True))

    print(json.dumps(report, indent=2))
    print(f"Saved to {save_report(args.name, 'generation', args.tag, report)}")


if __name__ == "__main__":
    main()
