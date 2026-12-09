"""Generate salts from a checkpoint: both ions from nothing, or a partner for an ion you give.

Usage:
    python scripts/model/sample.py --name il_finetune --count 100
    python scripts/model/sample.py --name il_finetune --count 100 --cation "CCCC[n+]1ccn(C)c1"
    python scripts/model/sample.py --name il_finetune --count 100 --anion "F[B-](F)(F)F" --predictor predictor

Needs the checkpoint data/model/<name>_<key>/ and data/build/IL/graphs/ (for the
size histogram and to mark salts that are in the training set). Writes
data/model/<name>_<key>/samples.csv, or --out: one row per draw with the two ions
as SMILES, why a draw failed if it did, whether the salt is a training salt
and, with --predictor, its predicted melting temperature in kelvin and the
spread of the ensemble. Invalid draws are kept in the file: nothing is
filtered silently.
"""

import argparse
import csv
from pathlib import Path

import torch

from optimil2.data.build.il_molecules import add_source_argument
from optimil2.data.molgraph import read_ion
from optimil2.evaluation.generation import salt_pairs, valid_pairs
from optimil2.model.config import add_sampler_flags, find_run, sampler_settings
from optimil2.model.data import SizePrior, load_salts
from optimil2.model.flow import complete, generate, open_checkpoint
from optimil2.model.modules.property_predictor import describe_salts
from optimil2.model.train import predictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, or its full folder name under data/model/ if several runs share the name")
    parser.add_argument("--count", type=int, default=100, help="salts to draw")
    given = parser.add_mutually_exclusive_group()
    given.add_argument("--cation", help="SMILES of a cation to keep; only anions are generated")
    given.add_argument("--anion", help="SMILES of an anion to keep; only cations are generated")
    parser.add_argument("--predictor", help="run of the melting-point scorer, e.g. predictor")
    parser.add_argument("--out", type=Path, help="CSV to write (default: data/model/<name>_<key>/samples.csv)")
    add_source_argument(parser)
    add_sampler_flags(parser)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, graphs = open_checkpoint(args.name, args.source, args.device)
    prior = SizePrior.from_salts(load_salts(graphs, "train"))
    if args.cation or args.anion:
        kept = (read_ion(args.cation or args.anion).smiles, "ok")
        made = complete(model, prior, args.cation or args.anion, args.count, seed=args.seed, **sampler_settings(args, given=True))
        reads = [(kept, ion) if args.cation else (ion, kept) for ion in made]
    else:
        reads = generate(model, prior, args.count, seed=args.seed, **sampler_settings(args))

    known = salt_pairs(graphs, "train")
    valid = valid_pairs(reads)
    melting: dict[tuple[str, str], tuple[float, float]] = {}
    if args.predictor and valid:
        scorer = predictor.load(find_run(args.predictor), args.device)
        distinct = sorted(set(valid))
        mean, spread = scorer.predict(describe_salts(distinct).to(args.device))
        melting = {salt: (float(m), float(s)) for salt, m, s in zip(distinct, mean, spread)}

    out = args.out or find_run(args.name) / "samples.csv"
    with out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cation", "anion", "problem", "in_training", "melting_K", "melting_spread_K"])
        for (cation, cation_status), (anion, anion_status) in reads:
            problems = [f"{name}:{status}" for name, status in (("cation", cation_status), ("anion", anion_status)) if status != "ok"]
            salt = (cation, anion)
            predicted = melting.get(salt, ("", ""))
            writer.writerow(
                [cation or "", anion or "", " ".join(problems), int(salt in known) if not problems else "", *predicted]
            )
    print(f"{len(valid)} of {len(reads)} draws are valid salts, {len(set(valid))} distinct, "
          f"{len(set(valid) & known)} of them training salts")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
