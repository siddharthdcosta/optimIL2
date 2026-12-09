"""Score a checkpoint on the real ILs: its losses, what the partner is worth to it, and what it generates.

Usage:
    python scripts/model/evaluate.py --name il_finetune
    python scripts/model/evaluate.py --name pre_lone_ions --draws 2000
    python scripts/model/evaluate.py --name il_finetune --tag guided --guidance 2 --steps 128

Needs data/build/IL/graphs/ and the checkpoint data/model/<name>/. Writes
data/model/<name>/eval[_<tag>].json and prints it. What it reports:

    val              masked loss on the held-out ILs (cations no training salt has), per sign
    by_time          cross-entropy per hidden label at fixed times; late times decide validity
    partner          nats per ion that the true partner is worth over a shuffled or hidden one (ion heads only)
    generated        counts per 1,000 draws: valid ions and salts, why the others failed, what is new
    held_out_found   generated ions and salts that are in the held-out ILs and not in training
    recovery         with --recover N: given one ion of a held-out salt, how often the sampler returns the other

Every model is asked for the same sizes: they are drawn from the training
ILs' size histogram with the same seed, whatever the checkpoint was trained on.
"""

import argparse
import csv
import json
import time

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import read_table
from optimil2.data.build.ion_graphs import ION_GRAPHS_DIR
from optimil2.data.molgraph import read_ion
from optimil2.evaluation import score_salts
from optimil2.model.config import MODEL_DIR
from optimil2.model.data import SizePrior, load_salts
from optimil2.model.flow import IonPairFlow, generate
from optimil2.model.train import fixed_batches, loss_by_time, partner_information, partner_recovery, validate


def il_pairs(split: str) -> set[tuple[str, str]]:
    """(cation, anion) canonical SMILES of the ILs of one split."""
    rows = [row for row in read_table(IL_GRAPHS_DIR) if row["split"] == split]
    return {(read_ion(row["cation"]).smiles, read_ion(row["anion"]).smiles) for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="checkpoint folder under data/model/")
    parser.add_argument("--tag", default="", help="suffix of the output file, to keep several sampler settings apart")
    parser.add_argument("--draws", type=int, default=1000, help="salts to generate; 0 skips generation")
    parser.add_argument("--recover", type=int, default=0, metavar="N",
                        help="generate the partner of each held-out salt's ions N times; count the true ones")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=None, help="sampler steps (default: the checkpoint's, 64)")
    parser.add_argument("--guidance", type=float, default=1.0, help="partner-contrast guidance strength; 1 is off")
    parser.add_argument("--constrain", action="store_true", help="hard charge-budget rule in the sampler")
    parser.add_argument("--connect", action="store_true", help="sampler rule that keeps every ion in one piece")
    parser.add_argument("--valence", action="store_true", help="sampler rule that keeps every atom within its valence")
    parser.add_argument("--order", default="together", choices=["together", "cation_first", "anion_first"])
    parser.add_argument("--reveal", default="random", choices=["random", "certain"])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--pretraining-ions", default="broad", help="PubChem ion build whose ions count as seen; '' for none")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    folder = MODEL_DIR / args.name
    model = IonPairFlow.from_checkpoint(folder, args.device).eval()
    training, held_out = load_salts(IL_GRAPHS_DIR, "train"), load_salts(IL_GRAPHS_DIR, "val").to(args.device)
    batches = fixed_batches(held_out, 128)
    result: dict = {"checkpoint": args.name, "val": validate(model, batches, draws=4), "by_time": loss_by_time(model, batches)}
    if model.heads is not None:
        result["partner"] = partner_information(model, held_out)
        result["gates"] = model.heads.gates()

    sampler = {
        "steps": args.steps,
        "guidance": args.guidance,
        "constrain": args.constrain,
        "connect": args.connect,
        "valence": args.valence,
        "order": args.order,
        "reveal": args.reveal,
        "temperature": args.temperature,
    }
    if args.recover:
        settings = {name: value for name, value in sampler.items() if name != "order"}  # one ion is given
        result["recovery"] = partner_recovery(model, held_out, repeats=args.recover, **settings)

    if args.draws:
        train_pairs, val_pairs = il_pairs("train"), il_pairs("val")
        seen: set[str] = set()
        ions_table = ION_GRAPHS_DIR / args.pretraining_ions / "ions.csv"
        if args.pretraining_ions and ions_table.exists():
            with ions_table.open(newline="") as file:
                seen = {row["smiles"] for row in csv.DictReader(file) if row["split"] == "train"}
        started = time.time()
        reads = generate(model, SizePrior.from_salts(training), args.draws, seed=args.seed, **sampler)
        result["sampler"] = {**sampler, "steps": args.steps or model.config.sample_steps, "seconds": round(time.time() - started, 1)}
        result["generated"] = score_salts(reads, train_pairs, seen)

        train_cations, train_anions = {c for c, _ in train_pairs}, {a for _, a in train_pairs}
        new_cations = {c for c, _ in val_pairs} - train_cations
        new_anions = {a for _, a in val_pairs} - train_anions
        made_cations = {cation for (cation, _), _ in reads if cation is not None}
        made_anions = {anion for _, (anion, _) in reads if anion is not None}
        made_salts = {(c, a) for (c, _), (a, _) in reads if c is not None and a is not None}
        result["held_out_found"] = {
            "cations": len(made_cations & new_cations),
            "of_cations": len(new_cations),
            "anions": len(made_anions & new_anions),
            "of_anions": len(new_anions),
            "salts": len(made_salts & (val_pairs - train_pairs)),
            "of_salts": len(val_pairs - train_pairs),
        }
        result["examples"] = [f"{c}.{a}" for c, a in sorted(made_salts)[:: max(1, len(made_salts) // 12)]][:12]

    out = folder / f"eval{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
