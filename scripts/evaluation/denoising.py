"""Evaluate how well a checkpoint fills in hidden labels of the held-out ILs, and what the true partner is worth.

Usage:
    python scripts/evaluation/denoising.py --name il_finetune --source ilgen
    python scripts/evaluation/denoising.py --name pre_lone_ions --source ilgen
    python scripts/evaluation/denoising.py --name il_finetune --source ilgen --hidden 0.5 0.9 --draws 8

Needs the checkpoint data/model/<name>_<key>/ and the graph build of the real ILs
it was trained for (--source). Writes data/model/<name>_<key>/eval/denoising[_<tag>].json
and prints it:

    val        the validation loss of training, on the held-out ILs, per sign
    by_time    cross-entropy per hidden label with both ions hidden to the same degree
    denoising  per target sign and share hidden, with the true partner in view: atom and
               bond cross-entropy, bond precision, recall, F1 and type accuracy, and what
               the true partner is worth against a matched substitute

The last is described in optimil2.evaluation.denoising. Every checkpoint is
scored on the same hidden labels and the same substitutes.
"""

import argparse
import json

import torch

from optimil2.data.build.il_molecules import add_source_argument
from optimil2.evaluation.denoising import denoise, loss_by_time, matched_swaps, pairs_of
from optimil2.evaluation.report import save_report
from optimil2.model.data import load_salts
from optimil2.model.flow import open_checkpoint
from optimil2.model.train import fixed_batches, validate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="name of the run, or its full folder name under data/model/ if several runs share the name")
    parser.add_argument("--tag", default="", help="suffix of the report file, to keep several settings apart")
    parser.add_argument("--hidden", type=float, nargs="+", default=[0.25, 0.5, 0.75], metavar="SHARE",
                        help="shares of the target ion's labels to hide")
    parser.add_argument("--draws", type=int, default=4, help="different maskings of each salt per share")
    add_source_argument(parser)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, graphs = open_checkpoint(args.name, args.source, args.device)
    held_out = load_salts(graphs, "val").to(args.device)
    batches = fixed_batches(held_out, 128)
    swaps = matched_swaps(held_out, known=pairs_of(load_salts(graphs, "train")))
    report = {
        "checkpoint": args.name,
        "source": args.source,
        "val": validate(model, batches, draws=4),
        "by_time": loss_by_time(model, batches),
        "denoising": denoise(model, held_out, swaps, tuple(args.hidden), args.draws),
    }
    print(json.dumps(report, indent=2))
    print(f"Saved to {save_report(args.name, 'denoising', args.tag, report)}")


if __name__ == "__main__":
    main()
