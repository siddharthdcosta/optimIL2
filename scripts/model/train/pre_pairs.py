"""Phase 2 of training: add ion heads to a pretrained backbone and train them on PubChem salts.

Usage:
    python scripts/model/train/pre_pairs.py --start pre_lone_ions
    python scripts/model/train/pre_pairs.py --start pre_lone_ions --name pairs_atoms --exchange atoms
    python scripts/model/train/pre_pairs.py --start pre_lone_ions --name pairs_unfrozen --no-freeze-backbone

Needs the checkpoint of phase 1 (scripts/model/train/pre_lone_ions.py) and
data/process/pubchem/<level>/pairs.csv.gz. Writes data/model/<name>/.
Next: scripts/model/train/il_finetune.py --start <name>.
"""

import argparse
import json

import torch

from optimil2.model.config import MODEL_DIR, add_flags, flag_settings
from optimil2.model.train import pre_pairs
from optimil2.paths import PROCESS_PUBCHEM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="pre_lone_ions", help="checkpoint folder under data/model/ to continue")
    parser.add_argument("--name", default="pre_pairs", help="checkpoint folder under data/model/ to write")
    parser.add_argument("--level", default="broad", help="which filtered PubChem set the salts come from")
    parser.add_argument("--pairs", type=int, default=40_000, help="size of the salt subset, before the split")
    parser.add_argument("--val-fraction", type=float, default=0.05, help="share of the subset's cations held out")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_flags(parser)
    args = parser.parse_args()

    result = pre_pairs.train(
        MODEL_DIR / args.name,
        MODEL_DIR / args.start,
        data=PROCESS_PUBCHEM / args.level,
        device=args.device,
        pairs=args.pairs,
        val_fraction=args.val_fraction,
        **flag_settings(args),
    )
    print(json.dumps(result, indent=2))
    print(f"Saved to {MODEL_DIR / args.name}")


if __name__ == "__main__":
    main()
