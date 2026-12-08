"""Phase 3 of training: train on the real ionic liquid pairs.

Usage:
    python scripts/model/train/il_finetune.py --start pre_pairs
    python scripts/model/train/il_finetune.py --start pre_lone_ions --name il_no_pairs    # skip phase 2
    python scripts/model/train/il_finetune.py --scratch --name il_only --no-freeze-backbone --lr 1e-4

Needs data/build/IL/graphs/ (scripts/run/build_data.py) and, unless
--scratch, a checkpoint to continue. Writes data/model/<name>/.
Next: scripts/model/evaluate.py --name <name>.
"""

import argparse
import json

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.model.config import MODEL_DIR, add_flags, flag_settings
from optimil2.model.train import il_finetune


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="pre_pairs", help="checkpoint folder under data/model/ to continue")
    parser.add_argument("--scratch", action="store_true", help="start from nothing: the IL-only control")
    parser.add_argument("--name", default="il_finetune", help="checkpoint folder under data/model/ to write")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_flags(parser)
    args = parser.parse_args()

    result = il_finetune.train(
        MODEL_DIR / args.name,
        None if args.scratch else MODEL_DIR / args.start,
        data=IL_GRAPHS_DIR,
        device=args.device,
        **flag_settings(args),
    )
    print(json.dumps(result, indent=2))
    print(f"Saved to {MODEL_DIR / args.name}")


if __name__ == "__main__":
    main()
