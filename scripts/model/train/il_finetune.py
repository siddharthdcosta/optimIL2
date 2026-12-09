"""Phase 3 of training: train on the real ionic liquid pairs.

Usage:
    python scripts/model/train/il_finetune.py --start pre_pairs
    python scripts/model/train/il_finetune.py --start pre_lone_ions --name il_no_pairs    # skip phase 2
    python scripts/model/train/il_finetune.py --scratch --name il_only --lr 1e-4

Needs data/build/IL/graphs/ (scripts/run/build_data.py) and, unless
--scratch, a checkpoint to continue. Writes data/model/<name>_<key>/.
Next: scripts/evaluation/generation.py and scripts/evaluation/denoising.py --name <name>.
"""

import argparse
import json

import torch

from optimil2.data.build.il_molecules import IL_SOURCES, add_source_argument
from optimil2.model.config import MODEL_DIR, add_flags, find_run, flag_settings
from optimil2.model.train import il_finetune


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="pre_pairs", help="run to continue: its name, or its full folder name if several runs share it")
    parser.add_argument("--scratch", action="store_true", help="start from nothing: the IL-only control")
    parser.add_argument("--name", default="il_finetune", help="name of the run; it is written to data/model/<name>_<key>/")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_source_argument(parser)
    add_flags(parser)
    args = parser.parse_args()

    result = il_finetune.train(
        MODEL_DIR / args.name,
        None if args.scratch else find_run(args.start),
        data=IL_SOURCES[args.source][1] / "graphs",
        device=args.device,
        **flag_settings(args),
    )
    print(json.dumps(result, indent=2))
    print(f"Saved to {result['folder']}")


if __name__ == "__main__":
    main()
