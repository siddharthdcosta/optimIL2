"""Phase 1 of training: pretrain the backbone on single PubChem ions.

Usage:
    python scripts/model/train/pre_lone_ions.py
    python scripts/model/train/pre_lone_ions.py --name backbone_8x8 --layers 8 --heads 8

Needs data/build/pubchem/<level>/ (scripts/run/build_data.py). Writes the
checkpoint folder data/model/<name>_<key>/: config.json, model.pt (best validation
loss) and log.jsonl (one line per evaluation, written as training runs).
Next: scripts/model/train/pre_pairs.py --start <name>.
"""

import argparse
import json

import torch

from optimil2.data.build.il_molecules import IL_SOURCES, add_source_argument
from optimil2.data.build.ion_graphs import ION_GRAPHS_DIR
from optimil2.model.config import MODEL_DIR, add_flags, flag_settings
from optimil2.model.train import pre_lone_ions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="pre_lone_ions", help="name of the run; it is written to data/model/<name>_<key>/")
    parser.add_argument("--level", default="broad", help="which PubChem ion build: broad, counterion, ...")
    parser.add_argument("--limit", type=int, default=None, help="use only the first so many training ions")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_source_argument(parser)
    add_flags(parser)
    args = parser.parse_args()

    result = pre_lone_ions.train(
        MODEL_DIR / args.name,
        data=ION_GRAPHS_DIR / args.level,
        il=IL_SOURCES[args.source][1] / "graphs",
        device=args.device,
        limit=args.limit,
        **flag_settings(args),
    )
    print(json.dumps(result, indent=2))
    print(f"Saved to {result['folder']}")


if __name__ == "__main__":
    main()
