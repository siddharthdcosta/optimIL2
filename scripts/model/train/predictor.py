"""Phase 4 of training: the melting-point scorer, independent of the generator.

Usage:
    python scripts/model/train/predictor.py
    python scripts/model/train/predictor.py --name predictor_wide --hidden 512 --members 16

Needs data/process/IL/pairs.csv and data/build/IL/graphs/ (scripts/run/build_data.py).
Writes data/model/<name>_<key>/: model.pt and result.json (held-out errors in kelvin,
beside the error of always predicting the training median).
"""

import argparse
import json

import torch

from optimil2.data.build.il_molecules import IL_SOURCES, add_source_argument
from optimil2.model.config import MODEL_DIR
from optimil2.model.train import predictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="predictor", help="name of the run; it is written to data/model/<name>_<key>/")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_source_argument(parser)
    for name, default in predictor.DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()

    settings = {name: getattr(args, name) for name in predictor.DEFAULTS}
    pairs, build = IL_SOURCES[args.source]
    result = predictor.train(MODEL_DIR / args.name, pairs=pairs, il=build / "graphs", device=args.device, **settings)
    print(json.dumps(result, indent=2))
    print(f"Saved to {result['folder']}")


if __name__ == "__main__":
    main()
