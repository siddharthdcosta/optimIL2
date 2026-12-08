"""Phase 1 of training: pretrain the backbone on single PubChem ions.

Usage:
    python scripts/model/train/pre_lone_ions.py
    python scripts/model/train/pre_lone_ions.py --name backbone_8x8 --layers 8 --heads 8

Needs data/build/pubchem/<level>/ (scripts/run/build_data.py). Writes the
checkpoint folder data/model/<name>/: config.json, model.pt (best validation
loss) and log.jsonl (one line per evaluation, written as training runs).
Next: scripts/model/train/pre_pairs.py --start <name>.
"""

import argparse
import json

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.ion_graphs import ION_GRAPHS_DIR
from optimil2.model.config import MODEL_DIR, add_flags, flag_settings
from optimil2.model.train import pre_lone_ions


