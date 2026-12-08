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


