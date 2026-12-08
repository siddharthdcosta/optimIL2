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


