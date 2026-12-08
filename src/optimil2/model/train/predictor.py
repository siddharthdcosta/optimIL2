"""Phase 4: train the melting-point scorer on the salts that have a measured melting point.

Independent of the three generator phases: it reads data/process/IL/pairs.csv
and molecules, never a generator checkpoint.

Decisions:
- One label per salt: the median of its reported normal melting
  temperatures. A salt measured five times is one example, not five, and
  the median is not moved by one bad report.
- The held-out salts are those whose cation is a validation cation of the
  IL graph build, the same cations the generator never trains on. A random
  split would put most validation cations in training with another anion
  and report an error that no generated, unseen cation would get.
- Every member trains on its own bootstrap resample of the training salts,
  so the members differ by data as well as by initial weights.
- The error is reported beside two references computed on the same held-out
  salts: always predicting the training median, and the best single member.
  A scorer that cannot beat the median is not ranking anything.
"""

import csv
import json
from pathlib import Path

import torch
from torch import Tensor

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import read_table
from optimil2.data.molgraph import Rejected, read_ion
from optimil2.model.modules.property_predictor import MeltingPredictor, describe_salts
from optimil2.paths import IL_PAIRS

DEFAULTS = {"members": 8, "hidden": 256, "dropout": 0.2, "epochs": 300, "lr": 1e-3, "weight_decay": 1e-2, "seed": 0}


