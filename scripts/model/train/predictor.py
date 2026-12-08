"""Phase 4 of training: the melting-point scorer, independent of the generator.

Usage:
    python scripts/model/train/predictor.py
    python scripts/model/train/predictor.py --name predictor_wide --hidden 512 --members 16

Needs data/process/IL/pairs.csv and data/build/IL/graphs/ (scripts/run/build_data.py).
Writes data/model/<name>/: model.pt and result.json (held-out errors in kelvin,
beside the error of always predicting the training median).
"""

import argparse
import json

import torch

from optimil2.model.config import MODEL_DIR
from optimil2.model.train import predictor


