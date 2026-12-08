"""Generate salts from a checkpoint: both ions from nothing, or a partner for an ion you give.

Usage:
    python scripts/model/sample.py --name il_finetune --count 100
    python scripts/model/sample.py --name il_finetune --count 100 --cation "CCCC[n+]1ccn(C)c1"
    python scripts/model/sample.py --name il_finetune --count 100 --anion "F[B-](F)(F)F" --predictor predictor

Needs the checkpoint data/model/<name>/ and data/build/IL/graphs/ (for the
size histogram and to mark salts that are in the training set). Writes
data/model/<name>/samples.csv, or --out: one row per draw with the two ions
as SMILES, why a draw failed if it did, whether the salt is a training salt
and, with --predictor, its predicted melting temperature in kelvin and the
spread of the ensemble. Invalid draws are kept in the file: nothing is
filtered silently.
"""

import argparse
import csv
from pathlib import Path

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import read_table
from optimil2.data.molgraph import read_ion
from optimil2.model.config import MODEL_DIR
from optimil2.model.data import SizePrior, load_salts
from optimil2.model.flow import IonPairFlow, complete, generate
from optimil2.model.modules.property_predictor import describe_salts
from optimil2.model.train import predictor


