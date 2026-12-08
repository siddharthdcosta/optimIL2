"""Score a checkpoint on the real ILs: its losses, what the partner is worth to it, and what it generates.

Usage:
    python scripts/model/evaluate.py --name il_finetune
    python scripts/model/evaluate.py --name pre_lone_ions --draws 2000
    python scripts/model/evaluate.py --name il_finetune --tag guided --guidance 2 --steps 128

Needs data/build/IL/graphs/ and the checkpoint data/model/<name>/. Writes
data/model/<name>/eval[_<tag>].json and prints it. What it reports:

    val              masked loss on the held-out ILs (cations no training salt has), per sign
    by_time          cross-entropy per hidden label at fixed times; late times decide validity
    partner          nats per ion that the true partner is worth over a shuffled or hidden one (ion heads only)
    generated        counts per 1,000 draws: valid ions and salts, why the others failed, what is new
    held_out_found   generated ions and salts that are in the held-out ILs and not in training

Every model is asked for the same sizes: they are drawn from the training
ILs' size histogram with the same seed, whatever the checkpoint was trained on.
"""

import argparse
import csv
import json
import time

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.il_molecules import read_table
from optimil2.data.build.ion_graphs import ION_GRAPHS_DIR
from optimil2.data.molgraph import read_ion
from optimil2.evaluation import score_salts
from optimil2.model.config import MODEL_DIR
from optimil2.model.data import SizePrior, load_salts
from optimil2.model.flow import IonPairFlow, generate
from optimil2.model.train import fixed_batches, loss_by_time, partner_information, validate


def il_pairs(split: str) -> set[tuple[str, str]]:
    """(cation, anion) canonical SMILES of the ILs of one split."""
    rows = [row for row in read_table(IL_GRAPHS_DIR) if row["split"] == split]
    return {(read_ion(row["cation"]).smiles, read_ion(row["anion"]).smiles) for row in rows}
