"""The one configuration every part of the model reads, and the checkpoints that carry it.

`Config` is shared by modules/, train/ and flow.py, so a checkpoint folder is
enough to rebuild a model, continue training it in the next phase, or sample
from it. Phases chain through checkpoints: lone ions, then PubChem salt
pairs, then the real ILs, each starting from the folder the last one wrote.

    data/model/<name>/config.json   the Config, readable without torch
    data/model/<name>/model.pt      weights, plus what the phase recorded (step, losses, size prior)
    data/model/<name>/log.jsonl     one line per evaluation, written as training runs

Decisions:
- The vocabulary lives in the Config (`atom_symbols`, `atom_charges`,
  `bond_names`) instead of beside it. The network needs the formal charge of
  every atom class to compute an ion's remaining charge, and a sampler needs
  the classes to decode, so a model without its numbering is not usable.
- The numbering is the PubChem ion build's whenever that exists, because it
  starts with the real ILs' classes at the real ILs' indices
  (data/build/ion_graphs.py). A network pretrained on PubChem ions can then
  be trained on IL pairs without renumbering anything.
- Atom class 0 is PAD here. It is the EMPTY class of data/molgraph.py, kept
  at index 0 so that graphs go to and from the data code unchanged, but it
  is never predicted: an ion's size is drawn before sampling starts.
"""

import argparse
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import torch

from optimil2.data.molgraph import AtomClass, Vocab
from optimil2.paths import DATA

MODEL_DIR = DATA / "model"
EXCHANGES = ("none", "vector", "four", "atoms")
VOCABULARY = ("atom_symbols", "atom_charges", "bond_names")  # Config fields that come from the data, not from flags


