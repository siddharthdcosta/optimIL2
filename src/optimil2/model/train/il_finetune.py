"""Phase 3: train on the real ionic liquids.

The target distribution: a few thousand measured cation-anion pairs
(data/build/IL/graphs/), with validation cations that no training salt
contains. The model arrives from phase 2 with ion heads already trained on
PubChem salts, or from phase 1 with a backbone only, or from nothing.

Decisions:
- Lone ions are interleaved. For every batch of salts, `lone_fraction` as
  many single IL ions are added with no partner. The salts repeat a few
  anions hundreds of times; the lone ions show each distinct ion equally
  often, and they keep the "nobody there" input of the exchange in use so
  the model still works on one ion alone.
- The same three starts are comparable. With `start=None` the model is built
  from the vocabulary of the IL graphs and trained from scratch (the
  IL-only control); otherwise it continues the checkpoint, adding fresh ion
  heads if the checkpoint has none or has a different exchange.
- The size prior saved with the checkpoint is the joint histogram of
  (cation size, anion size) over the training salts: a sampler needs
  nothing but the checkpoint folder.
"""

from pathlib import Path

import torch

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.molgraph import Vocab
from optimil2.model.config import Config
from optimil2.model.data import SizePrior, epoch, join, load_salts
from optimil2.model.flow import IonPairFlow
from optimil2.model.train import fit, fixed_batches

DEFAULTS = {
    "lr": 1e-5,
    "steps": 6_000,
    "batch_size": 128,
    "eval_every": 250,
    "warmup_steps": 200,
    "ion_heads": True,
    "lone_fraction": 0.25,
}


