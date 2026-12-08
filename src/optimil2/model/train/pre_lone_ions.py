"""Phase 1: teach the backbone what ions look like, one ion at a time.

The real ILs hold a few thousand distinct cations and a few hundred distinct
anions. PubChem holds over a million ions that pass the project's filter
(data/process/filtration.py, which also removes the held-out validation
cations). This phase trains the backbone alone on those ions, each on its
own: no partner, no ion heads, no exchange.

Decisions:
- Signs are balanced. PubChem has more cations than anions, and anions are
  where the real ILs are thin, so every pass over the data uses all ions of
  the scarcer sign and an equally large random draw of the other.
- Two validation sets. The held-out PubChem ions decide which checkpoint is
  kept. The ions of the real validation ILs are logged beside them: that
  loss says how far a backbone that has never seen an ionic liquid is from
  the target, before any pairing or fine-tuning.
"""

from pathlib import Path

import torch
from torch import Tensor

from optimil2.data.build.il_graphs import IL_GRAPHS_DIR
from optimil2.data.build.ion_graphs import ION_GRAPHS_DIR
from optimil2.model.config import Config
from optimil2.model.data import LoneIons, SizePrior, epoch, load_ions, load_salts
from optimil2.model.flow import IonPairFlow
from optimil2.model.train import fit, fixed_batches

DEFAULTS = {"lr": 1e-4, "steps": 60_000, "batch_size": 256, "eval_every": 1_000}


def balanced(sign: Tensor, seed: int, number: int) -> Tensor:
    """Rows of pass `number` with as many cations as anions: all of the scarcer sign, a fresh draw of the other."""
    cations, anions = (sign > 0).nonzero()[:, 0], (sign < 0).nonzero()[:, 0]
    few, many = sorted((cations, anions), key=len)
    generator = torch.Generator().manual_seed(seed * 7_919 + number)
    drawn = many[torch.randperm(len(many), generator=generator)[: len(few)].to(many.device)]
    return torch.cat([few, drawn])
